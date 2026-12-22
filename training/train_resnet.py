
import argparse
import csv
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms
from sklearn.metrics import f1_score

from src.model import ResNetEmotionCNN, CLASSES
from src.dataset import get_loaders


def get_resnet_loaders(batch_size=64):

    train, val, test = get_loaders(
        batch_size=batch_size,
        augment=False
    )

    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((112, 112)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(
            degrees=10,
            translate=(0.08, 0.08),
            scale=(0.9, 1.1)
        ),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225)
        ),
        transforms.RandomErasing(
            p=0.1,
            scale=(0.02, 0.08)
        )
    ])

    eval_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.485, 0.456, 0.406),
            (0.229, 0.224, 0.225)
        )
    ])

    train.dataset.dataset.transform = train_transform
    val.dataset.dataset.transform = eval_transform
    test.dataset.transform = eval_transform

    return train, val, test


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--name', default='resnet')

    args = parser.parse_args()

    torch.manual_seed(42)

    device = torch.device(
        'mps' if torch.backends.mps.is_available()
        else 'cuda' if torch.cuda.is_available()
        else 'cpu'
    )

    output = Path('models')
    output.mkdir(exist_ok=True)

    checkpoint = output / f'{args.name}.pt'
    history = output / f'{args.name}_history.csv'

    if checkpoint.exists() or history.exists():
        raise SystemExit(
            'Output already exists. Choose another --name.'
        )

    train, val, _ = get_resnet_loaders(args.batch_size)

    print('Loading pretrained ResNet-18...', flush=True)

    model = ResNetEmotionCNN(pretrained=True).to(device)

    # Initially freeze the pretrained backbone
    for parameter in model.network.parameters():
        parameter.requires_grad = False

    for parameter in model.network.fc.parameters():
        parameter.requires_grad = True

    # Calculate class weights
    labels = torch.tensor([
        train.dataset.dataset.targets[i]
        for i in train.dataset.indices
    ])

    counts = torch.bincount(
        labels,
        minlength=len(CLASSES)
    ).float()

    weights = counts.clamp(min=1).rsqrt()
    weights = weights / weights.mean()

    loss_fn = nn.CrossEntropyLoss(
        weight=weights.to(device),
        label_smoothing=0.05
    )

    val_loss_fn = nn.CrossEntropyLoss()

    backbone_parameters = [
        parameter
        for name, parameter in model.network.named_parameters()
        if not name.startswith('fc.')
    ]

    optimizer = torch.optim.AdamW([
        {
            'params': backbone_parameters,
            'lr': 0.0001
        },
        {
            'params': model.network.fc.parameters(),
            'lr': 0.001
        }
    ], weight_decay=0.0001)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=4,
        min_lr=0.000001
    )

    best = -1
    stale = 0
    warmup_epochs = 3

    print(f'Device: {device}')
    print(f'Training samples: {len(train.dataset)}')
    print(f'Validation samples: {len(val.dataset)}')
    print(f'Batch size: {args.batch_size}')
    print('Class weights:', weights.tolist())

    with history.open('w', newline='') as file:

        writer = csv.writer(file)

        writer.writerow([
            'epoch',
            'train_loss',
            'train_accuracy',
            'val_loss',
            'val_accuracy',
            'val_macro_f1',
            'backbone_lr',
            'classifier_lr'
        ])

        for epoch in range(1, args.epochs + 1):

            # Unfreeze the backbone after warmup
            if epoch == warmup_epochs + 1:

                for parameter in model.parameters():
                    parameter.requires_grad = True

                optimizer.param_groups[1]['lr'] = 0.0003

                stale = 0

                print(
                    'Backbone unfrozen. Full fine-tuning started!',
                    flush=True
                )

            model.train()

            # Freeze batch normalization statistics
            # during classifier-only warmup
            if epoch <= warmup_epochs:
                model.network.eval()
                model.network.fc.train()

            loss_sum = 0
            correct = 0
            total = 0

            for images, labels in train:

                if len(labels) == 1:
                    continue

                images = images.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                logits = model(images)
                loss = loss_fn(logits, labels)

                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0
                )

                optimizer.step()

                loss_sum += loss.item() * len(labels)

                correct += (
                    logits.argmax(1) == labels
                ).sum().item()

                total += len(labels)

            train_acc = correct / total
            train_loss = loss_sum / total

            # Validation
            model.eval()

            actual = []
            predicted = []
            val_loss = 0

            with torch.inference_mode():

                for images, labels in val:

                    images = images.to(device)
                    labels = labels.to(device)

                    logits = model(images)

                    val_loss += (
                        val_loss_fn(logits, labels).item()
                        * len(labels)
                    )

                    actual.extend(
                        labels.cpu().tolist()
                    )

                    predicted.extend(
                        logits.argmax(1).cpu().tolist()
                    )

            val_acc = sum(
                a == b for a, b in zip(actual, predicted)
            ) / len(actual)

            macro_f1 = f1_score(
                actual,
                predicted,
                labels=list(range(len(CLASSES))),
                average='macro',
                zero_division=0
            )

            writer.writerow([
                epoch,
                train_loss,
                train_acc,
                val_loss / len(actual),
                val_acc,
                macro_f1,
                optimizer.param_groups[0]['lr'],
                optimizer.param_groups[1]['lr']
            ])

            file.flush()

            print(
                f'Epoch {epoch}/{args.epochs} | '
                f'Train: {train_acc:.2%} | '
                f'Val: {val_acc:.2%} | '
                f'Macro F1: {macro_f1:.4f}',
                flush=True
            )

            if val_acc > best:

                best = val_acc
                stale = 0

                torch.save({
                    'weights': model.state_dict(),
                    'classes': CLASSES,
                    'architecture': 'resnet18',
                    'input_size': 112,
                    'validation_accuracy': val_acc,
                    'validation_macro_f1': macro_f1,
                    'epoch': epoch
                }, checkpoint)

                print(
                    'New best checkpoint saved!',
                    flush=True
                )

            else:
                stale += 1

            if epoch > warmup_epochs:
                scheduler.step(val_acc)

            if epoch > warmup_epochs and stale >= 12:
                print('Early stopping.', flush=True)
                break

    print('\nTRAINING COMPLETE')

    print(
        f'Best validation accuracy: {best:.2%}'
    )

    print(f'Model saved to: {checkpoint}')
    print(f'History saved to: {history}')


if __name__ == '__main__':
    main()
