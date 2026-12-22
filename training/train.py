
import argparse
import time
from pathlib import Path

import torch
from torch import nn

from src.model import EmotionCNN, ImprovedEmotionCNN, CLASSES
from src.dataset import get_loaders


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--model',
        choices=['augmented', 'advanced'],
        required=True
    )

    parser.add_argument('--epochs', type=int, default=30)

    args = parser.parse_args()

    torch.manual_seed(42)

    device = torch.device(
        'mps' if torch.backends.mps.is_available()
        else 'cuda' if torch.cuda.is_available()
        else 'cpu'
    )

    print('Training on:', device)
    print('Model:', args.model)

    train, val, _ = get_loaders(
        batch_size=64,
        augment=True
    )

    # Select model configuration
    if args.model == 'augmented':
        model = EmotionCNN()
        optimizer_name = 'Adam'
        save_path = 'models/augmented.pt'
        loss_fn = nn.CrossEntropyLoss()

    else:
        model = ImprovedEmotionCNN()
        optimizer_name = 'AdamW'
        save_path = 'models/advanced.pt'

        # Calculate class weights using training images only
        targets = train.dataset.dataset.targets
        indices = train.dataset.indices

        labels = torch.tensor([
            targets[i] for i in indices
        ])

        counts = torch.bincount(
            labels,
            minlength=len(CLASSES)
        ).float()

        weights = counts.clamp(min=1).rsqrt()
        weights = weights / weights.mean()

        loss_fn = nn.CrossEntropyLoss(
            weight=weights.to(device)
        )

        print('Training class weights:')

        for label, weight in zip(CLASSES, weights):
            print(f'{label}: {weight.item():.4f}')

    model = model.to(device)

    if optimizer_name == 'Adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=0.001
        )

    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=0.001,
            weight_decay=0.0001
        )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=2
    )

    best_accuracy = -1
    best_epoch = 0
    patience = 7
    epochs_without_improvement = 0

    Path('models').mkdir(exist_ok=True)

    if Path(save_path).exists():
        raise SystemExit(
            f'{save_path} already exists. Back it up before retraining.'
        )

    start_time = time.time()

    for epoch in range(args.epochs):

        epoch_start = time.time()

        model.train()
        total_loss = 0
        total_samples = 0

        for images, labels in train:

            # BatchNorm requires more than one sample
            if args.model == 'advanced' and len(labels) == 1:
                continue

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = loss_fn(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            total_samples += len(labels)

        model.eval()

        correct = 0
        total = 0

        with torch.no_grad():
            for images, labels in val:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                predicted = outputs.argmax(1)

                correct += (predicted == labels).sum().item()
                total += len(labels)

        accuracy = correct / total
        average_loss = total_loss / total_samples

        scheduler.step(accuracy)

        elapsed = time.time() - epoch_start

        print(
            f'Epoch {epoch + 1}/{args.epochs} | '
            f'Loss: {average_loss:.4f} | '
            f'Validation Accuracy: {accuracy:.2%} | '
            f'Time: {elapsed:.1f}s',
            flush=True
        )

        if accuracy > best_accuracy:

            best_accuracy = accuracy
            best_epoch = epoch + 1
            epochs_without_improvement = 0

            torch.save({
                'weights': model.state_dict(),
                'classes': CLASSES,
                'architecture': args.model,
                'validation_accuracy': accuracy,
                'epoch': epoch + 1
            }, save_path)

            print('New best model saved!', flush=True)

        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print('Early stopping activated.')
            break

    total_time = time.time() - start_time

    print('\nTraining complete.')
    print(f'Best validation accuracy: {best_accuracy:.2%}')
    print(f'Best epoch: {best_epoch}')
    print(f'Total training time: {total_time / 60:.2f} minutes')
    print(f'Model saved to: {save_path}')


if __name__ == '__main__':
    main()
