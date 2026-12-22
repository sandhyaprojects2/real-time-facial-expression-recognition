import argparse
import csv
from pathlib import Path
import torch
from torch import nn
from torchvision import transforms
from sklearn.metrics import f1_score
from src.model import ImprovedEmotionCNN, CLASSES
from src.dataset import get_loaders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=60)
    parser.add_argument('--name', default='optimized_v2')
    parser.add_argument('--from-model', default=None, help='Optional checkpoint name, e.g. advanced')
    args = parser.parse_args()
    torch.manual_seed(42)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu')
    out = Path('models')
    out.mkdir(exist_ok=True)
    checkpoint = out / (args.name + '.pt')
    history = out / (args.name + '_history.csv')
    if checkpoint.exists() or history.exists():
        raise SystemExit('Output already exists; choose another --name.')
    train, val, _ = get_loaders(batch_size=64, augment=True)
    # Change only this training dataset; retain the original split and validation preprocessing.
    train.dataset.dataset.transform = transforms.Compose([
        transforms.Grayscale(), transforms.Resize((48, 48)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(10, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,)),
        transforms.RandomErasing(p=0.15, scale=(0.02, 0.08), value=0),
    ])
    model = ImprovedEmotionCNN()
    if args.from_model:
        saved = torch.load(out / (args.from_model + '.pt'), map_location='cpu', weights_only=True)
        if saved['classes'] != CLASSES or saved.get('architecture') != 'advanced':
            raise ValueError('Expected a compatible advanced CNN checkpoint.')
        model.load_state_dict(saved['weights'])
    model.to(device)
    labels = torch.tensor([train.dataset.dataset.targets[i] for i in train.dataset.indices])
    weights = torch.bincount(labels, minlength=len(CLASSES)).float().clamp(min=1).rsqrt()
    weights /= weights.mean()
    loss_fn = nn.CrossEntropyLoss(weight=weights.to(device), label_smoothing=0.05)
    val_loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.000001)
    best, stale = -1, 0
    print('Device:', device, '| Train:', len(train.dataset), '| Validation:', len(val.dataset), flush=True)
    with history.open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['epoch', 'train_loss', 'train_accuracy', 'val_loss', 'val_accuracy', 'val_macro_f1', 'learning_rate'])
        for epoch in range(1, args.epochs + 1):
            model.train()
            loss_sum = correct = total = 0
            for x, y in train:
                if len(y) == 1:
                    continue
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                logits = model(x)
                loss = loss_fn(logits, y)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                loss_sum += loss.item() * len(y)
                correct += (logits.argmax(1) == y).sum().item()
                total += len(y)
            model.eval()
            actual, predicted = [], []
            val_loss = 0
            with torch.inference_mode():
                for x, y in val:
                    x, y = x.to(device), y.to(device)
                    logits = model(x)
                    val_loss += val_loss_fn(logits, y).item() * len(y)
                    actual.extend(y.cpu().tolist())
                    predicted.extend(logits.argmax(1).cpu().tolist())
            acc = sum(a == b for a, b in zip(actual, predicted)) / len(actual)
            f1 = f1_score(actual, predicted, labels=list(range(len(CLASSES))), average='macro', zero_division=0)
            writer.writerow([epoch, loss_sum/total, correct/total, val_loss/len(actual), acc, f1, optimizer.param_groups[0]['lr']])
            file.flush()
            print(f'Epoch {epoch}/{args.epochs} | Train: {correct/total:.2%} | Val: {acc:.2%} | Macro F1: {f1:.4f}', flush=True)
            if acc > best:
                best, stale = acc, 0
                torch.save({'weights': model.state_dict(), 'classes': CLASSES, 'architecture': 'advanced', 'validation_accuracy': acc, 'validation_macro_f1': f1, 'epoch': epoch}, checkpoint)
                print('New best checkpoint saved!', flush=True)
            else:
                stale += 1
            scheduler.step()
            if stale >= 15:
                print('Early stopping.', flush=True)
                break
    print(f'Best validation accuracy: {best:.2%} | Saved: {checkpoint}', flush=True)


if __name__ == '__main__':
    main()
