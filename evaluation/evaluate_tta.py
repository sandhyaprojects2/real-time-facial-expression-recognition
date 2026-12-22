
import argparse
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import classification_report
from src.dataset import get_loaders
from src.predict import load_model
from src.model import CLASSES


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='optimized')
    args = parser.parse_args()

    torch.manual_seed(42)

    device = torch.device(
        'mps' if torch.backends.mps.is_available()
        else 'cuda' if torch.cuda.is_available()
        else 'cpu'
    )

    model = load_model(args.model).to(device)
    model.eval()

    _, validation, _ = get_loaders(batch_size=64)

    actual = []
    normal_predictions = []
    tta_predictions = []

    print(f'Model: {args.model}')
    print(f'Device: {device}')
    print(f'Validation samples: {len(validation.dataset)}')
    print('Evaluating normal predictions and TTA...')

    with torch.inference_mode():
        for images, labels in validation:
            images = images.to(device)

            # Original image predictions
            original_probs = model(images).softmax(dim=1)

            # Horizontally flipped image predictions
            flipped_images = torch.flip(images, dims=[3])
            flipped_probs = model(flipped_images).softmax(dim=1)

            # Combine both predictions
            combined_probs = (
                original_probs + flipped_probs
            ) / 2

            actual.extend(labels.tolist())

            normal_predictions.extend(
                original_probs.argmax(1).cpu().tolist()
            )

            tta_predictions.extend(
                combined_probs.argmax(1).cpu().tolist()
            )

    normal_acc = accuracy_score(
        actual, normal_predictions
    )

    tta_acc = accuracy_score(
        actual, tta_predictions
    )

    normal_f1 = f1_score(
        actual, normal_predictions,
        average='macro',
        zero_division=0
    )

    tta_f1 = f1_score(
        actual, tta_predictions,
        average='macro',
        zero_division=0
    )

    print('\nRESULTS')
    print('-' * 50)

    print(f'Normal accuracy: {normal_acc:.2%}')
    print(f'TTA accuracy:    {tta_acc:.2%}')

    print(f'Normal Macro F1: {normal_f1:.4f}')
    print(f'TTA Macro F1:    {tta_f1:.4f}')

    print(
        f'Accuracy improvement: '
        f'{(tta_acc - normal_acc) * 100:+.2f} percentage points'
    )

    print('\nTTA CLASSIFICATION REPORT')
    print(classification_report(
        actual,
        tta_predictions,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        digits=4,
        zero_division=0
    ))


if __name__ == '__main__':
    main()
