
import argparse
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score
)
from src.dataset import get_loaders
from src.model import CLASSES, ImprovedEmotionCNN
from src.predict import load_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='optimized')
    args = parser.parse_args()

    device = torch.device(
        'mps' if torch.backends.mps.is_available()
        else 'cuda' if torch.cuda.is_available()
        else 'cpu'
    )

    if args.model == 'default':
        model = load_model()
    else:
        model = load_model(args.model)

    model = model.to(device)
    model.eval()

    if args.model in ['resnet', 'resnet_v2']:
        from training.train_resnet import get_resnet_loaders
        _, _, test = get_resnet_loaders(batch_size=64)
    else:
        _, _, test = get_loaders()

    actual = []
    predicted = []

    print(f'Evaluating model: {args.model}')
    print(f'Device: {device}')

    with torch.inference_mode():
        for images, labels in test:
            images = images.to(device)

            outputs = model(images)
            predictions = outputs.argmax(1)

            actual.extend(labels.cpu().tolist())
            predicted.extend(predictions.cpu().tolist())

    accuracy = accuracy_score(actual, predicted)

    macro_f1 = f1_score(
        actual,
        predicted,
        labels=list(range(len(CLASSES))),
        average='macro',
        zero_division=0
    )

    weighted_f1 = f1_score(
        actual,
        predicted,
        labels=list(range(len(CLASSES))),
        average='weighted',
        zero_division=0
    )

    report = classification_report(
        actual,
        predicted,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        zero_division=0,
        digits=4
    )

    summary = (
        f'Model: {args.model}\n'
        f'Test samples: {len(actual)}\n'
        f'Test accuracy: {accuracy:.2%}\n'
        f'Macro F1: {macro_f1:.4f}\n'
        f'Weighted F1: {weighted_f1:.4f}\n\n'
        f'{report}'
    )

    print('\n' + summary)

    output = Path('models')
    output.mkdir(exist_ok=True)

    results_path = output / f'{args.model}_results.txt'
    results_path.write_text(summary)

    fig, ax = plt.subplots(figsize=(9, 8))

    ConfusionMatrixDisplay.from_predictions(
        actual,
        predicted,
        labels=list(range(len(CLASSES))),
        display_labels=CLASSES,
        xticks_rotation=45,
        cmap='Blues',
        ax=ax
    )

    plt.title(f'Confusion Matrix - {args.model.capitalize()}')
    plt.tight_layout()

    matrix_path = output / f'{args.model}_confusion_matrix.png'

    plt.savefig(matrix_path, dpi=300)
    plt.close(fig)

    print(f'Results saved to: {results_path}')
    print(f'Confusion matrix saved to: {matrix_path}')


if __name__ == '__main__':
    main()
