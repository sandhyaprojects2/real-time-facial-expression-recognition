import torch
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay
)

from src.model import CLASSES
from src.predict import load_model
from src.dataset import get_loaders
from training.train_resnet import get_resnet_loaders

from ensemble.ensemble_v2 import (
    collect_predictions,
    evaluate,
    print_report
)


def main():

    device = torch.device(
        'mps' if torch.backends.mps.is_available()
        else 'cuda' if torch.cuda.is_available()
        else 'cpu'
    )

    print(f'Device: {device}')

    # Load the selected validation configuration
    config = torch.load(
        'models/ensemble_v2_candidates.pt',
        map_location='cpu',
        weights_only=True
    )

    best = config['candidates']['Best balanced model']

    w_opt = best['optimized_weight']
    w_resnet = best['resnet_weight']
    w_v2 = best['resnet_v2_weight']

    print('\nSELECTED ENSEMBLE')
    print(f'Optimized CNN: {w_opt:.0%}')
    print(f'ResNet V1: {w_resnet:.0%}')
    print(f'ResNet V2: {w_v2:.0%}')

    # Load the independent test dataset
    _, _, optimized_test = get_loaders(
        batch_size=64
    )

    _, _, resnet_test = get_resnet_loaders(
        batch_size=64
    )

    assert (
        optimized_test.dataset.samples
        == resnet_test.dataset.samples
    )

    models = [
        ('optimized', optimized_test),
        ('resnet', resnet_test),
        ('resnet_v2', resnet_test)
    ]

    probabilities = {}
    actual = None

    for name, loader in models:

        print(
            f'Collecting predictions: {name}',
            flush=True
        )

        model = load_model(name).to(device)

        probs, labels = collect_predictions(
            model, loader, device
        )

        if actual is None:
            actual = labels
        else:
            assert actual == labels

        probabilities[name] = probs

        del model

    optimized = probabilities['optimized']
    resnet = probabilities['resnet']
    resnet_v2 = probabilities['resnet_v2']

    # Original two-model ensemble
    original_probs = (
        0.60 * optimized
        + 0.40 * resnet
    )

    original = evaluate(
        original_probs, actual
    )

    # New three-model ensemble
    combined_probs = (
        w_opt * optimized
        + w_resnet * resnet
        + w_v2 * resnet_v2
    )

    new = evaluate(
        combined_probs, actual
    )

    print_report(
        'ORIGINAL TWO-MODEL ENSEMBLE - TEST',
        original,
        actual
    )

    print_report(
        'NEW THREE-MODEL ENSEMBLE - TEST',
        new,
        actual
    )

    print('\nPERFORMANCE COMPARISON')
    print('-' * 60)

    print(
        f'Accuracy change: '
        f'{(new["accuracy"] - original["accuracy"]) * 100:+.2f} pp'
    )

    print(
        f'Macro F1 change: '
        f'{new["macro_f1"] - original["macro_f1"]:+.4f}'
    )

    print(
        f'Target F1 change: '
        f'{new["target_f1"] - original["target_f1"]:+.4f}'
    )

    print(
        f'Target recall change: '
        f'{(new["target_recall"] - original["target_recall"]) * 100:+.2f} pp'
    )

    # Save the classification report
    output = Path('models')

    report = classification_report(
        actual,
        new['predicted'],
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        digits=4,
        zero_division=0
    )

    summary = (
        f'Optimized CNN: {w_opt:.0%}\n'
        f'ResNet V1: {w_resnet:.0%}\n'
        f'ResNet V2: {w_v2:.0%}\n'
        f'Test samples: {len(actual)}\n'
        f'Test accuracy: {new["accuracy"]:.2%}\n'
        f'Macro F1: {new["macro_f1"]:.4f}\n'
        f'Target F1: {new["target_f1"]:.4f}\n'
        f'Target recall: {new["target_recall"]:.2%}\n\n'
        f'{report}'
    )

    (
        output / 'ensemble_v2_results.txt'
    ).write_text(summary)

    # Save the new ensemble configuration separately
    torch.save({
        'optimized_model': 'optimized',
        'resnet_model': 'resnet',
        'resnet_v2_model': 'resnet_v2',
        'optimized_weight': w_opt,
        'resnet_weight': w_resnet,
        'resnet_v2_weight': w_v2,
        'validation_accuracy': best['accuracy'],
        'test_accuracy': new['accuracy'],
        'macro_f1': new['macro_f1'],
        'target_f1': new['target_f1']
    }, output / 'ensemble_v2_config.pt')

    # Generate confusion matrix
    fig, ax = plt.subplots(figsize=(9, 8))

    ConfusionMatrixDisplay.from_predictions(
        actual,
        new['predicted'],
        labels=list(range(len(CLASSES))),
        display_labels=CLASSES,
        xticks_rotation=45,
        cmap='Blues',
        ax=ax
    )

    plt.title('Three-Model Ensemble Confusion Matrix')
    plt.tight_layout()

    plt.savefig(
        output / 'ensemble_v2_confusion_matrix.png',
        dpi=300
    )

    plt.close(fig)

    print('\nAll test results saved to models/')
    print('Original ensemble preserved.')


if __name__ == '__main__':
    main()
