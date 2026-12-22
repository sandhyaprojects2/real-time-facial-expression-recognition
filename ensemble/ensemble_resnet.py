
import torch
import csv
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    ConfusionMatrixDisplay
)

from src.model import CLASSES
from src.predict import load_model
from src.dataset import get_loaders
from training.train_resnet import get_resnet_loaders


def collect_predictions(model, loader, device):

    model.eval()

    probabilities = []
    actual = []

    with torch.inference_mode():

        for images, labels in loader:

            images = images.to(device)

            outputs = model(images)
            scores = outputs.softmax(dim=1)

            probabilities.append(scores.cpu())
            actual.extend(labels.tolist())

    return torch.cat(probabilities), actual


def evaluate_combination(
    resnet_probs,
    optimized_probs,
    actual,
    resnet_weight
):

    optimized_weight = 1 - resnet_weight

    combined_probs = (
        resnet_weight * resnet_probs
        + optimized_weight * optimized_probs
    )

    predicted = combined_probs.argmax(dim=1).tolist()

    accuracy = accuracy_score(actual, predicted)

    macro_f1 = f1_score(
        actual,
        predicted,
        labels=list(range(len(CLASSES))),
        average='macro',
        zero_division=0
    )

    return accuracy, macro_f1, predicted


def main():

    torch.manual_seed(42)

    device = torch.device(
        'mps' if torch.backends.mps.is_available()
        else 'cuda' if torch.cuda.is_available()
        else 'cpu'
    )

    print(f'Device: {device}')

    print('\nLoading models...')

    optimized = load_model('optimized').to(device)
    resnet = load_model('resnet').to(device)

    _, optimized_val, optimized_test = get_loaders(
        batch_size=64,
        augment=False
    )

    _, resnet_val, resnet_test = get_resnet_loaders(
        batch_size=64
    )

    # Verify that both models receive the same
    # validation and test images in the same order.

    optimized_val_samples = [
        optimized_val.dataset.dataset.samples[i]
        for i in optimized_val.dataset.indices
    ]

    resnet_val_samples = [
        resnet_val.dataset.dataset.samples[i]
        for i in resnet_val.dataset.indices
    ]

    assert optimized_val_samples == resnet_val_samples
    assert optimized_test.dataset.samples == resnet_test.dataset.samples

    print('\nCollecting validation predictions...')

    optimized_probs, optimized_actual = collect_predictions(
        optimized, optimized_val, device
    )

    resnet_probs, resnet_actual = collect_predictions(
        resnet, resnet_val, device
    )

    assert optimized_actual == resnet_actual

    actual = resnet_actual

    results = []

    print('\nVALIDATION ENSEMBLE RESULTS')
    print('-' * 65)

    print(
        f'{"ResNet":>10} '
        f'{"Optimized":>12} '
        f'{"Accuracy":>12} '
        f'{"Macro F1":>12}'
    )

    # Test weights from 0% to 100% in 5% increments.

    for i in range(21):

        resnet_weight = i / 20

        accuracy, macro_f1, _ = evaluate_combination(
            resnet_probs,
            optimized_probs,
            actual,
            resnet_weight
        )

        results.append({
            'resnet_weight': resnet_weight,
            'optimized_weight': 1 - resnet_weight,
            'accuracy': accuracy,
            'macro_f1': macro_f1
        })

        print(
            f'{resnet_weight:>10.0%} '
            f'{1 - resnet_weight:>12.0%} '
            f'{accuracy:>12.2%} '
            f'{macro_f1:>12.4f}'
        )

    # Select using validation accuracy,
    # with Macro F1 as the tie breaker.

    best = max(
        results,
        key=lambda r: (r['accuracy'], r['macro_f1'])
    )

    best_weight = best['resnet_weight']

    print('\nBEST VALIDATION COMBINATION')
    print('-' * 50)

    print(f'ResNet weight: {best_weight:.0%}')
    print(f'Optimized weight: {1 - best_weight:.0%}')
    print(f'Validation accuracy: {best["accuracy"]:.2%}')
    print(f'Validation Macro F1: {best["macro_f1"]:.4f}')

    # Evaluate only the selected combination on test data.

    print('\nEvaluating selected ensemble on test data...')

    optimized_test_probs, optimized_test_actual = collect_predictions(
        optimized, optimized_test, device
    )

    resnet_test_probs, resnet_test_actual = collect_predictions(
        resnet, resnet_test, device
    )

    assert optimized_test_actual == resnet_test_actual

    test_accuracy, test_f1, predicted = evaluate_combination(
        resnet_test_probs,
        optimized_test_probs,
        resnet_test_actual,
        best_weight
    )

    weighted_f1 = f1_score(
        resnet_test_actual,
        predicted,
        average='weighted',
        zero_division=0
    )

    report = classification_report(
        resnet_test_actual,
        predicted,
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        digits=4,
        zero_division=0
    )

    summary = (
        f'ResNet weight: {best_weight:.0%}\n'
        f'Optimized weight: {1 - best_weight:.0%}\n'
        f'Validation accuracy: {best["accuracy"]:.2%}\n'
        f'Validation Macro F1: {best["macro_f1"]:.4f}\n'
        f'Test samples: {len(resnet_test_actual)}\n'
        f'Test accuracy: {test_accuracy:.2%}\n'
        f'Macro F1: {test_f1:.4f}\n'
        f'Weighted F1: {weighted_f1:.4f}\n\n'
        f'{report}'
    )

    print('\nFINAL TEST RESULTS')
    print('-' * 50)
    print(summary)

    output = Path('models')
    output.mkdir(exist_ok=True)

    # Save all validation experiments.

    with (output / 'resnet_ensemble_comparison.csv').open(
        'w', newline=''
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                'resnet_weight',
                'optimized_weight',
                'accuracy',
                'macro_f1'
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    # Save final results.

    (output / 'resnet_ensemble_results.txt').write_text(
        summary
    )

    # Save the selected ensemble configuration.

    torch.save({
        'resnet_model': 'resnet',
        'optimized_model': 'optimized',
        'resnet_weight': best_weight,
        'optimized_weight': 1 - best_weight,
        'validation_accuracy': best['accuracy'],
        'test_accuracy': test_accuracy,
        'macro_f1': test_f1
    }, output / 'resnet_ensemble_config.pt')

    # Save confusion matrix.

    fig, ax = plt.subplots(figsize=(9, 8))

    ConfusionMatrixDisplay.from_predictions(
        resnet_test_actual,
        predicted,
        labels=list(range(len(CLASSES))),
        display_labels=CLASSES,
        xticks_rotation=45,
        cmap='Blues',
        ax=ax
    )

    plt.title('ResNet + Optimized CNN Ensemble')
    plt.tight_layout()

    plt.savefig(
        output / 'resnet_ensemble_confusion_matrix.png',
        dpi=300
    )

    plt.close(fig)

    # Save validation comparison graph.

    plt.figure(figsize=(10, 6))

    plt.plot(
        [r['resnet_weight'] * 100 for r in results],
        [r['accuracy'] * 100 for r in results],
        marker='o',
        label='Validation accuracy'
    )

    plt.axhline(
        y=70,
        linestyle='--',
        label='70% target'
    )

    plt.xlabel('ResNet contribution (%)')
    plt.ylabel('Validation accuracy (%)')
    plt.title('Ensemble Weight Comparison')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output / 'resnet_ensemble_comparison.png',
        dpi=300
    )

    plt.close()

    print('\nAll ensemble results saved to models/')


if __name__ == '__main__':
    main()
