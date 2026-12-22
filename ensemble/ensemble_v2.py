import csv
import torch
from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    precision_recall_fscore_support
)

from src.predict import load_model
from src.model import CLASSES
from src.dataset import get_loaders
from training.train_resnet import get_resnet_loaders


TARGET_CLASSES = ['angry', 'disgust', 'fear', 'sad']

TARGET_INDICES = [
    CLASSES.index(label)
    for label in TARGET_CLASSES
]


@torch.inference_mode()
def collect_predictions(model, loader, device):

    model.eval()

    probabilities = []
    actual = []

    for images, labels in loader:

        images = images.to(device)

        scores = model(images).softmax(dim=1)

        probabilities.append(scores.cpu())
        actual.extend(labels.tolist())

    return torch.cat(probabilities), actual


def evaluate(probs, actual):

    predicted = probs.argmax(dim=1).tolist()

    accuracy = accuracy_score(
        actual, predicted
    )

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            actual,
            predicted,
            labels=list(range(len(CLASSES))),
            zero_division=0
        )
    )

    macro_f1 = f1.mean()

    target_f1 = f1[TARGET_INDICES].mean()

    target_recall = recall[TARGET_INDICES].mean()

    return {
        'accuracy': float(accuracy),
        'macro_f1': float(macro_f1),
        'target_f1': float(target_f1),
        'target_recall': float(target_recall),
        'predicted': predicted
    }


def print_report(name, result, actual):

    print('\n' + name)
    print('-' * 65)

    print(f'Accuracy: {result["accuracy"]:.2%}')
    print(f'Macro F1: {result["macro_f1"]:.4f}')
    print(f'Target F1: {result["target_f1"]:.4f}')
    print(f'Target recall: {result["target_recall"]:.2%}')

    print(classification_report(
        actual,
        result['predicted'],
        labels=list(range(len(CLASSES))),
        target_names=CLASSES,
        digits=4,
        zero_division=0
    ))


def main():

    torch.manual_seed(42)

    device = torch.device(
        'mps' if torch.backends.mps.is_available()
        else 'cuda' if torch.cuda.is_available()
        else 'cpu'
    )

    print(f'Device: {device}')

    _, optimized_val, _ = get_loaders(
        batch_size=64,
        augment=False
    )

    _, resnet_val, _ = get_resnet_loaders(
        batch_size=64
    )

    optimized_samples = [
        optimized_val.dataset.dataset.samples[i]
        for i in optimized_val.dataset.indices
    ]

    resnet_samples = [
        resnet_val.dataset.dataset.samples[i]
        for i in resnet_val.dataset.indices
    ]

    assert optimized_samples == resnet_samples

    models = [
        ('optimized', optimized_val),
        ('resnet', resnet_val),
        ('resnet_v2', resnet_val)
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

    # Our existing two-model ensemble

    original_probs = (
        0.60 * optimized
        + 0.40 * resnet
    )

    original = evaluate(
        original_probs, actual
    )

    print_report(
        'CURRENT TWO-MODEL ENSEMBLE',
        original,
        actual
    )

    results = []

    print('\nTesting 231 weight combinations...')

    # Test all combinations in increments of 5%.

    for i in range(21):

        for j in range(21 - i):

            k = 20 - i - j

            w_opt = i / 20
            w_resnet = j / 20
            w_v2 = k / 20

            combined = (
                w_opt * optimized
                + w_resnet * resnet
                + w_v2 * resnet_v2
            )

            result = evaluate(
                combined, actual
            )

            results.append({
                'optimized_weight': w_opt,
                'resnet_weight': w_resnet,
                'resnet_v2_weight': w_v2,
                'accuracy': result['accuracy'],
                'macro_f1': result['macro_f1'],
                'target_f1': result['target_f1'],
                'target_recall': result['target_recall']
            })

    best_accuracy = max(
        results,
        key=lambda r: (
            r['accuracy'],
            r['macro_f1']
        )
    )

    best_macro = max(
        results,
        key=lambda r: (
            r['macro_f1'],
            r['accuracy']
        )
    )

    best_target = max(
        results,
        key=lambda r: (
            r['target_f1'],
            r['macro_f1']
        )
    )

    # Allow at most a 0.5 percentage-point
    # reduction in overall validation accuracy.

    eligible = [
        r for r in results
        if r['accuracy'] >= original['accuracy'] - 0.005
        and r['macro_f1'] >= original['macro_f1']
    ]

    best_balanced = max(
        eligible,
        key=lambda r: (
            r['target_f1'],
            r['macro_f1'],
            r['accuracy']
        )
    )

    candidates = {
        'Highest accuracy': best_accuracy,
        'Highest Macro F1': best_macro,
        'Highest targeted F1': best_target,
        'Best balanced model': best_balanced
    }

    print('\nBEST COMBINATIONS')
    print('-' * 85)

    for name, candidate in candidates.items():

        print(f'\n{name}')

        print(
            f'Optimized: '
            f'{candidate["optimized_weight"]:.0%}'
        )

        print(
            f'ResNet V1: '
            f'{candidate["resnet_weight"]:.0%}'
        )

        print(
            f'ResNet V2: '
            f'{candidate["resnet_v2_weight"]:.0%}'
        )

        print(
            f'Accuracy: '
            f'{candidate["accuracy"]:.2%}'
        )

        print(
            f'Macro F1: '
            f'{candidate["macro_f1"]:.4f}'
        )

        print(
            f'Target F1: '
            f'{candidate["target_f1"]:.4f}'
        )

        print(
            f'Target recall: '
            f'{candidate["target_recall"]:.2%}'
        )

        combined = (
            candidate['optimized_weight'] * optimized
            + candidate['resnet_weight'] * resnet
            + candidate['resnet_v2_weight'] * resnet_v2
        )

        result = evaluate(combined, actual)

        print_report(
            'Classification report',
            result,
            actual
        )

    output = Path('models')
    output.mkdir(exist_ok=True)

    with (
        output / 'ensemble_v2_comparison.csv'
    ).open('w', newline='') as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    torch.save({
        'candidates': candidates,
        'dataset': 'validation'
    }, output / 'ensemble_v2_candidates.pt')

    print('\nAll validation results saved.')
    print('Existing ensemble remains unchanged.')


if __name__ == '__main__':
    main()
