import itertools
import csv
from pathlib import Path

import torch
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, f1_score

from src.dataset import get_loaders
from src.predict import load_model


MODEL_NAMES = {
    'A': 'baseline',
    'B': 'augmented',
    'C': 'advanced'
}


def collect_predictions():

    device = torch.device(
        'mps' if torch.backends.mps.is_available()
        else 'cuda' if torch.cuda.is_available()
        else 'cpu'
    )

    print('Evaluating on:', device)

    _, val, _ = get_loaders()

    predictions = {}
    actual = []

    for name, filename in MODEL_NAMES.items():

        print(f'\nEvaluating Model {name}: {filename}')

        model = load_model(filename).to(device)

        model_predictions = []
        model_labels = []

        with torch.inference_mode():

            for images, labels in val:

                images = images.to(device)

                outputs = model(images)

                probabilities = outputs.softmax(dim=1)

                model_predictions.append(
                    probabilities.cpu()
                )

                model_labels.extend(labels.tolist())

        predictions[name] = torch.cat(model_predictions)

        if not actual:
            actual = model_labels
        elif actual != model_labels:
            raise ValueError('Validation labels do not match.')

        print(f'Model {name} predictions collected.')

        del model

    return predictions, actual


def evaluate_combinations(predictions, actual):

    results = []

    model_names = list(predictions.keys())

    for size in range(1, len(model_names) + 1):

        combinations = itertools.combinations(
            model_names,
            size
        )

        for combination in combinations:

            selected = [
                predictions[name]
                for name in combination
            ]

            # Soft voting: average prediction probabilities
            averaged = torch.stack(selected).mean(dim=0)

            predicted = averaged.argmax(dim=1).tolist()

            accuracy = accuracy_score(actual, predicted)

            macro_f1 = f1_score(
                actual,
                predicted,
                average='macro',
                zero_division=0
            )

            result = {
                'combination': ' + '.join(combination),
                'models': size,
                'accuracy': accuracy,
                'macro_f1': macro_f1
            }

            results.append(result)

    return results


def save_results(results):

    Path('models').mkdir(exist_ok=True)

    with open(
        'models/ensemble_results.csv',
        'w',
        newline=''
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                'combination',
                'models',
                'accuracy',
                'macro_f1'
            ]
        )

        writer.writeheader()
        writer.writerows(results)


def create_graph(results):

    names = [
        result['combination']
        for result in results
    ]

    accuracies = [
        result['accuracy'] * 100
        for result in results
    ]

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        names,
        accuracies,
        color='steelblue'
    )

    plt.bar_label(
        bars,
        fmt='%.2f%%',
        padding=3
    )

    plt.axhline(
        y=75,
        color='red',
        linestyle='--',
        label='Target: 75%'
    )

    plt.title('Combinatorial Ensemble Comparison')
    plt.xlabel('Model Combination')
    plt.ylabel('Validation Accuracy (%)')
    plt.ylim(0, 100)
    plt.legend()
    plt.tight_layout()

    plt.savefig('models/ensemble_comparison.png')
    plt.close()


def main():

    predictions, actual = collect_predictions()

    results = evaluate_combinations(
        predictions,
        actual
    )

    results.sort(
        key=lambda result: result['accuracy'],
        reverse=True
    )

    print('\nCOMBINATORIAL ENSEMBLE RESULTS')
    print('-' * 55)

    for result in results:

        print(
            f"{result['combination']:15} | "
            f"Accuracy: {result['accuracy']:.2%} | "
            f"Macro F1: {result['macro_f1']:.4f}"
        )

    best = results[0]

    print('\nBest combination:', best['combination'])
    print(f"Best accuracy: {best['accuracy']:.2%}")
    print('Total combinations:', len(results))

    save_results(results)
    create_graph(results)

    print('\nResults saved successfully.')


if __name__ == '__main__':
    main()
