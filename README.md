# Real-Time Facial Expression Recognition

A computer vision and deep learning project that classifies seven facial expressions from live webcam footage using convolutional neural networks and ResNet-18. The project compares progressively improved models and combines their predictions through weighted soft voting.

## Results

Recorded on the FER2013 test split (7,178 images):

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Baseline CNN | 56.74% | 0.5326 |
| Augmented CNN | 60.96% | 0.5567 |
| Advanced CNN | 65.60% | 0.6307 |
| Optimized CNN | 67.39% | 0.6505 |
| ResNet-18 V1 | 69.36% | 0.6819 |
| ResNet-18 V2 | 66.95% | 0.6623 |
| Two-model ensemble | 70.94% | 0.6957 |
| **Three-model ensemble** | **71.62%** | **0.7024** |

The three-model ensemble improved test accuracy by 14.88 percentage points over the baseline. The validation search evaluated 231 combinations in 5% weight increments. The selected ensemble combines 45% optimized CNN, 25% ResNet V1 and 30% ResNet V2. The original two-model ensemble uses 60% optimized CNN and 40% ResNet V1.

These are archived experimental measurements, not guarantees for new training runs or webcam performance. See the [three-model evaluation report](results/reported/ensemble_v2_results.txt), [two-model report](results/reported/resnet_ensemble_results.txt), and [validation weight search](results/reported/ensemble_v2_comparison.csv).

![Three-model ensemble confusion matrix](results/reported/ensemble_v2_confusion_matrix.png)

## How it works

1. OpenCV locates the largest detected face in a webcam frame.
2. The face crop is converted to grayscale; the CNN receives a 48 × 48 input and the ResNet models receive a resized 112 × 112, three-channel input with ImageNet normalization.
3. Each network produces scores over seven classes: angry, disgust, fear, happy, neutral, sad and surprise.
4. Weighted soft voting combines the model probabilities. The webcam display smooths scores over time and labels uncertain predictions rather than always forcing a class.

## Setup

Run commands from the repository root. Python 3.11 or 3.12 is recommended.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The training code selects Apple Silicon MPS, CUDA, or CPU when available. The dataset and trained checkpoints are not bundled. Follow [checkpoint setup](models/README.md) before launching the demo.

### Live webcam

```bash
python webcam.py
```

Press Q to exit, or select the original two-model ensemble:

```bash
python webcam.py --ensemble two
```

Optional browser interface:

```bash
streamlit run app.py
```

Grant camera access when prompted. The browser interface also offers both ensemble variants.

## Train and evaluate

Download FER2013 and arrange its folders as described in [data setup](data/README.md). The original experiment used 24,403 training images, 4,306 validation images and 7,178 test images; the training/validation split is seeded with 42.

Example training commands for the supported architectures (potentially lengthy; results may differ from the recorded runs):

```bash
python -m training.train --model advanced --epochs 30
python -m training.train_optimized --epochs 60 --from-model advanced
python -m training.train_resnet --epochs 50
python -m training.train_resnet_v2 --epochs 50
```

The earlier augmented CNN and optimized V2 experiments also remain in the training package. The baseline report is preserved; the supplied training script no longer exposes a baseline training option. The ResNet training scripts may download pretrained ImageNet weights.

Evaluate an individual model or search the ensemble weights on validation data, then evaluate on the separate test split:

```bash
python -m evaluation.evaluate --model optimized
python -m ensemble.ensemble_v2
python -m evaluation.evaluate_ensemble_v2
```

The search writes `models/ensemble_v2_candidates.pt`, required by the final evaluation script. The two-model experiment can be run with `python -m ensemble.ensemble_resnet`. Avoid tuning against the test split. Training scripts protect existing checkpoint/history files; move or rename old outputs before starting a new experiment. The live demo uses the archived selected weights, not the fresh search output.

## Repository structure

```text
src/                 Model architectures, dataset, inference, camera
training/            Training experiments
ensemble/            Validation weight search and ensemble experiments
evaluation/          Test evaluation and test-time augmentation
models/              Local checkpoint and generated-output directory
data/                Local dataset directory
results/reported/    Archived metrics, confusion matrices and histories
webcam.py            Desktop demo
app.py               Optional Streamlit demo
requirements.txt     Dependencies
```

## Limitations

This project classifies visible facial expressions, not a person's actual emotions or mental state. FER2013 contains imbalanced classes and low-resolution images. Accuracy may vary with lighting, camera angle, occlusion and demographic representation. The image-level split is not verified to separate identities. Scores are uncalibrated. Use only with consent; this is a research/educational prototype, not a tool for consequential decisions.

## Dataset and research

- FER2013 folder-based dataset: https://www.kaggle.com/datasets/msambare/fer2013
- Research reproduction and extensions using CNNs, ResNet-18 and probability-based ensembling.
