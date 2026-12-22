
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.model import (
    EmotionCNN,
    ImprovedEmotionCNN,
    ResNetEmotionCNN,
    CLASSES
)

from src.dataset import preprocess


# ResNet preprocessing
resnet_preprocess = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((112, 112)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.485, 0.456, 0.406),
        (0.229, 0.224, 0.225)
    )
])


def load_model(model_name='emotion'):

    path = Path(f'models/{model_name}.pt')

    if not path.exists():
        raise FileNotFoundError(
            f'Model not found: {path}'
        )

    checkpoint = torch.load(
        path,
        map_location='cpu',
        weights_only=True
    )

    if checkpoint['classes'] != CLASSES:
        raise ValueError(
            'Checkpoint class order does not match.'
        )

    architecture = checkpoint.get(
        'architecture', 'baseline'
    )

    if architecture == 'resnet18':
        model = ResNetEmotionCNN(pretrained=False)

    elif architecture == 'advanced':
        model = ImprovedEmotionCNN()

    elif architecture in ('baseline', 'augmented'):
        model = EmotionCNN()

    else:
        raise ValueError(
            f'Unknown architecture: {architecture}'
        )

    model.load_state_dict(checkpoint['weights'])

    return model.eval()


# Load a published ensemble without requiring a serialized configuration.
# These weights match the archived evaluation reports.
ENSEMBLES = {
    'two': {'optimized': 0.60, 'resnet': 0.40},
    'three': {'optimized': 0.45, 'resnet': 0.25, 'resnet_v2': 0.30},
}


def load_ensemble(version='three'):
    if version not in ENSEMBLES:
        raise ValueError(f'Unknown ensemble: {version}')

    device = torch.device(
        'mps' if torch.backends.mps.is_available()
        else 'cuda' if torch.cuda.is_available()
        else 'cpu'
    )
    weights = ENSEMBLES[version].copy()
    missing = [
        f'models/{name}.pt' for name in weights
        if not Path(f'models/{name}.pt').is_file()
    ]
    if missing:
        raise FileNotFoundError(
            'Missing checkpoints: ' + ', '.join(missing)
            + '. See models/README.md for setup.'
        )

    return {
        'models': {
            name: load_model(name).to(device) for name in weights
        },
        'weights': weights,
        'device': device,
    }


# Individual model prediction
@torch.inference_mode()
def predict(model, face):

    device = next(model.parameters()).device

    image = Image.fromarray(face)

    if isinstance(model, ResNetEmotionCNN):
        image = resnet_preprocess(image)
    else:
        image = preprocess(image)

    image = image.unsqueeze(0).to(device)

    scores = model(image).softmax(dim=1)[0]

    return dict(
        zip(CLASSES, scores.cpu().tolist())
    )


# Ensemble prediction: combine model probability vectors using soft voting.
@torch.inference_mode()
def predict_ensemble(ensemble, face):
    combined = {label: 0.0 for label in CLASSES}

    for name, model in ensemble['models'].items():
        scores = predict(model, face)
        for label in CLASSES:
            combined[label] += ensemble['weights'][name] * scores[label]

    return combined
