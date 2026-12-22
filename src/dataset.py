
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import torch
from src.model import CLASSES


# Original preprocessing
preprocess = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


# Improved training preprocessing
train_preprocess = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((48, 48)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.RandomAffine(
        degrees=0,
        translate=(0.1, 0.1),
        scale=(0.9, 1.1)
    ),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def get_loaders(batch_size=64, augment=False):
    root = Path('data')

    if not (root / 'train').is_dir() or not (root / 'test').is_dir():
        raise SystemExit(
            'Add FER2013 train/ and test/ folders inside data/.'
        )

    train_transform = train_preprocess if augment else preprocess

    train_data = datasets.ImageFolder(
        root / 'train',
        transform=train_transform
    )

    val_data = datasets.ImageFolder(
        root / 'train',
        transform=preprocess
    )

    test_data = datasets.ImageFolder(
        root / 'test',
        transform=preprocess
    )

    if train_data.classes != CLASSES or test_data.classes != CLASSES:
        raise ValueError(f'Expected class folders: {CLASSES}')

    # Preserve the original training and validation split
    val_size = max(1, int(len(train_data) * 0.15))
    train_size = len(train_data) - val_size

    generator = torch.Generator().manual_seed(42)

    indices = torch.randperm(
        len(train_data),
        generator=generator
    ).tolist()

    train_indices = indices[:train_size]
    val_indices = indices[train_size:]

    train = Subset(train_data, train_indices)
    val = Subset(val_data, val_indices)

    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(val, batch_size=batch_size),
        DataLoader(test_data, batch_size=batch_size)
    )
