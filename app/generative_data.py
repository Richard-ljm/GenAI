"""Shared CIFAR-10 preprocessing for the Module 8 image generators."""

from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


PROJECT_FOLDER = Path(__file__).resolve().parent.parent
IMAGE_SIZE = 32


def load_cifar10(batch_size=64):
    """Use native 32 x 32 RGB images, scaled to [-1, 1]."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,) * 3, (0.5,) * 3),
    ])
    dataset = datasets.CIFAR10(
        root=PROJECT_FOLDER / "data", train=True, download=True, transform=transform
    )
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def image_to_pil(image):
    return transforms.ToPILImage()(((image.detach().cpu() + 1) / 2).clamp(0, 1))


def local_generator(device, seed):
    """Keep request-specific seeds from resetting the global training RNG."""
    generator = torch.Generator(device=device)
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    return generator
