"""Energy network, input-gradient Langevin sampling, and replay buffer."""

import math

import torch
from torch import nn


class EnergyModel(nn.Module):
    """Return one unconstrained scalar energy per RGB image (lower is better)."""

    def __init__(self, base_channels=32):
        super().__init__()
        c = base_channels
        # No BatchNorm: an image's energy must not depend on the other images.
        self.network = nn.Sequential(
            nn.Conv2d(3, c, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(c, c * 2, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(c * 2, c * 4, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(c * 4, c * 4, 3, padding=1), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c * 4, 1),
        )

    def forward(self, images):
        return self.network(images).squeeze(1)


def langevin_sample(model, initial_images, steps=60, step_size=10.0,
                    noise_std=0.005, generator=None):
    """Update images, never model weights: x <- x - eta*dE/dx + sigma*noise.

    This is a finite, clamped Langevin chain. The default noise/step sizes use
    a low effective temperature T = sigma**2 / (2*eta), rather than T=1.
    It is an approximate negative sampler, not an exact equilibrium draw.
    """
    if steps < 1 or not math.isfinite(step_size) or step_size <= 0:
        raise ValueError("steps and step_size must be positive.")
    if not math.isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and nonnegative.")
    images = initial_images.detach().clone()
    # enable_grad is essential even when the caller uses torch.no_grad().
    with torch.enable_grad():
        for _ in range(steps):
            images.requires_grad_(True)
            energy = model(images).sum()
            # Only request input derivatives; do not accumulate parameter .grad.
            gradient, = torch.autograd.grad(energy, images)
            with torch.no_grad():
                images = images - step_size * gradient
                if noise_std:
                    noise = torch.randn(images.shape, device=images.device, generator=generator)
                    images = images + noise_std * noise
                images.clamp_(-1, 1)
            images = images.detach()  # Do not backpropagate through the chain.
    return images


class ReplayBuffer:
    """Reuse negatives while restarting 5% of chains from uniform noise."""

    def __init__(self, capacity=10000):
        self.capacity = capacity
        self.images = torch.empty(0, 3, 32, 32)

    def draw(self, count, device):
        fresh = torch.rand(count, 3, 32, 32) * 2 - 1
        if len(self.images):
            old = self.images[torch.randint(len(self.images), (count,))]
            restart = torch.rand(count, 1, 1, 1) < 0.05
            fresh = torch.where(restart, fresh, old)
        return fresh.to(device)

    def update(self, images):
        self.images = torch.cat((images.detach().cpu(), self.images))[:self.capacity]
