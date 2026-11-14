"""A time-conditioned U-Net and denoising diffusion probabilistic model."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Interleave sin(t / 10000**(2i/d)) and cos(t / 10000**(2i/d))."""

    def __init__(self, dimension=128, max_period=10000):
        super().__init__()
        if dimension < 2 or dimension % 2:
            raise ValueError("The embedding dimension must be a positive even number.")
        frequencies = torch.exp(
            -math.log(max_period) * torch.arange(0, dimension, 2) / dimension
        )
        self.register_buffer("frequencies", frequencies)

    def forward(self, timesteps):
        angles = timesteps.float()[:, None] * self.frequencies[None, :]
        return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)


class TimeBlock(nn.Module):
    def __init__(self, in_channels, out_channels, time_dimension):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.time_projection = nn.Linear(time_dimension, out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.shortcut = (
            nn.Identity() if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, images, time_embedding):
        hidden = F.silu(self.norm1(self.conv1(images)))
        hidden = hidden + self.time_projection(time_embedding)[:, :, None, None]
        hidden = F.silu(self.norm2(self.conv2(hidden)))
        return hidden + self.shortcut(images)


class UNet(nn.Module):
    """Three down/up stages with skip connections; predict RGB Gaussian noise."""

    def __init__(self, base_channels=32, time_dimension=128):
        super().__init__()
        if base_channels < 8 or base_channels % 8:
            raise ValueError("base_channels must be a positive multiple of 8.")
        c = base_channels
        self.time = nn.Sequential(
            SinusoidalTimeEmbedding(time_dimension),
            nn.Linear(time_dimension, time_dimension),
            nn.SiLU(),
            nn.Linear(time_dimension, time_dimension),
        )
        self.input = TimeBlock(3, c, time_dimension)
        self.down1 = nn.Conv2d(c, c * 2, 4, stride=2, padding=1)
        self.encoder1 = TimeBlock(c * 2, c * 2, time_dimension)
        self.down2 = nn.Conv2d(c * 2, c * 4, 4, stride=2, padding=1)
        self.encoder2 = TimeBlock(c * 4, c * 4, time_dimension)
        self.down3 = nn.Conv2d(c * 4, c * 4, 4, stride=2, padding=1)
        self.bottleneck = TimeBlock(c * 4, c * 4, time_dimension)
        self.up3 = nn.ConvTranspose2d(c * 4, c * 4, 4, stride=2, padding=1)
        self.decoder2 = TimeBlock(c * 8, c * 4, time_dimension)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 4, stride=2, padding=1)
        self.decoder1 = TimeBlock(c * 4, c * 2, time_dimension)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 4, stride=2, padding=1)
        self.decoder0 = TimeBlock(c * 2, c, time_dimension)
        self.output = nn.Conv2d(c, 3, 1)

    def forward(self, images, timesteps):
        embedding = self.time(timesteps)
        skip0 = self.input(images, embedding)
        skip1 = self.encoder1(self.down1(skip0), embedding)
        skip2 = self.encoder2(self.down2(skip1), embedding)
        hidden = self.bottleneck(self.down3(skip2), embedding)
        hidden = self.decoder2(torch.cat((self.up3(hidden), skip2), dim=1), embedding)
        hidden = self.decoder1(torch.cat((self.up2(hidden), skip1), dim=1), embedding)
        hidden = self.decoder0(torch.cat((self.up1(hidden), skip0), dim=1), embedding)
        return self.output(hidden)


class DiffusionModel(nn.Module):
    """DDPM noise prediction with a linear beta schedule and posterior sampling."""

    def __init__(self, timesteps=1000, base_channels=32, time_dimension=128):
        super().__init__()
        if timesteps < 2:
            raise ValueError("timesteps must be at least 2.")
        self.timesteps = timesteps
        self.network = UNet(base_channels, time_dimension)
        betas = torch.linspace(1e-4, 0.02, timesteps)
        alphas = 1 - betas
        alpha_bars = alphas.cumprod(0)
        previous_bars = F.pad(alpha_bars[:-1], (1, 0), value=1.0)
        self.register_buffer("betas", betas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer(
            "posterior_variance", betas * (1 - previous_bars) / (1 - alpha_bars)
        )
        self.register_buffer(
            "posterior_x0_coefficient", betas * previous_bars.sqrt() / (1 - alpha_bars)
        )
        self.register_buffer(
            "posterior_xt_coefficient",
            alphas.sqrt() * (1 - previous_bars) / (1 - alpha_bars),
        )

    def add_noise(self, clean_images, timesteps, noise):
        alpha_bar = self.alpha_bars[timesteps][:, None, None, None]
        return alpha_bar.sqrt() * clean_images + (1 - alpha_bar).sqrt() * noise

    def training_loss(self, clean_images):
        timesteps = torch.randint(
            self.timesteps, (clean_images.size(0),), device=clean_images.device
        )
        noise = torch.randn_like(clean_images)
        noisy_images = self.add_noise(clean_images, timesteps, noise)
        predicted_noise = self.network(noisy_images, timesteps)
        return F.mse_loss(predicted_noise, noise)

    @torch.no_grad()
    def sample(self, count=1, image_size=32, generator=None):
        device = self.betas.device
        images = torch.randn(count, 3, image_size, image_size, device=device, generator=generator)
        was_training = self.training
        self.eval()
        try:
            for step in reversed(range(self.timesteps)):
                timesteps = torch.full((count,), step, device=device, dtype=torch.long)
                predicted_noise = self.network(images, timesteps)
                alpha_bar = self.alpha_bars[step]
                predicted_clean = (
                    (images - (1 - alpha_bar).sqrt() * predicted_noise) / alpha_bar.sqrt()
                ).clamp(-1, 1)
                mean = (
                    self.posterior_x0_coefficient[step] * predicted_clean
                    + self.posterior_xt_coefficient[step] * images
                )
                if step > 0:
                    noise = torch.randn(images.shape, device=device, generator=generator)
                    images = mean + self.posterior_variance[step].sqrt() * noise
                else:
                    images = mean  # The final reverse step adds no noise.
        finally:
            self.train(was_training)
        return images.clamp(-1, 1)
