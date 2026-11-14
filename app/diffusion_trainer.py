"""Train the CIFAR-10 diffusion model: python -m app.diffusion_trainer."""

import argparse
import json
from pathlib import Path

import torch
from torch.optim import Adam
from torchvision.utils import save_image

from app.diffusion import DiffusionModel
from app.generative_data import (
    IMAGE_SIZE, PROJECT_FOLDER, image_to_pil, load_cifar10, local_generator,
)


MODEL_FOLDER = PROJECT_FOLDER / "models" / "diffusion"
SAMPLE_FOLDER = PROJECT_FOLDER / "samples" / "diffusion"


def train_model(model, train_loader, device, epochs=50, learning_rate=2e-4,
                output_folder=MODEL_FOLDER, sample_folder=SAMPLE_FOLDER,
                max_batches=None, sample_count=16, sample_every=5):
    model.to(device)
    optimizer = Adam(model.parameters(), lr=learning_rate)
    output_folder = Path(output_folder)
    sample_folder = Path(sample_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    if sample_count:
        sample_folder.mkdir(parents=True, exist_ok=True)
    config = {
        "timesteps": model.timesteps,
        "base_channels": model.network.input.conv1.out_channels,
        "time_dimension": model.network.time[1].in_features,
    }
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_total, count = 0.0, 0
        for batch_index, (images, _) in enumerate(train_loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = model.training_loss(images)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_total += loss.item() * len(images)
            count += len(images)
        if not count:
            raise ValueError("The training loader must contain at least one batch.")
        history.append({"epoch": epoch, "noise_mse": loss_total / count, "images": count})
        print(f"Epoch {epoch}/{epochs}, noise MSE: {loss_total / count:.6f}", flush=True)
        torch.save({
            "model_state_dict": model.state_dict(), "config": config,
            "epoch": epoch, "dataset": "CIFAR-10", "image_size": IMAGE_SIZE,
        }, output_folder / "model.pth")
        (output_folder / "history.json").write_text(json.dumps(history, indent=2))
        if sample_count and (epoch % sample_every == 0 or epoch == epochs):
            samples = model.sample(sample_count, generator=local_generator(device, 42))
            save_image((samples.cpu() + 1) / 2, sample_folder / f"epoch_{epoch:03d}.png", nrow=4)
    return history


class DiffusionGenerator:
    def __init__(self, checkpoint_path=None):
        path = MODEL_FOLDER / "model.pth" if checkpoint_path is None else checkpoint_path
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model = DiffusionModel(**checkpoint["config"])
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval().requires_grad_(False)

    def generate(self, seed=None):
        images = self.model.sample(generator=local_generator("cpu", seed))
        return image_to_pil(images[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--timesteps", type=int, default=1000)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-batches", type=int, help="Limit batches per epoch for a smoke run.")
    parser.add_argument("--sample-count", type=int, default=16, help="Set to 0 to skip sample grids.")
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=MODEL_FOLDER)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_FOLDER)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.sample_every) < 1 or args.timesteps < 2:
        parser.error("epochs, batch-size, sample-every must be positive; timesteps must be >= 2")
    if args.learning_rate <= 0 or args.sample_count < 0:
        parser.error("learning-rate must be positive and sample-count nonnegative")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("max-batches must be positive")
    if args.base_channels < 8 or args.base_channels % 8:
        parser.error("base-channels must be a positive multiple of 8")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    train_model(
        DiffusionModel(args.timesteps, args.base_channels), load_cifar10(args.batch_size),
        device, args.epochs, args.learning_rate, args.output_dir, args.sample_dir,
        args.max_batches, args.sample_count, args.sample_every,
    )


if __name__ == "__main__":
    main()
