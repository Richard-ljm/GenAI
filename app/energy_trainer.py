"""Train the CIFAR-10 EBM: python -m app.energy_trainer."""

import argparse
import json
from pathlib import Path

import torch
from torch.optim import Adam
from torchvision.utils import save_image

from app.energy import EnergyModel, ReplayBuffer, langevin_sample
from app.generative_data import (
    IMAGE_SIZE, PROJECT_FOLDER, image_to_pil, load_cifar10, local_generator,
)


MODEL_FOLDER = PROJECT_FOLDER / "models" / "energy"
SAMPLE_FOLDER = PROJECT_FOLDER / "samples" / "energy"


def train_model(model, train_loader, device, epochs=30, learning_rate=1e-4,
                sampling_steps=60, step_size=10.0, noise_std=0.005,
                regularization=0.1, output_folder=MODEL_FOLDER,
                sample_folder=SAMPLE_FOLDER, max_batches=None, sample_count=16,
                sample_every=5):
    model.to(device)
    optimizer = Adam(model.parameters(), lr=learning_rate, betas=(0.0, 0.999))
    replay = ReplayBuffer()
    output_folder = Path(output_folder)
    sample_folder = Path(sample_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    if sample_count:
        sample_folder.mkdir(parents=True, exist_ok=True)
    sampling_config = {"steps": sampling_steps, "step_size": step_size, "noise_std": noise_std}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        loss_total, real_total, fake_total, count = 0.0, 0.0, 0.0, 0
        for batch_index, (images, _) in enumerate(train_loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            real_images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            # The sampler requests dE/d(image); no model optimizer runs here.
            fake_images = langevin_sample(
                model, replay.draw(len(images), device), **sampling_config
            )
            replay.update(fake_images)
            # Detached negatives keep model training independent of the chain.
            real_energy = model(real_images)
            fake_energy = model(fake_images.detach())
            contrastive_loss = real_energy.mean() - fake_energy.mean()
            penalty = regularization * (real_energy.square().mean() + fake_energy.square().mean())
            loss = contrastive_loss + penalty
            loss.backward()  # Now differentiate with respect to model parameters.
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_total += loss.item() * len(images)
            real_total += real_energy.mean().item() * len(images)
            fake_total += fake_energy.mean().item() * len(images)
            count += len(images)
        if not count:
            raise ValueError("The training loader must contain at least one batch.")
        row = {
            "epoch": epoch, "loss": loss_total / count,
            "real_energy": real_total / count, "fake_energy": fake_total / count,
            "images": count,
        }
        history.append(row)
        print(
            f"Epoch {epoch}/{epochs}, loss: {row['loss']:.6f}, "
            f"real E: {row['real_energy']:.4f}, fake E: {row['fake_energy']:.4f}", flush=True
        )
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": {"base_channels": model.network[0].out_channels},
            "sampling": sampling_config, "epoch": epoch,
            "dataset": "CIFAR-10", "image_size": IMAGE_SIZE,
        }, output_folder / "model.pth")
        (output_folder / "history.json").write_text(json.dumps(history, indent=2))
        if sample_count and (epoch % sample_every == 0 or epoch == epochs):
            rng = local_generator(device, 42)
            initial = torch.rand(sample_count, 3, IMAGE_SIZE, IMAGE_SIZE,
                                 device=device, generator=rng) * 2 - 1
            samples = langevin_sample(model, initial, generator=rng, **sampling_config)
            save_image((samples.cpu() + 1) / 2, sample_folder / f"epoch_{epoch:03d}.png", nrow=4)
    return history


class EnergyGenerator:
    def __init__(self, checkpoint_path=None):
        path = MODEL_FOLDER / "model.pth" if checkpoint_path is None else checkpoint_path
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        self.model = EnergyModel(**checkpoint["config"])
        self.model.load_state_dict(checkpoint["model_state_dict"])
        # Weights stay fixed at inference; input gradients are still enabled.
        self.model.eval().requires_grad_(False)
        self.sampling_config = checkpoint["sampling"]

    def generate(self, seed=None, steps=None):
        rng = local_generator("cpu", seed)
        initial = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE, generator=rng) * 2 - 1
        config = dict(self.sampling_config)
        if steps is not None:
            config["steps"] = steps
        images = langevin_sample(self.model, initial, generator=rng, **config)
        return image_to_pil(images[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--sampling-steps", type=int, default=60)
    parser.add_argument("--step-size", type=float, default=10.0)
    parser.add_argument("--noise-std", type=float, default=0.005)
    parser.add_argument("--regularization", type=float, default=0.1)
    parser.add_argument("--max-batches", type=int, help="Limit batches per epoch for a smoke run.")
    parser.add_argument("--sample-count", type=int, default=16, help="Set to 0 to skip sample grids.")
    parser.add_argument("--sample-every", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=MODEL_FOLDER)
    parser.add_argument("--sample-dir", type=Path, default=SAMPLE_FOLDER)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.sampling_steps, args.base_channels, args.sample_every) < 1:
        parser.error("epochs, batch-size, sampling-steps, base-channels, sample-every must be positive")
    if args.learning_rate <= 0 or args.step_size <= 0:
        parser.error("learning-rate and step-size must be positive")
    if min(args.noise_std, args.regularization, args.sample_count) < 0:
        parser.error("noise-std, regularization, sample-count must be nonnegative")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("max-batches must be positive")
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    train_model(
        EnergyModel(args.base_channels), load_cifar10(args.batch_size), device,
        args.epochs, args.learning_rate, args.sampling_steps, args.step_size,
        args.noise_std, args.regularization, args.output_dir, args.sample_dir,
        args.max_batches, args.sample_count, args.sample_every,
    )


if __name__ == "__main__":
    main()
