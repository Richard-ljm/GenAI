import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image

from app.gan import Generator, Discriminator


project_folder = Path(__file__).resolve().parent.parent
model_folder = project_folder / "models" / "gan"
sample_folder = project_folder / "samples" / "gan"


def load_data():
    """Download MNIST and load its training images."""
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    train_data = datasets.MNIST(root=project_folder / "data", train=True, download=True, transform=transform)

    return DataLoader(train_data, batch_size=64, shuffle=True)


def train_model(generator, discriminator, train_loader, device, epochs=20):
    """Train the discriminator and generator in alternating steps."""
    generator.to(device)
    discriminator.to(device)

    criterion = nn.BCELoss()
    generator_optimizer = Adam(generator.parameters(), lr=0.0002, betas=(0.5, 0.999))
    discriminator_optimizer = Adam(discriminator.parameters(), lr=0.0002, betas=(0.5, 0.999))

    model_folder.mkdir(parents=True, exist_ok=True)
    sample_folder.mkdir(parents=True, exist_ok=True)

    # Use the same noise each epoch to compare generated images
    fixed_noise = torch.randn(64, 100, device=device)
    history = []

    for epoch in range(epochs):
        generator.train()
        discriminator.train()
        generator_loss_total = 0
        discriminator_loss_total = 0
        total = 0

        for images, _ in train_loader:
            images = images.to(device)
            batch_size = images.size(0)

            real_labels = torch.ones(batch_size, 1, device=device)
            fake_labels = torch.zeros(batch_size, 1, device=device)
            noise = torch.randn(batch_size, 100, device=device)
            fake_images = generator(noise)

            # Train the discriminator with real and generated images
            discriminator_optimizer.zero_grad()
            real_output = discriminator(images)
            fake_output = discriminator(fake_images.detach())

            real_loss = criterion(real_output, real_labels)
            fake_loss = criterion(fake_output, fake_labels)
            discriminator_loss = real_loss + fake_loss
            discriminator_loss.backward()
            discriminator_optimizer.step()

            # Train the generator to make the discriminator predict real
            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)

            generator_optimizer.zero_grad()
            output = discriminator(fake_images)
            generator_loss = criterion(output, real_labels)
            generator_loss.backward()
            generator_optimizer.step()

            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)

            generator_loss_total += generator_loss.item() * batch_size
            discriminator_loss_total += discriminator_loss.item() * batch_size
            total += batch_size

        generator_loss_average = generator_loss_total / total
        discriminator_loss_average = discriminator_loss_total / total
        history.append({
            "epoch": epoch + 1,
            "generator_loss": generator_loss_average,
            "discriminator_loss": discriminator_loss_average
        })

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Generator loss: {generator_loss_average:.4f}, "
            f"Discriminator loss: {discriminator_loss_average:.4f}",
            flush=True
        )

        # Save sample images and weights after each completed epoch
        generator.eval()
        with torch.no_grad():
            samples = (generator(fixed_noise) + 1) / 2

        save_image(samples.cpu(), sample_folder / f"epoch_{epoch + 1:02d}.png", nrow=8)
        torch.save(generator.state_dict(), model_folder / "generator.pth")
        torch.save(discriminator.state_dict(), model_folder / "discriminator.pth")

        with open(model_folder / "history.json", "w") as file:
            json.dump(history, file, indent=2)

    return history


class DigitGenerator:
    """Load the trained generator and produce one digit image."""

    def __init__(self):
        self.model = Generator()
        self.model.load_state_dict(
            torch.load(model_folder / "generator.pth", map_location="cpu", weights_only=True)
        )
        self.model.eval()

    def generate(self, seed=None):
        # A local random generator avoids changing the training random state
        random_generator = None
        if seed is not None:
            random_generator = torch.Generator().manual_seed(seed)

        noise = torch.randn(1, 100, generator=random_generator)

        with torch.no_grad():
            image = self.model(noise)[0]

        # Convert Tanh output from [-1, 1] to image values in [0, 1]
        image = (image + 1) / 2
        return transforms.ToPILImage()(image.clamp(0, 1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("epochs must be at least 1")

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)

    train_loader = load_data()
    generator = Generator()
    discriminator = Discriminator()
    train_model(generator, discriminator, train_loader, device, args.epochs)
