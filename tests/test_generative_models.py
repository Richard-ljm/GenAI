"""Gradient, DDPM, checkpoint, and API checks without downloading datasets."""

import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.diffusion import DiffusionModel, SinusoidalTimeEmbedding, UNet
from app.diffusion_trainer import DiffusionGenerator, train_model as train_diffusion
from app.energy import EnergyModel, ReplayBuffer, langevin_sample
from app.energy_trainer import EnergyGenerator, train_model as train_energy


class GenerativeModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Small checks run faster with a modest CPU thread count.
        cls.previous_threads = torch.get_num_threads()
        torch.set_num_threads(2)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.previous_threads)

    def test_time_embedding_and_unet_shape(self):
        embedding = SinusoidalTimeEmbedding(8)(torch.tensor([1]))[0]
        expected = torch.tensor([
            0.84147098, 0.54030231, 0.09983342, 0.99500417,
            0.00999983, 0.99995000, 0.00100000, 0.99999950,
        ])
        torch.testing.assert_close(embedding, expected)
        network = UNet(base_channels=8, time_dimension=16)
        with torch.no_grad():
            for size in (32, 64):
                images = torch.randn(2, 3, size, size)
                self.assertEqual(network(images, torch.tensor([0, 3])).shape, images.shape)

    def test_forward_noise_and_reverse_posterior(self):
        model = DiffusionModel(timesteps=4, base_channels=8, time_dimension=16)
        clean = torch.randn(2, 3, 32, 32)
        noise = torch.randn_like(clean)
        timesteps = torch.tensor([0, 3])
        bars = model.alpha_bars[timesteps].view(2, 1, 1, 1)
        torch.testing.assert_close(
            model.add_noise(clean, timesteps, noise),
            bars.sqrt() * clean + (1 - bars).sqrt() * noise,
        )
        self.assertEqual(model.posterior_variance[0].item(), 0.0)
        # A one-pixel oracle predicts the exact noise for clean image zero.
        # The final reverse step must recover zero and must not add noise.
        class Oracle(nn.Module):
            def forward(self, images, timesteps):
                return images / (1 - model.alpha_bars[timesteps])[:, None, None, None].sqrt()
        model.network = Oracle()
        images = model.sample(2, generator=torch.Generator().manual_seed(42))
        torch.testing.assert_close(images, torch.zeros_like(images), atol=1e-5, rtol=0)
        self.assertFalse(images.requires_grad)

    def test_langevin_lowers_energy_without_weight_gradients(self):
        class QuadraticEnergy(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor(1.0))

            def forward(self, images):
                return self.weight * images.square().flatten(1).sum(1)

        model = QuadraticEnergy()
        initial = torch.full((2, 3, 4, 4), 0.5, requires_grad=True)
        before = model(initial).detach()
        with torch.no_grad():
            sampled = langevin_sample(model, initial, steps=3, step_size=0.1, noise_std=0)
        self.assertTrue(torch.all(model(sampled) < before))
        self.assertIsNone(model.weight.grad)
        self.assertIsNone(initial.grad)
        self.assertFalse(sampled.requires_grad)
        self.assertTrue(model.weight.requires_grad)
        torch.testing.assert_close(initial, torch.full_like(initial, 0.5))
        torch.testing.assert_close(model.weight, torch.tensor(1.0))
        # Existing weight gradients must also remain untouched by sampling.
        model.weight.grad = torch.tensor(9.0)
        langevin_sample(model, initial, steps=1, step_size=0.1, noise_std=0)
        torch.testing.assert_close(model.weight.grad, torch.tensor(9.0))

    def test_energy_training_updates_weights_and_replay_detaches(self):
        model = EnergyModel(base_channels=8)
        real = torch.rand(2, 3, 32, 32) * 2 - 1
        negatives = langevin_sample(model, torch.zeros_like(real), steps=2)
        before = [p.detach().clone() for p in model.parameters()]
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        real_energy, fake_energy = model(real), model(negatives)
        loss = real_energy.mean() - fake_energy.mean()
        loss = loss + 0.1 * (real_energy.square().mean() + fake_energy.square().mean())
        loss.backward()
        self.assertTrue(all(p.grad is not None for p in model.parameters()))
        optimizer.step()
        self.assertTrue(any(not torch.equal(p, old) for p, old in zip(model.parameters(), before)))
        buffer = ReplayBuffer(capacity=3)
        buffer.update(real.requires_grad_())
        buffer.update(real)
        self.assertEqual(len(buffer.images), 3)
        self.assertFalse(buffer.images.requires_grad)
        self.assertEqual(buffer.draw(4, "cpu").shape, (4, 3, 32, 32))

    def test_training_checkpoints_and_seeded_generation(self):
        loader = DataLoader(TensorDataset(torch.rand(4, 3, 32, 32) * 2 - 1, torch.zeros(4)), batch_size=2)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            diffusion = DiffusionModel(4, 8, 16)
            before = diffusion.network.output.weight.detach().clone()
            history = train_diffusion(
                diffusion, loader, "cpu", epochs=1, output_folder=folder / "diffusion",
                sample_folder=folder / "diffusion_samples", max_batches=1, sample_count=2,
            )
            self.assertEqual(history[0]["images"], 2)
            self.assertFalse(torch.equal(before, diffusion.network.output.weight))
            energy = EnergyModel(8)
            train_energy(
                energy, loader, "cpu", epochs=1, sampling_steps=2,
                output_folder=folder / "energy", sample_folder=folder / "energy_samples",
                max_batches=1, sample_count=2,
            )
            for subfolder, generator_type in (("diffusion", DiffusionGenerator), ("energy", EnergyGenerator)):
                generator = generator_type(folder / subfolder / "model.pth")
                state = torch.random.get_rng_state().clone()
                first = generator.generate(seed=123)
                self.assertEqual(first.tobytes(), generator.generate(seed=123).tobytes())
                torch.testing.assert_close(state, torch.random.get_rng_state())
                self.assertEqual(first.mode, "RGB")
                self.assertEqual(first.size, (32, 32))
                self.assertTrue((folder / f"{subfolder}_samples" / "epoch_001.png").exists())
                self.assertTrue(all(p.grad is None for p in generator.model.parameters()))


class APITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Embeddings are unrelated to these routes; avoid loading the large NLP model.
        with patch("spacy.load"):
            import main
        from fastapi.testclient import TestClient
        cls.main = main
        cls.client = TestClient(main.app)

    def test_missing_weights_and_validation(self):
        for route, attribute, constructor in (
            ("/generate-diffusion", "diffusion_generator", "DiffusionGenerator"),
            ("/generate-energy", "energy_generator", "EnergyGenerator"),
        ):
            with patch.object(self.main, attribute, None), patch.object(
                self.main, constructor, side_effect=FileNotFoundError
            ):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 503)
                self.assertIn("Train", response.json()["detail"])
                self.assertEqual(self.client.get(route, params={"seed": -1}).status_code, 422)
                self.assertEqual(self.client.get(route, params={"seed": 2**32}).status_code, 422)
        for steps in (0, 1001):
            self.assertEqual(self.client.get("/generate-energy", params={"steps": steps}).status_code, 422)

    def test_png_response_and_lazy_loading(self):
        image = Image.new("RGB", (32, 32), "blue")
        for route, attribute, constructor in (
            ("/generate-diffusion", "diffusion_generator", "DiffusionGenerator"),
            ("/generate-energy", "energy_generator", "EnergyGenerator"),
        ):
            with patch.object(self.main, attribute, None), patch.object(self.main, constructor) as build:
                build.return_value.generate.return_value = image
                for _ in range(2):
                    response = self.client.get(route, params={"seed": 42})
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.headers["content-type"], "image/png")
                    self.assertEqual(Image.open(io.BytesIO(response.content)).size, (32, 32))
                self.assertEqual(build.call_count, 1)
                if route == "/generate-energy":
                    self.client.get(route, params={"seed": 42, "steps": 3})
                    build.return_value.generate.assert_called_with(42, 3)
                else:
                    build.return_value.generate.assert_called_with(42)
        self.assertEqual(self.client.get("/").json(), {"Hello": "World"})


if __name__ == "__main__":
    unittest.main()
