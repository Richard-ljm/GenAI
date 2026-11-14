# SPS GenAI

This project contains the API from the previous modules, a CIFAR-10 CNN
classifier, an MNIST GAN, and CIFAR-10 diffusion and energy-based generators.

The CNN uses 64 x 64 RGB images, convolutional layers with 16 and 32 filters,
and a fully connected layer with 100 units followed by 10 output units.

## Train the CNN

```powershell
.\.venv\Scripts\python.exe -m app.classifier
```

This downloads CIFAR-10, trains the CNN, tests its accuracy, and saves the
trained model in the `models` folder.

## Run the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
```

Open <http://127.0.0.1:8000/docs> and use the `/classify` endpoint to upload
an image.

## MNIST GAN

`app/gan.py` contains the Generator and Discriminator from the assignment.
The Generator maps 100 noise values to 7 x 7 x 128, then uses two transposed
convolutions (128 to 64 to 1) to produce a 28 x 28 grayscale image.
The Discriminator uses two convolutions (1 to 64 to 128), then a linear
layer and Sigmoid to output a real/fake probability.

`app/gan_trainer.py` downloads MNIST, trains both models with binary cross
entropy and Adam, saves the weights, and generates sample images each epoch.
MNIST is normalized to [-1, 1] to match the Generator's Tanh output.

```powershell
.\.venv\Scripts\python.exe -u -m app.gan_trainer --epochs 20
```

Weights and loss history are saved to `models/gan/`. Sample grids are saved
to `samples/gan/epoch_01.png`, etc. Compare the grids to check whether the
generated digits improve; GAN losses are not classification accuracy.
This command starts a new training run and overwrites the previous GAN weights.

After training, restart the API and open `/generate-digit` in `/docs`.
It returns a 28 x 28 PNG image. An optional `seed` repeats the same image.
This GAN generates random digits; it does not accept a requested digit label.
Before training, the endpoint returns HTTP 503.

```powershell
curl.exe "http://127.0.0.1:8000/generate-digit?seed=42" -o digit.png
```

The code also works with a fresh environment created with `uv sync`.

## Assignment 4: CIFAR-10 generators

Both new generators use the CIFAR-10 **training split**, with native 32 x 32
RGB images normalized to [-1, 1]. They are unconditional: neither endpoint
accepts a class label. Downloaded data stays in `data/`.

The diffusion model in `app/diffusion.py` is a DDPM with 1,000 timesteps and
a linear beta schedule from 0.0001 to 0.02. Its U-Net has three downsampling
stages, skip connections, residual blocks, and sinusoidal time embeddings.
It learns to predict added Gaussian noise using mean squared error. Generation
starts from Gaussian noise and runs the complete reverse diffusion chain;
the final step adds no further noise.

The energy model in `app/energy.py` maps each image to a scalar energy. Training
lowers real-image energies and raises sampled-image energies, with a squared
energy penalty. A replay buffer retains negative samples and restarts 5% of
chains from uniform noise. Langevin sampling differentiates energy with respect
to the **input image** using `torch.autograd.grad`, then updates and detaches
that image without accumulating model weight gradients. A separate backward
pass updates model parameters using detached negative samples. API inference
freezes network weights while preserving input gradients.

The Langevin update is `x = x - step_size * grad(E) + noise_std * noise`,
clamped to [-1, 1]. Defaults are 60 steps, step size 10, and noise standard
deviation 0.005, a practical low-temperature sampler. These short, clamped
chains approximate negative samples; they do not guarantee exact draws from
the model's equilibrium distribution.

### Train

From the project root, use the existing environment or install it with
`uv sync`. PyTorch and torchvision are already declared in `pyproject.toml`.

```powershell
.\.venv\Scripts\python.exe -u -m app.diffusion_trainer --epochs 50
.\.venv\Scripts\python.exe -u -m app.energy_trainer --epochs 30
```

The scripts select CUDA if available and otherwise use CPU. Full training,
especially diffusion training and EBM negative sampling, can take substantial
time on CPU. The epoch defaults are starting points; inspect generated images
to decide whether more training is needed. Noise MSE and EBM losses alone do
not establish image quality.

Each epoch saves `model.pth` and `history.json` under `models/diffusion/` or
`models/energy/`. Checkpoints include the architecture and sampling settings
needed by the API. Sample grids are saved every five epochs and at the final
epoch under `samples/diffusion/` or `samples/energy/`. The same seed is used
for each epoch's grid. Training starts from scratch and overwrites files in
the selected output directories; `--output-dir` and `--sample-dir` can preserve
separate runs. Generated weights, data, and sample images are ignored by Git.

For a quick pipeline check using a few **real CIFAR-10 batches**, run:

```powershell
.\.venv\Scripts\python.exe -u -m app.diffusion_trainer --epochs 1 --batch-size 4 --base-channels 8 --max-batches 2 --sample-count 0 --output-dir models/smoke/diffusion
.\.venv\Scripts\python.exe -u -m app.energy_trainer --epochs 1 --batch-size 4 --base-channels 8 --max-batches 2 --sampling-steps 2 --sample-count 0 --output-dir models/smoke/energy
```

These commands download CIFAR-10 if needed. Smoke runs verify execution;
they do **not** train useful image generators. Their checkpoints are stored
separately, so the API will continue to require the normal trained checkpoints.
Use `--help` to see the remaining training options.

### Generate images through the API

After training, start or restart the API:

```powershell
.\.venv\Scripts\python.exe -m uvicorn main:app --reload
curl.exe "http://127.0.0.1:8000/generate-diffusion?seed=42" -o diffusion.png
curl.exe "http://127.0.0.1:8000/generate-energy?seed=42&steps=60" -o energy.png
```

Both routes are also available at <http://127.0.0.1:8000/docs> and return a
32 x 32 RGB PNG. `seed` is optional and must be between 0 and 2^32 - 1.
The EBM's optional `steps` must be between 1 and 1000; omitting it uses the
checkpoint's sampling setting. More steps change the result and increase
latency. Diffusion generation always uses its checkpoint's full schedule.
The same seed, weights, and sampling settings repeat an image on the same
environment. No trained checkpoint means HTTP 503 with the training command.

### Theory answers and verification

`assignment4/answers.md` answers Questions 1-9, including the embedding
convention and calculations. Run the gradient examples with:

```powershell
.\.venv\Scripts\python.exe -m assignment4.gradient_examples
```

Run the automated checks with:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The tests use small synthetic image batches and temporary checkpoint files;
they do not download CIFAR-10 or establish trained image quality. They check
the time embedding, U-Net dimensions, forward/reverse diffusion equations,
Langevin energy reduction without weight updates, model parameter training,
replay detachment, checkpoint loading, seeded PNG generation, and API error
and validation behavior. Full CIFAR-10 training must be run separately before
the generation endpoints can serve trained images.
