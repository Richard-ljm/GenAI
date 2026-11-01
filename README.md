# SPS GenAI

This project contains the API from the previous modules and a CNN image
classifier trained with the CIFAR-10 dataset.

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
