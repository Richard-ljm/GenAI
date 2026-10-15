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
