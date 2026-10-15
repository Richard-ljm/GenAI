import json
import os
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from app.cnn import CNN


# Image preprocessing used for both training and prediction
transform = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(
        (0.5, 0.5, 0.5),
        (0.5, 0.5, 0.5)
    )
])


def load_data():
    """Download and load the CIFAR-10 dataset."""
    train_data = datasets.CIFAR10(
        root="data",
        train=True,
        download=True,
        transform=transform
    )

    test_data = datasets.CIFAR10(
        root="data",
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_data,
        batch_size=64,
        shuffle=True
    )

    test_loader = DataLoader(
        test_data,
        batch_size=64,
        shuffle=False
    )

    return train_loader, test_loader, train_data.classes


def train_model(model, train_loader, device, epochs=10):
    """Train the CNN model."""
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=0.001)

    model.to(device)

    for epoch in range(epochs):
        model.train()
        running_loss = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            output = model(images)
            loss = criterion(output, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        average_loss = running_loss / len(train_loader)
        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Loss: {average_loss:.4f}"
        )


def test_model(model, test_loader, device):
    """Test the CNN model and return its accuracy."""
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            output = model(images)
            predicted = torch.argmax(output, dim=1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = correct / total
    print(f"Test accuracy: {accuracy:.2%}")

    return accuracy


def save_model(model, class_names):
    """Save the model weights and class names."""
    os.makedirs("models", exist_ok=True)

    torch.save(
        model.state_dict(),
        "models/classifier.pth"
    )

    with open("models/classes.json", "w") as file:
        json.dump(class_names, file)


class ImageClassifier:
    """Load the trained CNN and classify an image."""

    def __init__(self):
        with open("models/classes.json") as file:
            self.class_names = json.load(file)

        self.model = CNN()

        self.model.load_state_dict(
            torch.load(
                "models/classifier.pth",
                map_location="cpu",
                weights_only=True
            )
        )

        self.model.eval()

    def predict(self, image):
        """Return the predicted class of an image."""
        image = image.convert("RGB")
        image_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            output = self.model(image_tensor)

        predicted_index = torch.argmax(
            output,
            dim=1
        ).item()

        return self.class_names[predicted_index]


if __name__ == "__main__":
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_loader, test_loader, class_names = load_data()

    cnn = CNN()
    train_model(cnn, train_loader, device)
    test_model(cnn, test_loader, device)
    save_model(cnn, class_names)
