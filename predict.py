import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import sys

# CNN Model
class CNNModel(nn.Module):

    def __init__(self):
        super(CNNModel, self).__init__()

        self.conv_layers = nn.Sequential(

            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.fc_layers = nn.Sequential(

            nn.Flatten(),

            nn.Linear(32 * 32 * 32, 128),

            nn.ReLU(),

            nn.Linear(128, 2)
        )

    def forward(self, x):

        x = self.conv_layers(x)

        x = self.fc_layers(x)

        return x

# Load model
model = CNNModel()

model.load_state_dict(torch.load("potato_model.pth"))

model.eval()

# Image transform
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

# Get image path from command line
image_path = sys.argv[1]

# Open image
image = Image.open(image_path).convert("RGB")

# Transform image
image = transform(image)

# Add batch dimension
image = image.unsqueeze(0)

# Predict
with torch.no_grad():

    outputs = model(image)

    probabilities = torch.softmax(outputs, dim=1)

    confidence, predicted = torch.max(probabilities, 1)

# Class names
classes = ['diseased', 'healthy']

print(f"Predicted Class: {classes[predicted.item()]}")
print(f"Confidence: {confidence.item() * 100:.2f}%")