"""
predict.py
----------

Predicts the class of a single image.
"""

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from config import Config
from model import ResNet50


class Predictor:

    def __init__(self):

        self.config = Config()

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = ResNet50().to(self.device)

        checkpoint = "models/saved_models/best_model.pth"

        self.model.load_state_dict(
            torch.load(
                checkpoint,
                map_location=self.device
            )
        )

        self.model.eval()

        self.classes = self.config.data["dataset"]["classes"]

        image_size = self.config.data["dataset"]["image_size"]

        self.transform = transforms.Compose([

            transforms.Resize((image_size, image_size)),

            transforms.ToTensor()

        ])

    # ---------------------------------------------------

    @torch.no_grad()
    def predict(self, image_path):

        image = Image.open(image_path).convert("RGB")

        image = self.transform(image)

        image = image.unsqueeze(0)

        image = image.to(self.device)

        output = self.model(image)

        probability = torch.softmax(output, dim=1)

        confidence, prediction = torch.max(probability, dim=1)

        predicted_class = self.classes[prediction.item()]

        print(f"\nPrediction : {predicted_class}")
        print(f"Confidence : {confidence.item()*100:.2f}%")

        return predicted_class


# -------------------------------------------------------

if __name__ == "__main__":

    predictor = Predictor()

    predictor.predict(
        "sample_images/cat.jpg"
    )