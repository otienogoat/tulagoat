"""
train.py
--------

Train a ResNet model.
"""

from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

from config import Config
from data_loader import DataModule
from model import ResNet50


class EarlyStopping:
    """
    Stops training if validation loss does not improve.
    """

    def __init__(self, patience=5, min_delta=0.0):

        self.patience = patience
        self.min_delta = min_delta

        self.best_loss = float("inf")
        self.counter = 0

    def __call__(self, val_loss):

        if val_loss < self.best_loss - self.min_delta:

            self.best_loss = val_loss
            self.counter = 0

            return False

        self.counter += 1

        if self.counter >= self.patience:
            return True

        return False


class Trainer:

    def __init__(self):

        self.config = Config()

        # ---------------------------------------------------
        # Device
        # ---------------------------------------------------

        self.device = torch.device(

            "cuda"

            if torch.cuda.is_available()

            else "cpu"

        )

        print(f"Using device: {self.device}")

        # ---------------------------------------------------
        # Model
        # ---------------------------------------------------

        self.model = ResNet50().to(self.device)

        # ---------------------------------------------------
        # Data
        # ---------------------------------------------------

        data = DataModule()

        (
            self.train_loader,
            self.val_loader,
            self.test_loader
        ) = data.get_dataloaders()

        # ---------------------------------------------------
        # Training Config
        # ---------------------------------------------------

        train_cfg = self.config.train["training"]

        self.epochs = train_cfg["epochs"]

        self.learning_rate = train_cfg["learning_rate"]

        self.weight_decay = train_cfg["weight_decay"]

        # ---------------------------------------------------
        # Loss
        # ---------------------------------------------------

        self.criterion = nn.CrossEntropyLoss()

        # ---------------------------------------------------
        # Optimizer
        # ---------------------------------------------------

        self.optimizer = optim.Adam(

            self.model.parameters(),

            lr=self.learning_rate,

            weight_decay=self.weight_decay

        )

        # ---------------------------------------------------
        # Scheduler
        # ---------------------------------------------------

        self.scheduler = optim.lr_scheduler.StepLR(

            self.optimizer,

            step_size=10,

            gamma=0.1

        )

        # ---------------------------------------------------
        # Early Stopping
        # ---------------------------------------------------

        self.early_stopping = EarlyStopping(

            patience=train_cfg["early_stopping_patience"]

        )

        # ---------------------------------------------------
        # Checkpoints
        # ---------------------------------------------------

        self.checkpoint_dir = Path("models/checkpoints")

        self.checkpoint_dir.mkdir(

            parents=True,

            exist_ok=True

        )

    # =====================================================

    def train_one_epoch(self):

        self.model.train()

        running_loss = 0.0

        correct = 0

        total = 0

        progress = tqdm(

            self.train_loader,

            desc="Training",

            leave=False

        )

        for images, labels in progress:

            images = images.to(self.device)

            labels = labels.to(self.device)

            self.optimizer.zero_grad()

            outputs = self.model(images)

            loss = self.criterion(outputs, labels)

            loss.backward()

            self.optimizer.step()

            running_loss += loss.item()

            _, predicted = outputs.max(1)

            total += labels.size(0)

            correct += predicted.eq(labels).sum().item()

            progress.set_postfix(

                loss=f"{loss.item():.4f}",

                acc=f"{100*correct/total:.2f}%"

            )

        epoch_loss = running_loss / len(self.train_loader)

        epoch_acc = 100 * correct / total

        return epoch_loss, epoch_acc

    # =====================================================

    @torch.no_grad()
    def validate(self):

        self.model.eval()

        running_loss = 0.0

        correct = 0

        total = 0

        for images, labels in self.val_loader:

            images = images.to(self.device)

            labels = labels.to(self.device)

            outputs = self.model(images)

            loss = self.criterion(outputs, labels)

            running_loss += loss.item()

            _, predicted = outputs.max(1)

            total += labels.size(0)

            correct += predicted.eq(labels).sum().item()

        loss = running_loss / len(self.val_loader)

        accuracy = 100 * correct / total

        return loss, accuracy

    # =====================================================

    def save_checkpoint(self, epoch):

        torch.save(

            self.model.state_dict(),

            self.checkpoint_dir / f"epoch_{epoch}.pth"

        )

    # =====================================================

    def train(self):

        print("\nTraining Started\n")

        start = time.time()

        best_loss = float("inf")

        for epoch in range(self.epochs):

            print(f"\nEpoch {epoch+1}/{self.epochs}")

            train_loss, train_acc = self.train_one_epoch()

            val_loss, val_acc = self.validate()

            self.scheduler.step()

            print(

                f"Train Loss : {train_loss:.4f}"

                f" | Train Acc : {train_acc:.2f}%"

            )

            print(

                f"Val Loss   : {val_loss:.4f}"

                f" | Val Acc : {val_acc:.2f}%"

            )

            if val_loss < best_loss:

                best_loss = val_loss

                torch.save(

                    self.model.state_dict(),

                    "models/saved_models/best_model.pth"

                )

                print("Best model saved.")

            self.save_checkpoint(epoch + 1)

            if self.early_stopping(val_loss):

                print("\nEarly stopping triggered.")

                break

        end = time.time()

        print(f"\nTraining completed in {(end-start)/60:.2f} minutes.")


# =========================================================

if __name__ == "__main__":

    trainer = Trainer()

    trainer.train()