"""
preprocess.py
-------------

Dataset preprocessing pipeline.

Responsibilities
----------------
1. Read dataset paths from config.py
2. Verify dataset structure
3. Remove corrupted images
4. Create processed/train, validation and test folders
5. Split dataset
6. Copy images into processed folders
"""

from pathlib import Path
import shutil
import random
from PIL import Image
from tqdm import tqdm

from config import Config


class DatasetPreprocessor:
    """
    Dataset preprocessing pipeline.
    """

    def __init__(self):

        self.config = Config()

        # -----------------------------
        # Dataset paths
        # -----------------------------
        self.raw_root = Path(self.config.data["dataset"]["root"])

        self.processed_root = Path(
            self.config.data["dataset"]["processed_path"]
        )

        # -----------------------------
        # Classes
        # -----------------------------
        self.classes = self.config.data["dataset"]["classes"]

        # -----------------------------
        # Split ratios
        # -----------------------------
        self.train_ratio = self.config.data["dataset"]["train_ratio"]
        self.val_ratio = self.config.data["dataset"]["val_ratio"]
        self.test_ratio = self.config.data["dataset"]["test_ratio"]

    # --------------------------------------------------

    def verify_dataset(self):
        """
        Verify that the dataset exists.
        """

        if not self.raw_root.exists():
            raise FileNotFoundError(
                f"Dataset not found:\n{self.raw_root}"
            )

        print("✓ Dataset found.")

    # --------------------------------------------------

    def remove_corrupted_images(self):
        """
        Remove corrupted images.
        """

        print("\nChecking for corrupted images...")

        removed = 0

        for class_name in self.classes:

            class_folder = self.raw_root / class_name

            for image_path in tqdm(list(class_folder.iterdir())):

                try:
                    img = Image.open(image_path)
                    img.verify()

                except Exception:

                    image_path.unlink()
                    removed += 1

        print(f"Removed {removed} corrupted images.")

    # --------------------------------------------------

    def create_directories(self):
        """
        Create processed dataset folders.
        """

        splits = ["train", "validation", "test"]

        for split in splits:

            for class_name in self.classes:

                folder = self.processed_root / split / class_name

                folder.mkdir(parents=True, exist_ok=True)

        print("✓ Processed directories created.")

    # --------------------------------------------------

    def split_dataset(self):
        """
        Split dataset into train/validation/test.
        """

        print("\nSplitting dataset...")

        random.seed(42)

        for class_name in self.classes:

            source = self.raw_root / class_name

            images = list(source.iterdir())

            random.shuffle(images)

            total = len(images)

            train_end = int(total * self.train_ratio)

            val_end = train_end + int(total * self.val_ratio)

            train_images = images[:train_end]
            val_images = images[train_end:val_end]
            test_images = images[val_end:]

            self.copy_images(train_images,
                             self.processed_root / "train" / class_name)

            self.copy_images(val_images,
                             self.processed_root / "validation" / class_name)

            self.copy_images(test_images,
                             self.processed_root / "test" / class_name)

        print("✓ Dataset split complete.")

    # --------------------------------------------------

    @staticmethod
    def copy_images(images, destination):
        """
        Copy images into destination folder.
        """

        for image in images:

            shutil.copy2(image, destination / image.name)

    # --------------------------------------------------

    def run(self):
        """
        Execute preprocessing pipeline.
        """

        self.verify_dataset()

        self.remove_corrupted_images()

        self.create_directories()

        self.split_dataset()

        print("\nPreprocessing completed successfully.")


# ------------------------------------------------------
# Run preprocessing
# ------------------------------------------------------

if __name__ == "__main__":

    preprocessor = DatasetPreprocessor()

    preprocessor.run()


