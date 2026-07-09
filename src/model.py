"""
model.py
--------

Builds the ResNet architecture.
"""

import torch
import torch.nn as nn

from config import Config
from residual import ResidualBlock


class ResNet(nn.Module):
    """
    Generic ResNet implementation.
    """

    def __init__(
        self,
        layer_counts,
        num_channels,
        num_classes,
        residual=True
    ):
        super().__init__()

        self.config = Config()

        self.residual = residual

        self.in_planes = 64

        self.num_channels = num_channels

        self.num_classes = num_classes

        # ---------------------------------------------------
        # Stem
        # ---------------------------------------------------

        self.conv1 = nn.Conv2d(
            in_channels=self.num_channels,
            out_channels=self.in_planes,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(self.in_planes)

        self.relu = nn.ReLU(inplace=True)

        self.max_pool = nn.MaxPool2d(
            kernel_size=3,
            stride=2,
            padding=1
        )

        # ---------------------------------------------------
        # Residual Layers
        # ---------------------------------------------------

        self.layer1 = self._make_layer(
            planes=64,
            blocks=layer_counts[0],
            stride=1
        )

        self.layer2 = self._make_layer(
            planes=128,
            blocks=layer_counts[1],
            stride=2
        )

        self.layer3 = self._make_layer(
            planes=256,
            blocks=layer_counts[2],
            stride=2
        )

        self.layer4 = self._make_layer(
            planes=512,
            blocks=layer_counts[3],
            stride=2
        )

        # ---------------------------------------------------
        # Classification Head
        # ---------------------------------------------------

        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(
            512 * ResidualBlock.expansion,
            self.num_classes
        )

    # =======================================================

    def _make_layer(
        self,
        planes,
        blocks,
        stride
    ):

        downsample = None

        if (
            stride != 1
            or self.in_planes != planes * ResidualBlock.expansion
        ):

            downsample = nn.Sequential(

                nn.Conv2d(
                    self.in_planes,
                    planes * ResidualBlock.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),

                nn.BatchNorm2d(
                    planes * ResidualBlock.expansion
                )

            )

        layers = []

        layers.append(
            ResidualBlock(
                in_planes=self.in_planes,
                planes=planes,
                middle_conv_stride=stride,
                downsample=downsample,
                residual=self.residual
            )
        )

        self.in_planes = planes * ResidualBlock.expansion

        for _ in range(blocks - 1):

            layers.append(
                ResidualBlock(
                    in_planes=self.in_planes,
                    planes=planes,
                    residual=self.residual

                )

            )

        return nn.Sequential(*layers)

    # =======================================================

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.max_pool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avg_pool(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x


# ==========================================================
# Factory Functions
# ==========================================================

def ResNet50():

    config = Config()

    return ResNet(
        layer_counts=[3, 4, 6, 3],
        num_channels=config.model["model"]["input_channels"],
        num_classes=config.model["model"]["num_classes"]
    )


def ResNet101():

    config = Config()

    return ResNet(
        layer_counts=[3, 4, 23, 3],
        num_channels=config.model["model"]["input_channels"],
        num_classes=config.model["model"]["num_classes"]
    )


def ResNet152():

    config = Config()

    return ResNet(
        layer_counts=[3, 8, 36, 3],
        num_channels=config.model["model"]["input_channels"],
        num_classes=config.model["model"]["num_classes"]
    )


# ==========================================================
# Test
# ==========================================================

if __name__ == "__main__":

    model = ResNet50()

    x = torch.randn(2, 3, 224, 224)

    y = model(x)

    print(model)

    print("\nOutput shape:", y.shape)

