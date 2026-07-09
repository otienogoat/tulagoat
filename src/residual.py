import torch
import torch.nn as nn
###########
"""
residual.py
-------------------------------------------------------------
Responsibility:
To create /initialize a residual class that will be used by model.py

"""
class ResidualBlock(nn.Module):
    expansion = 4
    def __init__(self, in_planes, planes, downsample=None,middle_conv_stride=1,residual=True):
        """
        consists of 3 convolutional layers along wth BatchNorm and RelU .If downsampling is Needed
        it will accept a downsampling convolution that will ensure Identity is equal output before returning
        ________________________
        :param in_planes:Expected number of input channels
        :param planes: Number of output channels
        :param downsample: Pass in a downsampling function to ensure identity shape matches X
        :param middle_conv_stride:The stride of the middle conv layer

        """
        super(ResidualBlock, self).__init__()
        ##set up convolutions layers###
        self.conv1=nn.Conv2d(in_planes,
                             planes,
                             kernel_size=1,
                             stride=1,
                             bias=False)
        self.bn1=nn.BatchNorm2d(planes)
        ####
        self.conv2=nn.Conv2d(planes,
                             planes,
                             kernel_size=3,
                             stride=middle_conv_stride,
                             padding=1,
                             bias=False)
        self.bn2=nn.BatchNorm2d(planes)
        ###output##
        self.conv3=nn.Conv2d(planes,
                             planes*self.expansion,
                             kernel_size=1,
                             stride=1,
                             bias=False)
        self.bn3=nn.BatchNorm2d(planes*self.expansion)
        self.relu = nn.ReLU(inplace=True)
        ### This Will Exist if a Downsample Is Needed ###
        self.downsample = downsample
        self.residual = residual

    ####################
    def forward(self, x):
        identity = x

        # -----------------------------
        # 1×1
        # -----------------------------

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        # -----------------------------
        # 3×3
        # -----------------------------

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        # -----------------------------
        # 1×1
        # -----------------------------

        out = self.conv3(out)
        out = self.bn3(out)

        # -----------------------------
        if self.residual:

            if self.downsample is not None:
                identity = self.downsample(identity)

            out += identity

            # Final activation
        out = self.relu(out)

        return out