import torch
import torch.nn as nn


class Conv2DBlock(nn.Module):
    def __init__(
        self,
        in_dim,
        out_dim,
        kernel_size,
        padding="same",
        bias=True
    ):
        super().__init__()

        if padding == "same":
            padding = kernel_size // 2

        self.conv = nn.Conv2d(
            in_channels=in_dim,
            out_channels=out_dim,
            kernel_size=kernel_size,
            padding=padding,
            bias=bias
        )

        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)

        return x

class Double2DConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.conv1 = Conv2DBlock(in_dim, out_dim, kernel_size=3)
        self.conv2 = Conv2DBlock(out_dim, out_dim, kernel_size=3)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        return x

class Triple2DConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()

        self.conv1 = Conv2DBlock(in_dim, out_dim, kernel_size=3)
        self.conv2 = Conv2DBlock(out_dim, out_dim, kernel_size=3)
        self.conv3 = Conv2DBlock(out_dim, out_dim, kernel_size=3)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        return x

class TrackNetV2(nn.Module):
    def __init__(self, in_dim=9, out_dim=3):
        super().__init__()
        self.down_block1 = Double2DConv(in_dim, 64)
        self.down_block2 = Double2DConv(64, 128)
        self.down_block3 = Double2DConv(128, 256)

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        self.bottleneck = Triple2DConv(
            256,
            512
        )

        self.upsample = nn.Upsample(
            scale_factor=2
        )

        self.up_block1 = Double2DConv(
            512 + 256,
            256
        )

        self.up_block2 = Double2DConv(
            256 + 128,
            128
        )

        self.up_block3 = Double2DConv(
            128 + 64,
            64
        )

        self.output_layer = nn.Conv2d(
            in_channels=64,
            out_channels=out_dim,
            kernel_size=1
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        feature1 = self.down_block1(x)
        pooled1 = self.pool(feature1)

        feature2 = self.down_block2(pooled1)
        pooled2 = self.pool(feature2)

        feature3 = self.down_block3(pooled2)
        pooled3 = self.pool(feature3)

        bottleneck = self.bottleneck(pooled3)


        up1 = self.upsample(bottleneck)

        concat1 = torch.cat(
            [up1, feature3],
            dim=1
        )

        decoder1 = self.up_block1(concat1)

        up2 = self.upsample(decoder1)

        concat2 = torch.cat(
            [up2, feature2],
            dim=1
        )

        decoder2 = self.up_block2(concat2)

        up3 = self.upsample(decoder2)

        concat3 = torch.cat(
            [up3, feature1],
            dim=1
        )

        decoder3 = self.up_block3(concat3)

        output = self.output_layer(decoder3)
        output = self.sigmoid(output)

        return output