"""Exact architectures recovered and strict-loaded against the trained checkpoints.

The older model/tracknetv2.py is a separate implementation, with different keys.
Both models here output logits for 3 heatmaps from 3 RGB frames (9 channels).
"""

import torch
from torch import nn

class CNNConv(nn.Module):
    def __init__(self,inputs,outputs):
        super().__init__()
        self.layers=nn.Sequential(nn.Conv2d(inputs,outputs,3,padding=1,bias=False),
                                  nn.BatchNorm2d(outputs),nn.ReLU(inplace=True))
    def forward(self,x):return self.layers(x)

class CNNStage(nn.Module):
    def __init__(self,inputs,outputs,depth=2):
        super().__init__()
        self.layers=nn.Sequential(*[CNNConv(inputs if i==0 else outputs,outputs) for i in range(depth)])
    def forward(self,x):return self.layers(x)

class TennisBallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder1=CNNStage(9,64)
        self.encoder2=CNNStage(64,128)
        self.encoder3=CNNStage(128,256)
        self.bottleneck=CNNStage(256,512,3)
        self.decoder1=CNNStage(768,256)
        self.decoder2=CNNStage(384,128)
        self.decoder3=CNNStage(192,64)
        self.pool=nn.MaxPool2d(2)
        self.upsample=nn.Upsample(scale_factor=2,mode='nearest')
        self.output_layer=nn.Conv2d(64,3,1)
    def forward(self,x):
        a=self.encoder1(x);b=self.encoder2(self.pool(a));c=self.encoder3(self.pool(b))
        x=self.bottleneck(self.pool(c))
        x=self.decoder1(torch.cat([self.upsample(x),c],dim=1))
        x=self.decoder2(torch.cat([self.upsample(x),b],dim=1))
        x=self.decoder3(torch.cat([self.upsample(x),a],dim=1))
        return self.output_layer(x)

class TrackNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels, depth):
        super().__init__()

        layers = []
        for i in range(depth):
            layers.extend([
                nn.Conv2d(
                    in_channels if i == 0 else out_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    bias=True,
                ),
                nn.ReLU(inplace=True),
                nn.BatchNorm2d(out_channels),
            ])

        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)

class TrackNetV2(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder1 = TrackNetBlock(9, 64, depth=2)
        self.encoder2 = TrackNetBlock(64, 128, depth=2)
        self.encoder3 = TrackNetBlock(128, 256, depth=3)

        self.pool = nn.MaxPool2d(2)
        self.bottleneck = TrackNetBlock(256, 512, depth=3)

        self.upsample = nn.Upsample(scale_factor=2, mode="nearest")

        self.decoder1 = TrackNetBlock(512 + 256, 256, depth=3)
        self.decoder2 = TrackNetBlock(256 + 128, 128, depth=2)
        self.decoder3 = TrackNetBlock(128 + 64, 64, depth=2)

        self.head = nn.Conv2d(64, 3, kernel_size=1)

    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))

        x = self.bottleneck(self.pool(e3))

        x = self.decoder1(
            torch.cat([self.upsample(x), e3], dim=1)
        )
        x = self.decoder2(
            torch.cat([self.upsample(x), e2], dim=1)
        )
        x = self.decoder3(
            torch.cat([self.upsample(x), e1], dim=1)
        )

        return self.head(x)

def load_heatmap_model(name, checkpoint, device="cpu"):
    """Load a trusted native project checkpoint with exact state-dict matching."""
    constructors = {"cnn": TennisBallCNN, "tracknet": TrackNetV2}
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = constructors[name]()
    model.load_state_dict(saved["model_state_dict"], strict=True)
    return model.to(device).eval(), saved

