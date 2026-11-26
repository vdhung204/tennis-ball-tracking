"""CNN recovered from recorded architecture and verified strict checkpoint keys."""
from pathlib import Path
import sys
import torch
from torch import nn

ROOT=Path('/content/yolo_workspace')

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

def build_model(name):
    if name=='cnn':
        model=TennisBallCNN()
        assert sum(p.numel() for p in model.parameters())==10149635
        return model
    if name=='tracknet':
        sys.path.insert(0,str(ROOT))
        from pipeline_definitions import TrackNetV2
        model=TrackNetV2()
        assert sum(p.numel() for p in model.parameters())==11334147
        return model
    raise ValueError(name)

def load_model(name,checkpoint,device='cpu'):
    saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    model=build_model(name)
    model.load_state_dict(saved['model_state_dict'],strict=True)
    return model.to(device),saved
