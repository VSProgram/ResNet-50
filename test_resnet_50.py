import torch.nn as nn
import torch

class BottleneckBlock(nn.Module):
  def __init__(self,in_channel,out_channel,stride = 1,expansion=4):
    super(BottleneckBlock,self).__init__()
    self.in_channel = in_channel
    self.out_channel = out_channel
    self.stride = stride
    self.expansion = expansion


    mid_channel = out_channel // 4
    self.conv1 = nn.Conv2d(in_channel,mid_channel,1)
    self.bn1 = nn.BatchNorm2d(mid_channel)

    self.conv2 = nn.Conv2d(mid_channel,mid_channel,3,padding=1,stride = stride)
    self.bn2 = nn.BatchNorm2d(mid_channel)

    self.conv3 = nn.Conv2d(mid_channel,out_channel,1)
    self.bn3 = nn.BatchNorm2d(out_channel)

    self.relu = nn.ReLU(inplace=True)
    self.downsample = None
    if in_channel != out_channel or stride != 1:
        self.downsample = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=stride),
            nn.BatchNorm2d(out_channel)
        )

  def forward(self,x):
    identity = x
    x = self.conv1(x)
    x = self.bn1(x)
    x = self.relu(x)

    x = self.conv2(x)
    x = self.bn2(x)
    x = self.relu(x)

    x = self.conv3(x)
    x = self.bn3(x)
    if self.downsample is not None:
        identity = self.downsample(identity)
    x = x + identity

    x = self.relu(x)
    return x

class NewResNet50(nn.Module):
  def __init__(self,n_classes):
    super().__init__()
    self.conv1_x = nn.Sequential(
        nn.Conv2d(3,64,7,2),
        nn.BatchNorm2d(64),
        nn.ReLU()
    )
    self.maxpool = nn.MaxPool2d(kernel_size=3,stride=2)

    self.conv2_x = nn.Sequential(
       BottleneckBlock(64,256,stride=1),
       BottleneckBlock(256,256,1),
       BottleneckBlock(256,256,1),

    )
    self.conv3_x = nn.Sequential(
       BottleneckBlock(256,512,stride=2),
       BottleneckBlock(512,512,stride=1),
       BottleneckBlock(512,512,stride=1),
       BottleneckBlock(512,512,stride=1),
    )
    self.conv4_x = nn.Sequential(
       BottleneckBlock(512,1024,stride=2),
       BottleneckBlock(1024,1024,stride=1),
       BottleneckBlock(1024,1024,stride=1),
       BottleneckBlock(1024,1024,stride=1),
       BottleneckBlock(1024,1024,stride=1),
       BottleneckBlock(1024,1024,stride=1),
    )

    self.conv5_x = nn.Sequential(
       
       BottleneckBlock(1024,2048,stride=2),
       BottleneckBlock(2048,2048,stride=1),
       BottleneckBlock(2048,2048,stride=1),
    )

    self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  
    self.fc = nn.Linear(2048, n_classes)

  def forward(self,x):
     x = self.conv1_x(x)
     x = self.maxpool(x)
     x = self.conv2_x(x)
     x = self.conv3_x(x)
     x = self.conv4_x(x)
     x = self.conv5_x(x)

     x = self.avgpool(x)     
     x = torch.flatten(x, 1)  
     x = self.fc(x)           
     return x
  

model = NewResNet50(n_classes=1000)
x = torch.randn(2, 3, 224, 224)
with torch.no_grad():
    out = model(x)
print(out.shape)
