import torch
import torch.nn as nn
from torchvision import models


class CustomResNet18(nn.Module):
    def __init__(self, num_classes=7, pretrained=True):
        super(CustomResNet18, self).__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.model = models.resnet18(weights=weights)

        # 48x48 흑백(1채널) 입력에 맞게 첫 번째 합성곱 층 개조
        old_conv = self.model.conv1
        self.model.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)
        if pretrained:
            with torch.no_grad():
                # 3채널 가중치 평균을 중앙 3x3 영역으로 이식
                avg_w = old_conv.weight.data.mean(dim=1, keepdim=True)
                self.model.conv1.weight.data.copy_(avg_w[:, :, 2:5, 2:5])

        # CPU 학습 속도를 위해 기본 MaxPool 유지
        # self.model.maxpool = nn.Identity()

        # 드롭아웃과 7개 감정 분류기 연결
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)


def build_model(model_name="ResNet18", pretrained=True):
    name = model_name.upper()
    if name == "RESNET18":
        return CustomResNet18(num_classes=7, pretrained=pretrained)
    else:
        from vgg import VGG
        return VGG(model_name)