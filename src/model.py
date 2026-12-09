import torch.nn as nn
import torchvision

from config import N_KEYPOINTS


class PoseNet(nn.Module):
    def __init__(self, n_joints=N_KEYPOINTS, pretrained=True):
        super().__init__()
        weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        resnet = torchvision.models.resnet50(weights=weights)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])

        layers, in_ch = [], 2048
        for _ in range(3):
            layers += [nn.ConvTranspose2d(in_ch, 256, kernel_size=4, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(256),
                       nn.ReLU(inplace=True)]
            in_ch = 256
        self.deconv = nn.Sequential(*layers)
        self.head = nn.Conv2d(256, n_joints, kernel_size=1)

        for m in list(self.deconv.modules()) + [self.head]:
            if isinstance(m, (nn.ConvTranspose2d, nn.Conv2d)):
                nn.init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.deconv(self.backbone(x)))


def masked_mse(pred, target, weight):
    err = ((pred - target) ** 2).mean(dim=(2, 3))
    return (err * weight).sum() / weight.sum().clamp(min=1)
