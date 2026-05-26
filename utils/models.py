import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18 as _tv_resnet18

try:
    from torchvision.models import ResNet18_Weights
    _DEFAULT_WEIGHTS = ResNet18_Weights.IMAGENET1K_V1
except ImportError:
    ResNet18_Weights = None
    _DEFAULT_WEIGHTS = None


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(
            planes, self.expansion * planes, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm2d(self.expansion * planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


def ResNet18():
    return ResNet(BasicBlock, [2, 2, 2, 2])


def ResNet34():
    return ResNet(BasicBlock, [3, 4, 6, 3])


def ResNet50():
    return ResNet(Bottleneck, [3, 4, 6, 3])


def ResNet101():
    return ResNet(Bottleneck, [3, 4, 23, 3])


def ResNet152():
    return ResNet(Bottleneck, [3, 8, 36, 3])


class MNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(1600, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


class FashionMNISTCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1)
        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)
        self.fc1 = nn.Linear(1600, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return F.log_softmax(x, dim=1)


class TestNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class MVTecADResNet(nn.Module):
    """ResNet18 for MVTec AD image-level anomaly detection.

    Builds on torchvision ResNet18 with optional ImageNet pretrained weights.
    Replaces the final fc layer with a single logit for BCEWithLogitsLoss
    (0=normal, 1=anomaly).

    When pretrained=True (default), the backbone (conv1..layer4) is frozen
    and only the final fc layer is trainable. This preserves ImageNet features
    and prevents overfitting on small per-client normal-only datasets.
    """
    def __init__(self, in_channels=3, num_classes=1, pretrained=True,
                 freeze_backbone=True):
        super().__init__()
        if pretrained and _DEFAULT_WEIGHTS is not None:
            self.encoder = _tv_resnet18(weights=_DEFAULT_WEIGHTS)
        else:
            self.encoder = _tv_resnet18(weights=None)
            if pretrained:
                warnings.warn(
                    "Pretrained weights requested but torchvision>=0.13 required. "
                    "Falling back to random initialization."
                )

        # Adjust first conv if input channels differ from 3
        if in_channels != 3:
            self.encoder.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )

        # Replace the final fc layer for binary anomaly detection
        in_features = self.encoder.fc.in_features
        self.encoder.fc = nn.Linear(in_features, num_classes)

        if freeze_backbone and pretrained:
            self._freeze_backbone()

    def _freeze_backbone(self):
        """Freeze all layers except the final fc head."""
        for name, param in self.encoder.named_parameters():
            if "fc" not in name:
                param.requires_grad = False

    def forward(self, x):
        return self.encoder(x)


class MVTecADFeatureExtractor(nn.Module):
    """Frozen ResNet18 feature extractor for PaDiM anomaly detection.

    Extracts outputs from layer1, layer2, layer3 by manually calling each
    backbone stage. No hooks — direct capture for reliability.
    """

    def __init__(self, backbone_name: str = "resnet18"):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights

        if backbone_name == "resnet18":
            backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
            self.layer_dims = {"layer1": 64, "layer2": 128, "layer3": 256}
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        # Extract individual stages
        self.stem = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        # Freeze all parameters
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        feats = {}
        x = self.stem(x)
        feats["layer1"] = self.layer1(x)
        feats["layer2"] = self.layer2(feats["layer1"])
        feats["layer3"] = self.layer3(feats["layer2"])
        self.features = feats  # for padim_extract_embeddings to read
        return feats


class SVDDEncoder(nn.Module):
    """Deep SVDD encoder for MVTec AD anomaly detection.

    Frozen ResNet18 backbone + trainable projection head (no bias terms).
    Maps images to an embedding space where normal samples cluster around
    a fixed center c. Uses no bias to prevent the trivial solution phi(x)=c.
    """
    def __init__(self, in_channels=3, embedding_dim=128, pretrained=True,
                 freeze_backbone=True):
        super().__init__()
        if pretrained and _DEFAULT_WEIGHTS is not None:
            self.encoder = _tv_resnet18(weights=_DEFAULT_WEIGHTS)
        else:
            self.encoder = _tv_resnet18(weights=None)

        if in_channels != 3:
            self.encoder.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )

        # Replace fc with identity — we need raw 512-d features
        self.encoder.fc = nn.Identity()

        # Bias-free projection head (SVDD constraint)
        self.projection = nn.Sequential(
            nn.Linear(512, 256, bias=False),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim, bias=False),
        )

        if freeze_backbone and pretrained:
            self._freeze_backbone()

    def _freeze_backbone(self):
        for name, param in self.encoder.named_parameters():
            param.requires_grad = False

    def forward(self, x):
        features = self.encoder(x)          # [B, 512]
        embedding = self.projection(features)  # [B, embedding_dim]
        return embedding
