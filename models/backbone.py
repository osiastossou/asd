"""
backbone.py
-----------
ResNet-50 + Feature Pyramid Network (FPN)
Extrait des features multi-échelles pour le router et les deux têtes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.ops import FeaturePyramidNetwork


class ResNet50Backbone(nn.Module):
    """
    ResNet-50 tronqué pour extraire les features intermédiaires.
    Retourne les features des stages C2, C3, C4, C5.
    """

    def __init__(self, pretrained=True, freeze_bn=False):
        super().__init__()

        resnet = models.resnet50(pretrained=pretrained)

        # Décomposition en stages
        self.layer0 = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool
        )
        self.layer1 = resnet.layer1   # C2 : stride 4,  channels 256
        self.layer2 = resnet.layer2   # C3 : stride 8,  channels 512
        self.layer3 = resnet.layer3   # C4 : stride 16, channels 1024
        self.layer4 = resnet.layer4   # C5 : stride 32, channels 2048

        self.out_channels = [256, 512, 1024, 2048]

        if freeze_bn:
            self._freeze_bn()

    def _freeze_bn(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
                for param in m.parameters():
                    param.requires_grad = False

    def forward(self, x):
        x = self.layer0(x)
        c2 = self.layer1(x)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)
        return {"c2": c2, "c3": c3, "c4": c4, "c5": c5}


class FPNNeck(nn.Module):
    """
    Feature Pyramid Network.
    Fusionne les features multi-échelles de ResNet50.
    Produit P3, P4, P5 (et optionnellement P6, P7).
    """

    def __init__(self, in_channels, out_channels=256, num_levels=5):
        super().__init__()

        self.out_channels = out_channels
        self.num_levels = num_levels

        # Projections latérales (réduction de dimension)
        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(c, out_channels, kernel_size=1)
            for c in in_channels
        ])

        # Convolutions de sortie (lissage)
        self.output_convs = nn.ModuleList([
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
            for _ in in_channels
        ])

        # Niveaux supplémentaires P6, P7
        if num_levels > len(in_channels):
            self.extra_convs = nn.ModuleList([
                nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
                for _ in range(num_levels - len(in_channels))
            ])
        else:
            self.extra_convs = None

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, features):
        """
        Args:
            features: dict {"c2", "c3", "c4", "c5"} de ResNet50Backbone
        Returns:
            list de tensors [P3, P4, P5, (P6, P7)]
        """
        inputs = [features["c2"], features["c3"], features["c4"], features["c5"]]

        # Projections latérales
        laterals = [conv(x) for conv, x in zip(self.lateral_convs, inputs)]

        # Top-down pathway (fusion)
        for i in range(len(laterals) - 1, 0, -1):
            laterals[i - 1] = laterals[i - 1] + F.interpolate(
                laterals[i],
                size=laterals[i - 1].shape[-2:],
                mode="nearest"
            )

        # Convolutions de sortie
        outputs = [conv(x) for conv, x in zip(self.output_convs, laterals)]

        # Niveaux supplémentaires
        if self.extra_convs is not None:
            extra = outputs[-1]
            for conv in self.extra_convs:
                extra = conv(F.relu(extra))
                outputs.append(extra)

        return outputs  # [P3, P4, P5, P6, P7]


class BackboneWithFPN(nn.Module):
    """
    Combinaison ResNet50 + FPN.
    Point d'entrée principal pour le backbone complet.
    """

    def __init__(self, pretrained=True, freeze_bn=False,
                 fpn_out_channels=256, num_levels=5):
        super().__init__()

        self.backbone = ResNet50Backbone(pretrained=pretrained, freeze_bn=freeze_bn)
        self.fpn = FPNNeck(
            in_channels=self.backbone.out_channels,
            out_channels=fpn_out_channels,
            num_levels=num_levels
        )
        self.out_channels = fpn_out_channels
        self.num_levels = num_levels

    def forward(self, x):
        """
        Args:
            x: tensor (B, 3, H, W)
        Returns:
            features_raw: dict des features ResNet brutes (pour le router)
            fpn_features: list de tensors FPN [P3, P4, P5, ...]
        """
        features_raw = self.backbone(x)
        fpn_features = self.fpn(features_raw)
        return features_raw, fpn_features


if __name__ == "__main__":
    model = BackboneWithFPN(pretrained=False)
    x = torch.randn(2, 3, 640, 640)
    raw, fpn = model(x)
    print("Raw features:")
    for k, v in raw.items():
        print(f"  {k}: {v.shape}")
    print("FPN features:")
    for i, f in enumerate(fpn):
        print(f"  P{i+3}: {f.shape}")
