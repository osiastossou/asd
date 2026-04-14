"""
one_stage_head.py
-----------------
Tête de détection One-Stage style YOLO.
Rapide, utilisée sur les régions simples.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class ConvBNAct(nn.Module):
    """Bloc Conv + BN + Activation."""

    def __init__(self, in_c, out_c, k=1, s=1, p=None, act=True):
        super().__init__()
        if p is None:
            p = k // 2
        self.conv = nn.Conv2d(in_c, out_c, k, s, p, bias=False)
        self.bn = nn.BatchNorm2d(out_c)
        self.act = nn.SiLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class C2f(nn.Module):
    """
    Bloc C2f (Cross Stage Partial avec 2 convolutions).
    Inspiré de YOLOv8.
    """

    def __init__(self, in_c, out_c, n=1):
        super().__init__()
        c_ = out_c // 2
        self.cv1 = ConvBNAct(in_c, out_c, 1)
        #self.cv2 = ConvBNAct((1 + n) * c_, out_c, 1)
        # ❌ Avant
        #self.cv2 = ConvBNAct((1 + n) * c_, out_c, 1)

        # ✅ Après
        self.cv2 = ConvBNAct((2 + n) * c_, out_c, 1)

        self.bottlenecks = nn.ModuleList([
            nn.Sequential(
                ConvBNAct(c_, c_, 3),
                ConvBNAct(c_, c_, 3)
            ) for _ in range(n)
        ])

    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(b(y[-1]) for b in self.bottlenecks)
        return self.cv2(torch.cat(y, 1))


class DetectionHead(nn.Module):
    """
    Tête de détection pour un niveau de feature map.
    Produit les prédictions (x, y, w, h, conf, classes).
    """

    def __init__(self, in_channels, num_anchors, num_classes, hidden=256):
        super().__init__()
        self.num_anchors = num_anchors
        self.num_classes = num_classes
        out_dim = num_anchors * (5 + num_classes)

        self.conv = nn.Sequential(
            ConvBNAct(in_channels, hidden, 3),
            ConvBNAct(hidden, hidden, 3),
        )
        self.pred = nn.Conv2d(hidden, out_dim, 1)

        self._init_biases()

    def _init_biases(self):
        """Initialisation des biais pour stabiliser l'entraînement."""
        b = self.pred.bias.view(self.num_anchors, -1)
        b.data[:, 4] += math.log(8 / (640 / 32) ** 2)   # conf bias
        b.data[:, 5:] += math.log(0.6 / (self.num_classes - 0.99))
        self.pred.bias = nn.Parameter(b.view(-1))

    def forward(self, x):
        x = self.conv(x)
        return self.pred(x)


class PANNeck(nn.Module):
    """
    Path Aggregation Network — complète le FPN avec un chemin bottom-up.
    Améliore la précision sur les grands objets sans coût majeur.
    """

    def __init__(self, channels=256, num_levels=3):
        super().__init__()

        # Top-down (déjà fait par FPN, on reçoit les features FPN)
        # Bottom-up
        self.down_convs = nn.ModuleList([
            ConvBNAct(channels, channels, 3, s=2)
            for _ in range(num_levels - 1)
        ])

        self.c2f_blocks = nn.ModuleList([
            C2f(channels * 2, channels, n=1)
            for _ in range(num_levels - 1)
        ])

    def forward(self, fpn_features):
        """
        Args:
            fpn_features: [P3, P4, P5] du FPN (top-down déjà fait)
        Returns:
            pan_features: [N3, N4, N5] après bottom-up
        """
        # On part de P3 (le plus petit stride, plus grande résolution)
        outputs = [fpn_features[0]]

        for i in range(len(self.down_convs)):
            # Downsample le niveau précédent
            downsampled = self.down_convs[i](outputs[-1])
            # Concaténer avec le niveau FPN correspondant
            merged = torch.cat([downsampled, fpn_features[i + 1]], dim=1)
            outputs.append(self.c2f_blocks[i](merged))

        return outputs  # [N3, N4, N5]


class OneStageHead(nn.Module):
    """
    Tête de détection One-Stage complète.
    Intègre PAN + têtes de prédiction multi-échelles.
    Utilisée pour les régions simples (rapide).
    """

    def __init__(self, fpn_channels=256, num_classes=80,
                 num_anchors=3, strides=[8, 16, 32],
                 anchors=None):
        super().__init__()

        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.strides = strides

        # PAN neck
        self.pan = PANNeck(channels=fpn_channels, num_levels=3)

        # Têtes de prédiction par niveau
        self.heads = nn.ModuleList([
            DetectionHead(fpn_channels, num_anchors, num_classes)
            for _ in strides
        ])

        # Ancres par défaut (si non fournies)
        if anchors is None:
            anchors = [
                [10, 13, 16, 30, 33, 23],
                [30, 61, 62, 45, 59, 119],
                [116, 90, 156, 198, 373, 326]
            ]
        self.register_buffer(
            "anchors",
            torch.tensor(anchors, dtype=torch.float32).view(len(strides), -1, 2)
        )

    def forward(self, fpn_features):
        """
        Args:
            fpn_features: [P3, P4, P5] du FPN
        Returns:
            predictions: list de tensors raw
            decoded: list de tensors décodés (pour inférence)
        """
        # PAN
        pan_features = self.pan(fpn_features[:3])

        # Prédictions par niveau
        raw_predictions = []
        for i, (feat, head) in enumerate(zip(pan_features, self.heads)):
            raw_predictions.append(head(feat))

        # Décodage
        decoded = self._decode_predictions(raw_predictions)

        return raw_predictions, decoded

    def _decode_predictions(self, raw_predictions):
        """Décode les prédictions brutes en boîtes (x1,y1,x2,y2,conf,cls)."""
        decoded = []

        for i, (pred, stride) in enumerate(zip(raw_predictions, self.strides)):
            B, _, H, W = pred.shape
            na = self.num_anchors
            nc = self.num_classes

            # Reshape : (B, na, H, W, 5+nc)
            pred = pred.view(B, na, 5 + nc, H, W).permute(0, 1, 3, 4, 2).contiguous()

            # Grille de coordonnées
            grid_y, grid_x = torch.meshgrid(
                torch.arange(H, device=pred.device),
                torch.arange(W, device=pred.device),
                indexing='ij'
            )
            grid = torch.stack([grid_x, grid_y], dim=-1).float()  # (H, W, 2)

            # Décodage x, y
            xy = (torch.sigmoid(pred[..., :2]) * 2 - 0.5 + grid) * stride

            # Décodage w, h
            anchors = self.anchors[i].to(pred.device)  # (na, 2)
            wh = (torch.sigmoid(pred[..., 2:4]) * 2) ** 2 * anchors.view(1, na, 1, 1, 2)

            # Confidence et classes
            conf = torch.sigmoid(pred[..., 4:5])
            cls = torch.sigmoid(pred[..., 5:])

            # Format boîtes (x1, y1, x2, y2)
            x1y1 = xy - wh / 2
            x2y2 = xy + wh / 2
            boxes = torch.cat([x1y1, x2y2, conf, cls], dim=-1)

            decoded.append(boxes.view(B, -1, 5 + nc))

        return decoded


if __name__ == "__main__":
    head = OneStageHead(fpn_channels=256, num_classes=80)
    fpn_features = [
        torch.randn(2, 256, 80, 80),
        torch.randn(2, 256, 40, 40),
        torch.randn(2, 256, 20, 20),
    ]
    raw, decoded = head(fpn_features)
    print("One-Stage Head output:")
    for i, (r, d) in enumerate(zip(raw, decoded)):
        print(f"  Level {i}: raw={r.shape}, decoded={d.shape}")
