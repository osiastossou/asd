"""
two_stage_head.py
-----------------
Tête de détection Two-Stage (RPN + RoI Pooling + Classifier).
Précise, utilisée sur les régions complexes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align, nms


class RPNHead(nn.Module):
    """
    Region Proposal Network.
    Génère des régions candidates (propositions) à partir des features FPN.
    """

    def __init__(self, in_channels=256, num_anchors=9):
        super().__init__()

        self.conv = nn.Conv2d(in_channels, in_channels, 3, padding=1)
        self.cls_logits = nn.Conv2d(in_channels, num_anchors, 1)
        self.bbox_pred = nn.Conv2d(in_channels, num_anchors * 4, 1)

        self._init_weights()

    def _init_weights(self):
        for layer in [self.conv, self.cls_logits, self.bbox_pred]:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, features):
        """
        Args:
            features: list de feature maps FPN [P3, P4, P5]
        Returns:
            objectness: list de scores d'objectness par niveau
            bbox_deltas: list de corrections de boîtes par niveau
        """
        objectness = []
        bbox_deltas = []

        for feat in features:
            t = F.relu(self.conv(feat))
            objectness.append(self.cls_logits(t))
            bbox_deltas.append(self.bbox_pred(t))

        return objectness, bbox_deltas


class AnchorGenerator(nn.Module):
    """
    Génère les ancres pour chaque niveau FPN.
    """

    def __init__(self, sizes=(32, 64, 128, 256, 512),
                 aspect_ratios=(0.5, 1.0, 2.0)):
        super().__init__()
        self.sizes = sizes
        self.aspect_ratios = aspect_ratios

    def generate_anchors(self, size, aspect_ratios, device):
        """Génère les ancres pour un niveau donné."""
        size = torch.as_tensor(size, dtype=torch.float32, device=device)
        aspect_ratios = torch.as_tensor(aspect_ratios, dtype=torch.float32, device=device)

        h_ratios = torch.sqrt(aspect_ratios)
        w_ratios = 1 / h_ratios

        ws = (w_ratios[:, None] * size[None, :]).view(-1)
        hs = (h_ratios[:, None] * size[None, :]).view(-1)

        base_anchors = torch.stack([-ws, -hs, ws, hs], dim=1) / 2
        return base_anchors

    def forward(self, feature_maps, image_size):
        """
        Args:
            feature_maps: list de tensors (feature maps FPN)
            image_size: tuple (H, W)
        Returns:
            anchors: list d'ancres par image
        """
        device = feature_maps[0].device
        strides = [image_size[0] // f.shape[-2] for f in feature_maps]

        all_anchors = []
        for i, (feat, stride) in enumerate(zip(feature_maps, strides)):
            H, W = feat.shape[-2:]
            size = self.sizes[min(i, len(self.sizes) - 1)]

            base_anchors = self.generate_anchors(
                [size], self.aspect_ratios, device
            )

            # Grille de positions
            shift_y = torch.arange(0, H, device=device) * stride
            shift_x = torch.arange(0, W, device=device) * stride
            shift_y, shift_x = torch.meshgrid(shift_y, shift_x, indexing='ij')
            shifts = torch.stack([shift_x.flatten(), shift_y.flatten(),
                                  shift_x.flatten(), shift_y.flatten()], dim=1)

            anchors = (shifts[:, None, :] + base_anchors[None, :, :]).view(-1, 4)
            all_anchors.append(anchors)

        return all_anchors


class RoIHead(nn.Module):
    """
    Tête de classification après RoI Pooling.
    Classifie chaque région proposée par le RPN.
    """

    def __init__(self, in_channels=256, roi_pool_size=7,
                 fc_dim=1024, num_classes=80):
        super().__init__()

        self.roi_pool_size = roi_pool_size
        self.num_classes = num_classes

        flat_dim = in_channels * roi_pool_size * roi_pool_size

        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, fc_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(fc_dim, fc_dim),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        # Classification
        self.cls_score = nn.Linear(fc_dim, num_classes + 1)   # +1 pour background
        # Régression des boîtes
        self.bbox_pred = nn.Linear(fc_dim, (num_classes + 1) * 4)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls_score.weight, std=0.01)
        nn.init.zeros_(self.cls_score.bias)
        nn.init.normal_(self.bbox_pred.weight, std=0.001)
        nn.init.zeros_(self.bbox_pred.bias)

    def forward(self, features, proposals, image_shapes):
        """
        Args:
            features: list de feature maps FPN [P3, P4, P5]
            proposals: list de tensors (N, 4) — propositions du RPN
            image_shapes: list de tuples (H, W)
        Returns:
            cls_scores: (total_props, num_classes+1)
            bbox_preds: (total_props, (num_classes+1)*4)
        """
        # Préparer les boîtes pour roi_align
        rois = []
        for i, props in enumerate(proposals):
            batch_idx = torch.full((props.shape[0], 1), i,
                                   dtype=props.dtype, device=props.device)
            rois.append(torch.cat([batch_idx, props], dim=1))

        if len(rois) == 0:
            device = features[0].device
            return (torch.zeros(0, self.num_classes + 1, device=device),
                    torch.zeros(0, (self.num_classes + 1) * 4, device=device))

        rois = torch.cat(rois, dim=0)   # (total_props, 5)

        # Sélection du niveau FPN par taille de région (FPN level assignment)
        # Règle : level = floor(log2(sqrt(w*h) / 224)) + 4
        box_sizes = torch.sqrt(
            (rois[:, 3] - rois[:, 1]) * (rois[:, 4] - rois[:, 2])
        )
        target_lvls = torch.floor(torch.log2(box_sizes / 224 + 1e-6) + 4)
        target_lvls = target_lvls.clamp(0, len(features) - 1).long()

        # RoI Align par niveau
        pooled = torch.zeros(
            rois.shape[0], features[0].shape[1],
            self.roi_pool_size, self.roi_pool_size,
            device=features[0].device
        )

        for lvl, feat in enumerate(features):
            mask = target_lvls == lvl
            if not mask.any():
                continue
            scale = 1.0 / (8 * (2 ** lvl))   # stride P3=8, P4=16, P5=32
            pooled[mask] = roi_align(
                feat,
                rois[mask],
                output_size=self.roi_pool_size,
                spatial_scale=scale,
                sampling_ratio=2
            )

        # Classification
        fc_out = self.fc_layers(pooled)
        cls_scores = self.cls_score(fc_out)
        bbox_preds = self.bbox_pred(fc_out)

        return cls_scores, bbox_preds


class TwoStageHead(nn.Module):
    """
    Tête de détection Two-Stage complète.
    RPN → Propositions → RoI Pooling → Classification.
    Utilisée pour les régions complexes (précis).
    """

    def __init__(self, fpn_channels=256, num_classes=80,
                 rpn_nms_thresh=0.7,
                 pre_nms_top_n=2000, post_nms_top_n=1000,
                 roi_pool_size=7, fc_dim=1024):
        super().__init__()

        self.num_classes = num_classes
        self.rpn_nms_thresh = rpn_nms_thresh
        self.pre_nms_top_n = pre_nms_top_n
        self.post_nms_top_n = post_nms_top_n

        num_anchors = 3   # 3 aspect ratios par niveau

        self.rpn = RPNHead(in_channels=fpn_channels, num_anchors=num_anchors)
        self.anchor_generator = AnchorGenerator(
            sizes=(32, 64, 128),
            aspect_ratios=(0.5, 1.0, 2.0)
        )
        self.roi_head = RoIHead(
            in_channels=fpn_channels,
            roi_pool_size=roi_pool_size,
            fc_dim=fc_dim,
            num_classes=num_classes
        )

    def _filter_proposals(self, proposals, objectness, image_shapes):
        """
        Filtre les propositions du RPN par score et NMS.
        Retourne les top-k propositions par image.
        """
        filtered = []

        for i, (props, obj) in enumerate(zip(proposals, objectness)):
            H, W = image_shapes[i]

            # Clip aux dimensions de l'image
            props = props.clamp(min=0)
            props[:, [0, 2]] = props[:, [0, 2]].clamp(max=W)
            props[:, [1, 3]] = props[:, [1, 3]].clamp(max=H)

            # Top-k par score
            scores = obj.sigmoid()
            k = min(self.pre_nms_top_n, scores.shape[0])
            top_scores, top_idx = scores.topk(k)
            top_props = props[top_idx]

            # NMS
            keep = nms(top_props, top_scores, self.rpn_nms_thresh)
            keep = keep[:self.post_nms_top_n]

            filtered.append(top_props[keep])

        return filtered

    def forward(self, fpn_features, image_shapes):
        """
        Args:
            fpn_features: [P3, P4, P5]
            image_shapes: list de tuples (H, W) par image
        Returns:
            cls_scores, bbox_preds, proposals
        """
        B = fpn_features[0].shape[0]

        # RPN
        objectness_list, bbox_deltas_list = self.rpn(fpn_features[:3])

        # Générer les ancres
        all_anchors = self.anchor_generator(fpn_features[:3], image_shapes[0])

        # Décoder les propositions (simplifié — appliquer les deltas aux ancres)
        all_proposals = []
        all_scores = []

        for lvl, (anch, obj, delta) in enumerate(
                zip(all_anchors, objectness_list, bbox_deltas_list)):

            B_curr = obj.shape[0]
            H, W = obj.shape[-2:]
            na = obj.shape[1]

            # Aplatir
            obj_flat = obj.permute(0, 2, 3, 1).reshape(B_curr, -1)
            delta_flat = delta.permute(0, 2, 3, 1).reshape(B_curr, -1, 4)

            all_proposals.append(anch.unsqueeze(0).expand(B_curr, -1, -1) + delta_flat)
            all_scores.append(obj_flat)

        # Concaténer tous les niveaux
        batch_proposals = []
        batch_scores = []
        for b in range(B):
            props = torch.cat([p[b] for p in all_proposals], dim=0)
            scores = torch.cat([s[b] for s in all_scores], dim=0)
            batch_proposals.append(props)
            batch_scores.append(scores)

        # Filtrage NMS
        filtered_proposals = self._filter_proposals(
            batch_proposals, batch_scores, image_shapes
        )

        # RoI Head
        cls_scores, bbox_preds = self.roi_head(
            fpn_features[:3], filtered_proposals, image_shapes
        )

        return cls_scores, bbox_preds, filtered_proposals


if __name__ == "__main__":
    head = TwoStageHead(fpn_channels=256, num_classes=80)
    fpn_features = [
        torch.randn(2, 256, 80, 80),
        torch.randn(2, 256, 40, 40),
        torch.randn(2, 256, 20, 20),
    ]
    image_shapes = [(640, 640), (640, 640)]

    cls_scores, bbox_preds, proposals = head(fpn_features, image_shapes)
    print("Two-Stage Head output:")
    print(f"  cls_scores: {cls_scores.shape}")
    print(f"  bbox_preds: {bbox_preds.shape}")
    print(f"  proposals: {[p.shape for p in proposals]}")
