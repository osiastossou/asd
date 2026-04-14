"""
asd.py
------
AdaptiveStageDetector — Modèle complet.

Intègre :
- Backbone ResNet50 + FPN
- Complexity Router
- One-Stage Head (YOLO style)
- Two-Stage Head (RPN + RoI)
- Fusion NMS unifiée
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import nms
import time

from .backbone import BackboneWithFPN
from .router import ComplexityRouter
from .one_stage_head import OneStageHead
from .two_stage_head import TwoStageHead


class AdaptiveStageDetector(nn.Module):
    """
    Modèle principal ASD.

    À l'inférence :
    - Le Complexity Router analyse chaque image
    - Les images simples → One-Stage (rapide)
    - Les images complexes → Two-Stage (précis)
    - Ou mode mixte : one-stage + two-stage en parallèle avec fusion

    Paramètres :
        num_classes     : nombre de classes à détecter
        img_size        : taille d'entrée (défaut 640)
        router_threshold: seuil pour basculer en two-stage (0-1)
        use_temporal    : router avec mémoire temporelle (pour vidéo)
        speed_budget_ms : budget de temps max en ms (None = pas de limite)
    """

    def __init__(self, num_classes=80, img_size=640,
                 router_threshold=0.5, use_temporal=False,
                 fpn_channels=256):
        super().__init__()

        self.num_classes = num_classes
        self.img_size = img_size
        self.router_threshold = router_threshold

        # --- Composants ---
        self.backbone = BackboneWithFPN(
            pretrained=True,
            fpn_out_channels=fpn_channels,
            num_levels=5
        )

        self.router = ComplexityRouter(
            backbone_channels=2048,
            fpn_channels=fpn_channels,
            hidden_dim=256,
            threshold=router_threshold,
            use_temporal=use_temporal
        )

        self.one_stage = OneStageHead(
            fpn_channels=fpn_channels,
            num_classes=num_classes
        )

        self.two_stage = TwoStageHead(
            fpn_channels=fpn_channels,
            num_classes=num_classes
        )

        # Statistiques de routage (pour monitoring)
        self.routing_history = []

    def forward(self, images, targets=None, image_shapes=None):
        """
        Forward pass principal.

        En entraînement : retourne les outputs des deux branches + routing info
        En inférence    : retourne les détections finales

        Args:
            images      : tensor (B, 3, H, W)
            targets     : list de dicts (pour l'entraînement)
            image_shapes: list de tuples (H, W) — défaut : img_size x img_size
        Returns:
            En training : {"one_stage": ..., "two_stage": ..., "routing": ...}
            En inference: list de dicts {"boxes", "scores", "labels"}
        """
        B = images.shape[0]

        if image_shapes is None:
            image_shapes = [(self.img_size, self.img_size)] * B

        # 1. Backbone + FPN
        features_raw, fpn_features = self.backbone(images)

        # 2. Complexity Router
        routing = self.router(features_raw, fpn_features)
        use_two_stage = routing["use_two_stage"]   # (B, 1)

        if self.training:
            return self._forward_train(
                fpn_features, routing, image_shapes, targets
            )
        else:
            return self._forward_infer(
                fpn_features, routing, use_two_stage, image_shapes
            )

    def _forward_train(self, fpn_features, routing, image_shapes, targets):
        """
        Entraînement : on fait passer TOUTES les images dans les DEUX branches.
        La loss de routage apprend ensuite à choisir la bonne.
        """
        # One-Stage sur toutes les images
        one_stage_raw, one_stage_decoded = self.one_stage(fpn_features)

        # Two-Stage sur toutes les images
        cls_scores, bbox_preds, proposals = self.two_stage(fpn_features, image_shapes)

        return {
            "one_stage_raw": one_stage_raw,
            "one_stage_decoded": one_stage_decoded,
            "two_stage_cls": cls_scores,
            "two_stage_bbox": bbox_preds,
            "two_stage_proposals": proposals,
            "routing": routing
        }

    def _forward_infer(self, fpn_features, routing, use_two_stage, image_shapes):
        """
        Inférence : routing adaptatif par image.
        """
        B = fpn_features[0].shape[0]
        results = [None] * B

        # Séparer les images selon la décision du router
        one_stage_indices = []
        two_stage_indices = []

        for b in range(B):
            if use_two_stage[b].item() >= 0.5:
                two_stage_indices.append(b)
            else:
                one_stage_indices.append(b)

        # --- One-Stage ---
        if one_stage_indices:
            os_idx = torch.tensor(one_stage_indices, device=fpn_features[0].device)
            os_fpn = [f[os_idx] for f in fpn_features]
            _, os_decoded = self.one_stage(os_fpn)
            os_detections = self._decode_one_stage(os_decoded)
            for i, b in enumerate(one_stage_indices):
                results[b] = os_detections[i]
                results[b]["branch"] = "one_stage"

        # --- Two-Stage ---
        if two_stage_indices:
            ts_idx = torch.tensor(two_stage_indices, device=fpn_features[0].device)
            ts_fpn = [f[ts_idx] for f in fpn_features]
            ts_shapes = [image_shapes[b] for b in two_stage_indices]
            cls_scores, bbox_preds, proposals = self.two_stage(ts_fpn, ts_shapes)
            ts_detections = self._decode_two_stage(cls_scores, bbox_preds, proposals)
            for i, b in enumerate(two_stage_indices):
                results[b] = ts_detections[i]
                results[b]["branch"] = "two_stage"

        # Enregistrer stats de routage
        self.routing_history.append({
            "one_stage": len(one_stage_indices),
            "two_stage": len(two_stage_indices),
            "ratio": routing["routing_ratio"]
        })

        return results

    def _decode_one_stage(self, decoded_predictions,
                          conf_thresh=0.25, nms_thresh=0.45):
        """Convertit les prédictions one-stage en détections finales."""
        B = decoded_predictions[0].shape[0]
        results = []

        for b in range(B):
            # Concaténer tous les niveaux
            all_preds = torch.cat([d[b] for d in decoded_predictions], dim=0)

            # Filtrer par confidence
            scores = all_preds[:, 4]
            mask = scores > conf_thresh
            all_preds = all_preds[mask]

            if all_preds.shape[0] == 0:
                results.append({
                    "boxes": torch.zeros(0, 4),
                    "scores": torch.zeros(0),
                    "labels": torch.zeros(0, dtype=torch.long)
                })
                continue

            boxes = all_preds[:, :4]
            conf = all_preds[:, 4]
            cls_probs = all_preds[:, 5:]
            cls_scores, cls_labels = cls_probs.max(dim=-1)
            final_scores = conf * cls_scores

            # NMS
            keep = nms(boxes, final_scores, nms_thresh)

            results.append({
                "boxes": boxes[keep],
                "scores": final_scores[keep],
                "labels": cls_labels[keep]
            })

        return results

    def _decode_two_stage(self, cls_scores, bbox_preds, proposals,
                          score_thresh=0.05, nms_thresh=0.5):
        """Convertit les sorties two-stage en détections finales."""
        results = []
        B = len(proposals)

        # Découper les scores par image (selon nb de propositions)
        prop_counts = [p.shape[0] for p in proposals]
        cls_split = torch.split(cls_scores, prop_counts)
        bbox_split = torch.split(bbox_preds, prop_counts)

        for b in range(B):
            cls = cls_split[b]      # (N, num_classes+1)
            bbox = bbox_split[b]    # (N, (num_classes+1)*4)
            props = proposals[b]    # (N, 4)

            if cls.shape[0] == 0:
                results.append({
                    "boxes": torch.zeros(0, 4),
                    "scores": torch.zeros(0),
                    "labels": torch.zeros(0, dtype=torch.long)
                })
                continue

            # Softmax sur les classes (ignore background = classe 0)
            cls_probs = F.softmax(cls, dim=-1)[:, 1:]   # (N, num_classes)
            scores, labels = cls_probs.max(dim=-1)

            # Filtre par score
            mask = scores > score_thresh
            scores = scores[mask]
            labels = labels[mask]
            boxes = props[mask]

            # NMS
            if boxes.shape[0] > 0:
                keep = nms(boxes, scores, nms_thresh)
                results.append({
                    "boxes": boxes[keep],
                    "scores": scores[keep],
                    "labels": labels[keep]
                })
            else:
                results.append({
                    "boxes": torch.zeros(0, 4),
                    "scores": torch.zeros(0),
                    "labels": torch.zeros(0, dtype=torch.long)
                })

        return results

    def predict(self, images, speed_budget_ms=None):
        """
        Interface de haut niveau pour l'inférence.
        Gère le budget de temps si spécifié.

        Args:
            images: tensor (B, 3, H, W) ou chemin d'image
            speed_budget_ms: budget de temps max en ms
        Returns:
            list de dicts {"boxes", "scores", "labels", "branch"}
        """
        self.eval()

        if speed_budget_ms is not None:
            # Adapter le threshold en fonction du budget
            self._adapt_threshold_for_budget(speed_budget_ms)

        with torch.no_grad():
            t0 = time.time()
            results = self.forward(images)
            elapsed = (time.time() - t0) * 1000

        if speed_budget_ms is not None and elapsed > speed_budget_ms:
            # On était trop lent → baisser le threshold pour moins de two-stage
            self.router.threshold = min(
                1.0,
                self.router.threshold + 0.05
            )

        return results

    def _adapt_threshold_for_budget(self, budget_ms):
        """Adapte dynamiquement le threshold du router selon l'historique."""
        if len(self.routing_history) < 5:
            return

        # Estimation du temps moyen par image selon le ratio
        avg_ratio = sum(h["ratio"] for h in self.routing_history[-10:]) / 10
        # Two-stage ≈ 50ms, One-stage ≈ 5ms (estimations)
        estimated_time = avg_ratio * 50 + (1 - avg_ratio) * 5

        if estimated_time > budget_ms:
            self.router.threshold = min(1.0, self.router.threshold + 0.02)
        elif estimated_time < budget_ms * 0.8:
            self.router.threshold = max(0.0, self.router.threshold - 0.02)

    def get_routing_stats(self):
        """Retourne les statistiques de routage accumulées."""
        if not self.routing_history:
            return {}
        total = len(self.routing_history)
        avg_ratio = sum(h["ratio"] for h in self.routing_history) / total
        return {
            "total_batches": total,
            "avg_two_stage_ratio": f"{avg_ratio * 100:.1f}%",
            "avg_one_stage_ratio": f"{(1 - avg_ratio) * 100:.1f}%",
            "current_threshold": self.router.threshold
        }

    def freeze_backbone(self):
        """Gèle le backbone pour fine-tuning du router uniquement."""
        for param in self.backbone.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Dégèle le backbone."""
        for param in self.backbone.parameters():
            param.requires_grad = True


def build_asd(config):
    """Factory function pour construire ASD depuis un fichier de config."""
    import yaml

    if isinstance(config, str):
        with open(config) as f:
            config = yaml.safe_load(f)

    model = AdaptiveStageDetector(
        num_classes=config["model"]["num_classes"],
        img_size=config["model"]["img_size"],
        router_threshold=config["router"]["threshold"],
        fpn_channels=config["fpn"]["out_channels"]
    )

    return model


if __name__ == "__main__":
    model = AdaptiveStageDetector(num_classes=80, pretrained=False)
    model.eval()

    x = torch.randn(2, 3, 640, 640)

    with torch.no_grad():
        results = model(x)

    print(f"Résultats pour {len(results)} images:")
    for i, r in enumerate(results):
        print(f"  Image {i}: {r['boxes'].shape[0]} détections — branche: {r['branch']}")
        print(f"    Scores: {r['scores'][:3].tolist() if len(r['scores']) > 0 else []}")

    print("\nStats de routage:", model.get_routing_stats())
