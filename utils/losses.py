"""
losses.py
---------
Loss function hybride pour ASD.

Trois composantes :
1. Loss de détection (one-stage + two-stage)
2. Loss de routage (récompenser les bonnes décisions)
3. Loss d'efficacité (pénaliser l'usage excessif du two-stage)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import box_iou, sigmoid_focal_loss


class OneStageDetectionLoss(nn.Module):
    """
    Loss YOLO-style pour la branche one-stage.
    Combines : Box loss (CIoU) + Objectness (BCE) + Classification (BCE)
    """

    def __init__(self, num_classes=80, lambda_box=7.5,
                 lambda_cls=0.5, lambda_obj=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_box = lambda_box
        self.lambda_cls = lambda_cls
        self.lambda_obj = lambda_obj

    def ciou_loss(self, pred_boxes, target_boxes):
        """Complete IoU loss."""
        # IoU
        iou = box_iou(pred_boxes, target_boxes).diag()

        # Distance entre centres
        px = (pred_boxes[:, 0] + pred_boxes[:, 2]) / 2
        py = (pred_boxes[:, 1] + pred_boxes[:, 3]) / 2
        tx = (target_boxes[:, 0] + target_boxes[:, 2]) / 2
        ty = (target_boxes[:, 1] + target_boxes[:, 3]) / 2

        pw = pred_boxes[:, 2] - pred_boxes[:, 0]
        ph = pred_boxes[:, 3] - pred_boxes[:, 1]
        tw = target_boxes[:, 2] - target_boxes[:, 0]
        th = target_boxes[:, 3] - target_boxes[:, 1]

        # Diagonal de la boîte englobante
        enc_x1 = torch.min(pred_boxes[:, 0], target_boxes[:, 0])
        enc_y1 = torch.min(pred_boxes[:, 1], target_boxes[:, 1])
        enc_x2 = torch.max(pred_boxes[:, 2], target_boxes[:, 2])
        enc_y2 = torch.max(pred_boxes[:, 3], target_boxes[:, 3])
        c2 = (enc_x2 - enc_x1) ** 2 + (enc_y2 - enc_y1) ** 2 + 1e-7

        rho2 = (px - tx) ** 2 + (py - ty) ** 2

        # Aspect ratio
        v = (4 / (torch.pi ** 2)) * (
            torch.atan(tw / (th + 1e-7)) - torch.atan(pw / (ph + 1e-7))
        ) ** 2
        alpha = v / (1 - iou + v + 1e-7)

        ciou = iou - rho2 / c2 - alpha * v
        return 1 - ciou

    def forward(self, predictions, targets):
        """
        Args:
            predictions: raw predictions du one-stage head
            targets: list de dicts {"boxes", "labels"}
        Returns:
            dict de losses
        """
        # Implémentation simplifiée — dans un vrai projet utiliser
        # l'assignateur d'ancres (TaskAlignedAssigner)
        box_loss = torch.tensor(0.0, requires_grad=True)
        cls_loss = torch.tensor(0.0, requires_grad=True)
        obj_loss = torch.tensor(0.0, requires_grad=True)

        # Placeholder — à compléter avec l'assignateur d'ancres complet
        total = (self.lambda_box * box_loss +
                 self.lambda_cls * cls_loss +
                 self.lambda_obj * obj_loss)

        return {
            "box_loss": box_loss,
            "cls_loss": cls_loss,
            "obj_loss": obj_loss,
            "total": total
        }


class TwoStageDetectionLoss(nn.Module):
    """
    Loss Faster R-CNN style pour la branche two-stage.
    RPN loss + RoI loss.
    """

    def __init__(self, num_classes=80,
                 rpn_lambda=1.0, roi_lambda=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.rpn_lambda = rpn_lambda
        self.roi_lambda = roi_lambda

    def rpn_loss(self, objectness, bbox_deltas, anchors, targets):
        """Loss du RPN."""
        rpn_cls_loss = torch.tensor(0.0, requires_grad=True)
        rpn_box_loss = torch.tensor(0.0, requires_grad=True)
        return rpn_cls_loss, rpn_box_loss

    def roi_loss(self, cls_scores, bbox_preds, proposals, targets):
        """Loss de la tête RoI."""
        # Classification cross-entropy
        cls_loss = torch.tensor(0.0, requires_grad=True)
        # Régression smooth L1
        box_loss = torch.tensor(0.0, requires_grad=True)
        return cls_loss, box_loss

    def forward(self, two_stage_output, targets):
        rpn_cls, rpn_box = self.rpn_loss(None, None, None, targets)
        roi_cls, roi_box = self.roi_loss(
            two_stage_output["two_stage_cls"],
            two_stage_output["two_stage_bbox"],
            two_stage_output["two_stage_proposals"],
            targets
        )

        total = (self.rpn_lambda * (rpn_cls + rpn_box) +
                 self.roi_lambda * (roi_cls + roi_box))

        return {
            "rpn_cls": rpn_cls,
            "rpn_box": rpn_box,
            "roi_cls": roi_cls,
            "roi_box": roi_box,
            "total": total
        }


class RoutingLoss(nn.Module):
    """
    Loss de routage — le coeur de la nouveauté ASD.

    Objectif : apprendre au router à faire les bons choix.
    - Si two-stage améliore significativement → le router aurait dû choisir two-stage
    - Si one-stage suffisait → le router gaspille des ressources en choisissant two-stage

    La loss est calculée APRÈS avoir obtenu les résultats des deux branches.
    """

    def __init__(self, improvement_threshold=0.05, lambda_efficiency=0.1):
        super().__init__()
        self.improvement_threshold = improvement_threshold
        self.lambda_efficiency = lambda_efficiency

    def compute_improvement(self, one_stage_loss, two_stage_loss):
        """
        Mesure si le two-stage apporte une amélioration significative.
        Retourne un score d'amélioration normalisé [0, 1].
        """
        improvement = (one_stage_loss - two_stage_loss) / (one_stage_loss + 1e-7)
        return improvement.clamp(0, 1)

    def forward(self, routing_scores, one_stage_loss, two_stage_loss,
                warmup=False):
        """
        Args:
            routing_scores: (B, 1) — scores du router
            one_stage_loss: (B,) — loss one-stage par image
            two_stage_loss: (B,) — loss two-stage par image
            warmup: si True, pas de routing loss (phases initiales)
        Returns:
            dict de losses
        """
        if warmup:
            return {
                "routing_loss": torch.tensor(0.0),
                "efficiency_loss": torch.tensor(0.0),
                "total": torch.tensor(0.0)
            }

        B = routing_scores.shape[0]
        routing_scores = routing_scores.squeeze(1)   # (B,)

        # Amélioration apportée par le two-stage par image
        improvement = self.compute_improvement(one_stage_loss, two_stage_loss)

        # Target : 1 si two-stage aide vraiment, 0 sinon
        routing_target = (improvement > self.improvement_threshold).float()

        # Loss de décision : le router doit prédire si two-stage est utile
        routing_loss = F.binary_cross_entropy(
            routing_scores, routing_target
        )

        # Loss d'efficacité : pénaliser l'usage excessif du two-stage
        # On veut que le router économise le two-stage autant que possible
        efficiency_loss = routing_scores.mean()

        total = routing_loss + self.lambda_efficiency * efficiency_loss

        return {
            "routing_loss": routing_loss,
            "efficiency_loss": efficiency_loss,
            "two_stage_useful_ratio": routing_target.mean().item(),
            "total": total
        }


class ASDLoss(nn.Module):
    """
    Loss totale du modèle ASD.

    Combine :
    - One-stage detection loss
    - Two-stage detection loss
    - Routing loss

    Avec warm-up : les premières epochs n'utilisent pas la routing loss
    pour laisser les deux branches se stabiliser.
    """

    def __init__(self, num_classes=80,
                 lambda_det=1.0,
                 lambda_routing=0.5,
                 lambda_efficiency=0.1,
                 alpha_warmup_epochs=10):
        super().__init__()

        self.lambda_det = lambda_det
        self.lambda_routing = lambda_routing
        self.alpha_warmup_epochs = alpha_warmup_epochs
        self.current_epoch = 0

        self.one_stage_loss = OneStageDetectionLoss(num_classes)
        self.two_stage_loss = TwoStageDetectionLoss(num_classes)
        self.routing_loss = RoutingLoss(
            lambda_efficiency=lambda_efficiency
        )

    def set_epoch(self, epoch):
        self.current_epoch = epoch

    def forward(self, model_output, targets):
        """
        Args:
            model_output: dict retourné par ASD._forward_train()
            targets: list de dicts {"boxes", "labels"}
        Returns:
            dict de losses + total
        """
        warmup = self.current_epoch < self.alpha_warmup_epochs

        # Detection losses
        os_loss = self.one_stage_loss(
            model_output["one_stage_raw"], targets
        )
        ts_loss = self.two_stage_loss(model_output, targets)

        # Routing loss (nécessite les loss par image)
        # Pour simplifier on utilise les totaux (idéalement par-image)
        os_loss_per_img = os_loss["total"].expand(
            model_output["routing"]["final_score"].shape[0]
        )
        ts_loss_per_img = ts_loss["total"].expand(
            model_output["routing"]["final_score"].shape[0]
        )

        r_loss = self.routing_loss(
            model_output["routing"]["final_score"],
            os_loss_per_img.detach(),
            ts_loss_per_img.detach(),
            warmup=warmup
        )

        # Total
        total = (self.lambda_det * (os_loss["total"] + ts_loss["total"]) +
                 self.lambda_routing * r_loss["total"])

        return {
            "one_stage_det": os_loss["total"],
            "two_stage_det": ts_loss["total"],
            "routing": r_loss["routing_loss"],
            "efficiency": r_loss["efficiency_loss"],
            "total": total,
            "warmup_active": warmup
        }
