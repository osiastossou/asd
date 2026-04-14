"""
metrics.py
----------
Métriques d'évaluation pour ASD :
- mAP (mean Average Precision)
- FPS (Frames Per Second)
- Routing statistics
- Complexité computationnelle
"""

import torch
import numpy as np
import time
from collections import defaultdict


def box_iou(box1, box2):
    """
    Calcule l'IoU entre deux ensembles de boîtes.
    Args:
        box1: (N, 4) en format (x1,y1,x2,y2)
        box2: (M, 4) en format (x1,y1,x2,y2)
    Returns:
        iou: (N, M)
    """
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])

    inter_x1 = torch.max(box1[:, 0].unsqueeze(1), box2[:, 0].unsqueeze(0))
    inter_y1 = torch.max(box1[:, 1].unsqueeze(1), box2[:, 1].unsqueeze(0))
    inter_x2 = torch.min(box1[:, 2].unsqueeze(1), box2[:, 2].unsqueeze(0))
    inter_y2 = torch.min(box1[:, 3].unsqueeze(1), box2[:, 3].unsqueeze(0))

    inter_area = (inter_x2 - inter_x1).clamp(0) * (inter_y2 - inter_y1).clamp(0)
    union_area = area1.unsqueeze(1) + area2.unsqueeze(0) - inter_area

    return inter_area / (union_area + 1e-7)


def compute_ap(recall, precision):
    """Calcule l'Average Precision via interpolation sur 101 points."""
    recall = np.concatenate([[0], recall, [1]])
    precision = np.concatenate([[0], precision, [0]])

    # Rendre la précision monotone décroissante
    for i in range(len(precision) - 2, -1, -1):
        precision[i] = max(precision[i], precision[i + 1])

    # Intégrale sous la courbe PR
    idx = np.where(recall[1:] != recall[:-1])[0]
    ap = np.sum((recall[idx + 1] - recall[idx]) * precision[idx + 1])
    return ap


class MeanAveragePrecision:
    """
    Calcule le mAP selon le protocole COCO.
    Supporte IoU thresholds multiples (0.5:0.95).
    """

    def __init__(self, num_classes=80, iou_thresholds=None):
        self.num_classes = num_classes
        if iou_thresholds is None:
            self.iou_thresholds = torch.arange(0.5, 1.0, 0.05).tolist()
        else:
            self.iou_thresholds = iou_thresholds

        self.reset()

    def reset(self):
        """Réinitialise les accumulateurs."""
        self.predictions = []    # list de dicts {"boxes","scores","labels"}
        self.ground_truths = []  # list de dicts {"boxes","labels"}

    def update(self, predictions, targets):
        """
        Ajoute un batch de prédictions et ground truths.
        Args:
            predictions: list de dicts {"boxes","scores","labels"}
            targets: list de dicts {"boxes","labels"}
        """
        for pred, target in zip(predictions, targets):
            self.predictions.append(pred)
            self.ground_truths.append(target)

    def compute(self):
        """
        Calcule le mAP sur toutes les données accumulées.
        Returns:
            dict avec mAP@50, mAP@50:95, AP par classe
        """
        ap_per_class_per_iou = defaultdict(list)

        for iou_thresh in self.iou_thresholds:
            ap_per_class = self._compute_at_iou(iou_thresh)
            for cls, ap in ap_per_class.items():
                ap_per_class_per_iou[cls].append(ap)

        # mAP par classe (moyenne sur IoU thresholds)
        ap_per_class = {
            cls: np.mean(aps)
            for cls, aps in ap_per_class_per_iou.items()
        }

        # mAP@50 (IoU = 0.5 seulement)
        ap_at_50 = self._compute_at_iou(0.5)

        return {
            "mAP@50": np.mean(list(ap_at_50.values())) if ap_at_50 else 0.0,
            "mAP@50:95": np.mean(list(ap_per_class.values())) if ap_per_class else 0.0,
            "ap_per_class": ap_per_class
        }

    def _compute_at_iou(self, iou_thresh):
        """Calcule l'AP par classe à un seuil IoU donné."""
        # Organiser par classe
        cls_preds = defaultdict(list)   # {cls: [(score, tp/fp)]}
        cls_gts = defaultdict(int)      # {cls: nb ground truths}

        for pred, gt in zip(self.predictions, self.ground_truths):
            pred_boxes = pred.get("boxes", torch.zeros(0, 4))
            pred_scores = pred.get("scores", torch.zeros(0))
            pred_labels = pred.get("labels", torch.zeros(0, dtype=torch.long))

            gt_boxes = gt.get("boxes", torch.zeros(0, 4))
            gt_labels = gt.get("labels", torch.zeros(0, dtype=torch.long))

            # Compter les GTs par classe
            for cls in gt_labels.tolist():
                cls_gts[cls] += 1

            if len(pred_boxes) == 0:
                continue

            # Pour chaque prédiction, déterminer TP/FP
            gt_matched = torch.zeros(len(gt_boxes), dtype=torch.bool)

            # Trier par score décroissant
            order = pred_scores.argsort(descending=True)

            for idx in order.tolist():
                cls = pred_labels[idx].item()
                score = pred_scores[idx].item()

                # Chercher GT de la même classe
                gt_mask = gt_labels == cls
                if not gt_mask.any():
                    cls_preds[cls].append((score, 0))  # FP
                    continue

                gt_cls_boxes = gt_boxes[gt_mask]
                gt_cls_indices = torch.where(gt_mask)[0]

                if len(pred_boxes[idx:idx+1]) == 0:
                    continue

                iou = box_iou(pred_boxes[idx:idx+1], gt_cls_boxes)[0]
                best_iou, best_gt = iou.max(0) if len(iou) > 0 else (torch.tensor(0.), torch.tensor(0))

                if best_iou >= iou_thresh:
                    gt_global_idx = gt_cls_indices[best_gt].item()
                    if not gt_matched[gt_global_idx]:
                        gt_matched[gt_global_idx] = True
                        cls_preds[cls].append((score, 1))  # TP
                    else:
                        cls_preds[cls].append((score, 0))  # FP (déjà matché)
                else:
                    cls_preds[cls].append((score, 0))  # FP

        # Calculer AP par classe
        ap_per_class = {}
        for cls in cls_gts:
            n_gt = cls_gts[cls]
            if n_gt == 0:
                continue

            preds = sorted(cls_preds.get(cls, []), key=lambda x: -x[0])
            if not preds:
                ap_per_class[cls] = 0.0
                continue

            tp = np.cumsum([p[1] for p in preds])
            fp = np.cumsum([1 - p[1] for p in preds])
            recall = tp / n_gt
            precision = tp / (tp + fp + 1e-7)

            ap_per_class[cls] = compute_ap(recall, precision)

        return ap_per_class


class FPSBenchmark:
    """
    Benchmark de vitesse pour ASD.
    Mesure et compare les FPS des différents modes.
    """

    def __init__(self, model, device="cuda", warmup=10, runs=100):
        self.model = model
        self.device = device
        self.warmup = warmup
        self.runs = runs

    @torch.no_grad()
    def benchmark(self, img_size=640, batch_size=1):
        """
        Benchmark complet : one-stage, two-stage, et adaptatif.
        Returns:
            dict avec FPS par mode
        """
        self.model.eval()
        dummy = torch.randn(batch_size, 3, img_size, img_size).to(self.device)

        results = {}

        # Mode One-Stage forcé (threshold = 0)
        original_threshold = self.model.router.threshold
        self.model.router.threshold = 1.1   # Jamais de two-stage

        fps_one = self._measure_fps(dummy)
        results["one_stage_fps"] = fps_one

        # Mode Two-Stage forcé (threshold = 0)
        self.model.router.threshold = -0.1  # Toujours two-stage
        fps_two = self._measure_fps(dummy)
        results["two_stage_fps"] = fps_two

        # Mode Adaptatif
        self.model.router.threshold = original_threshold
        fps_adaptive = self._measure_fps(dummy)
        results["adaptive_fps"] = fps_adaptive

        # Restaurer
        self.model.router.threshold = original_threshold

        return results

    def _measure_fps(self, dummy):
        """Mesure les FPS sur N runs après warm-up."""
        # Warm-up
        for _ in range(self.warmup):
            _ = self.model(dummy)

        if self.device == "cuda":
            torch.cuda.synchronize()

        t0 = time.time()
        for _ in range(self.runs):
            _ = self.model(dummy)
            if self.device == "cuda":
                torch.cuda.synchronize()

        elapsed = time.time() - t0
        fps = self.runs / elapsed
        return round(fps, 1)


class RoutingAnalyzer:
    """
    Analyse les décisions de routage du modèle.
    Utile pour comprendre et débugger le comportement du router.
    """

    def __init__(self):
        self.history = []

    def record(self, routing_decision, image_complexity=None):
        """Enregistre une décision de routage."""
        self.history.append({
            "score": routing_decision["final_score"].mean().item(),
            "two_stage": routing_decision["use_two_stage"].float().mean().item(),
            "complexity": image_complexity
        })

    def summary(self):
        """Résumé des statistiques de routage."""
        if not self.history:
            return {}

        scores = [h["score"] for h in self.history]
        two_stage = [h["two_stage"] for h in self.history]

        return {
            "total_images": len(self.history),
            "avg_routing_score": np.mean(scores),
            "std_routing_score": np.std(scores),
            "two_stage_usage": f"{np.mean(two_stage) * 100:.1f}%",
            "one_stage_usage": f"{(1 - np.mean(two_stage)) * 100:.1f}%",
            "score_histogram": np.histogram(scores, bins=10)[0].tolist()
        }
