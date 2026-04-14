"""
inference.py
------------
Script d'inférence et de visualisation pour ASD.

Usage :
    python scripts/inference.py --model best.pth --source image.jpg
    python scripts/inference.py --model best.pth --source video.mp4
    python scripts/inference.py --model best.pth --source 0  # webcam
"""

import argparse
import sys
import torch
import cv2
import numpy as np
from pathlib import Path
import time

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.asd import AdaptiveStageDetector


# Couleurs par branche de routage
COLORS = {
    "one_stage": (0, 255, 100),    # Vert — rapide
    "two_stage": (0, 100, 255),    # Rouge — précis
    "default":   (255, 200, 0)     # Jaune
}

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush"
]


def preprocess(img, img_size=640):
    """Prétraite une image pour le modèle."""
    h, w = img.shape[:2]
    ratio = min(img_size / h, img_size / w)
    new_h, new_w = int(h * ratio), int(w * ratio)
    img_resized = cv2.resize(img, (new_w, new_h))

    # Padding
    pad_h = (img_size - new_h) // 2
    pad_w = (img_size - new_w) // 2
    img_padded = cv2.copyMakeBorder(
        img_resized, pad_h, img_size - new_h - pad_h,
        pad_w, img_size - new_w - pad_w,
        cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )

    img_tensor = torch.from_numpy(img_padded).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0)

    return img_tensor, ratio, (pad_w, pad_h)


def postprocess_boxes(boxes, ratio, padding, orig_shape):
    """Convertit les boîtes de l'espace modèle vers l'espace image original."""
    pad_w, pad_h = padding
    boxes = boxes.clone()
    boxes[:, [0, 2]] -= pad_w
    boxes[:, [1, 3]] -= pad_h
    boxes /= ratio
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, orig_shape[1])
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, orig_shape[0])
    return boxes


def draw_detections(img, result, class_names=None, conf_thresh=0.25):
    """
    Dessine les détections sur l'image.
    Couleur différente selon la branche utilisée (one-stage vs two-stage).
    """
    if class_names is None:
        class_names = COCO_CLASSES

    boxes = result.get("boxes", torch.zeros(0, 4))
    scores = result.get("scores", torch.zeros(0))
    labels = result.get("labels", torch.zeros(0, dtype=torch.long))
    branch = result.get("branch", "default")

    color = COLORS.get(branch, COLORS["default"])
    overlay = img.copy()

    for i in range(len(boxes)):
        if scores[i] < conf_thresh:
            continue

        x1, y1, x2, y2 = boxes[i].int().tolist()
        score = scores[i].item()
        label = labels[i].item()
        cls_name = class_names[label] if label < len(class_names) else str(label)

        # Boîte
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)

        # Label
        label_text = f"{cls_name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(overlay, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(overlay, label_text, (x1 + 2, y1 - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    # Indicateur de branche (coin haut-gauche)
    branch_text = f"Branch: {branch.replace('_', '-').upper()}"
    cv2.putText(overlay, branch_text, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    return overlay


def draw_routing_overlay(img, routing_score, threshold=0.5):
    """
    Affiche le score de routage et la décision en overlay.
    Utile pour débugger et comprendre le comportement du router.
    """
    score = routing_score if isinstance(routing_score, float) else routing_score.item()
    decision = "TWO-STAGE" if score >= threshold else "ONE-STAGE"
    color = COLORS["two_stage"] if score >= threshold else COLORS["one_stage"]

    # Barre de score
    bar_w = 200
    bar_h = 15
    filled = int(score * bar_w)

    x, y = 10, img.shape[0] - 50
    cv2.rectangle(img, (x, y), (x + bar_w, y + bar_h), (50, 50, 50), -1)
    cv2.rectangle(img, (x, y), (x + filled, y + bar_h), color, -1)
    cv2.rectangle(img, (x, y), (x + bar_w, y + bar_h), (200, 200, 200), 1)

    text = f"Router: {score:.3f} → {decision}"
    cv2.putText(img, text, (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

    return img


class ASDPredictor:
    """
    Interface de haut niveau pour l'inférence ASD.
    Gère images, vidéos et webcam.
    """

    def __init__(self, model_path, device="cuda", img_size=640,
                 conf_thresh=0.25, speed_budget=None):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.img_size = img_size
        self.conf_thresh = conf_thresh
        self.speed_budget = speed_budget

        # Charger le modèle
        self.model = self._load_model(model_path)
        print(f"Modèle chargé sur {self.device}")

    def _load_model(self, path):
        """Charge le modèle depuis un checkpoint."""
        if path == "scratch":
            # Mode test sans checkpoint
            model = AdaptiveStageDetector(num_classes=80)
        else:
            checkpoint = torch.load(path, map_location=self.device)
            config = checkpoint.get("config", {})
            num_classes = config.get("model", {}).get("num_classes", 80)
            model = AdaptiveStageDetector(num_classes=num_classes)
            model.load_state_dict(checkpoint["model_state"])
            if "router_threshold" in checkpoint:
                model.router.threshold = checkpoint["router_threshold"]

        model.to(self.device).eval()
        return model

    @torch.no_grad()
    def predict_image(self, img_path, save_path=None, show=True):
        """Inférence sur une image."""
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Image non trouvée : {img_path}")

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        tensor, ratio, padding = preprocess(img_rgb, self.img_size)
        tensor = tensor.to(self.device)

        t0 = time.time()
        results = self.model.predict(tensor, speed_budget_ms=self.speed_budget)
        elapsed = (time.time() - t0) * 1000

        result = results[0]

        # Post-traitement des boîtes
        if len(result["boxes"]) > 0:
            result["boxes"] = postprocess_boxes(
                result["boxes"], ratio, padding, img.shape
            )

        # Visualisation
        vis = draw_detections(img, result, conf_thresh=self.conf_thresh)

        # Infos
        n_det = len(result["boxes"])
        branch = result.get("branch", "?")
        print(f"Détections : {n_det} | Branche : {branch} | Temps : {elapsed:.1f}ms")

        if save_path:
            cv2.imwrite(str(save_path), vis)
            print(f"Sauvegardé : {save_path}")

        if show:
            cv2.imshow("ASD Detection", vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()

        return result, vis

    @torch.no_grad()
    def predict_video(self, source, save_path=None, show=True):
        """
        Inférence sur une vidéo ou webcam.
        source: chemin vidéo ou 0 pour webcam.
        """
        cap = cv2.VideoCapture(int(source) if str(source).isdigit() else str(source))

        if not cap.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir : {source}")

        # Writer vidéo
        writer = None
        if save_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer = cv2.VideoWriter(str(save_path), fourcc, fps, (w, h))

        frame_count = 0
        fps_history = []

        print("Appuyer sur 'q' pour quitter, 'r' pour afficher le score de routage")
        show_routing = False

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tensor, ratio, padding = preprocess(frame_rgb, self.img_size)
            tensor = tensor.to(self.device)

            t0 = time.time()
            results = self.model.predict(tensor, speed_budget_ms=self.speed_budget)
            elapsed = (time.time() - t0) * 1000

            result = results[0]
            if len(result["boxes"]) > 0:
                result["boxes"] = postprocess_boxes(
                    result["boxes"], ratio, padding, frame.shape
                )

            # Visualisation
            vis = draw_detections(frame, result, conf_thresh=self.conf_thresh)

            if show_routing and "final_score" in result:
                vis = draw_routing_overlay(
                    vis, result.get("routing_score", 0.0),
                    self.model.router.threshold
                )

            # FPS
            fps_history.append(1000 / max(elapsed, 1))
            if len(fps_history) > 30:
                fps_history.pop(0)
            avg_fps = sum(fps_history) / len(fps_history)

            cv2.putText(vis, f"FPS: {avg_fps:.0f}", (vis.shape[1] - 110, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            if writer:
                writer.write(vis)

            if show:
                cv2.imshow("ASD Detection", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    show_routing = not show_routing

            frame_count += 1

        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        print(f"Traitement terminé : {frame_count} frames")
        print(f"Stats de routage : {self.model.get_routing_stats()}")


def main():
    parser = argparse.ArgumentParser(description="ASD Inference")
    parser.add_argument("--model", default="scratch",
                        help="Checkpoint (.pth) ou 'scratch'")
    parser.add_argument("--source", default="0",
                        help="Image, vidéo, ou 0 pour webcam")
    parser.add_argument("--img-size", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--speed-budget", type=float, default=None,
                        help="Budget temps max en ms")
    parser.add_argument("--save", default=None, help="Chemin de sauvegarde")
    parser.add_argument("--no-show", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    predictor = ASDPredictor(
        model_path=args.model,
        device=args.device,
        img_size=args.img_size,
        conf_thresh=args.conf,
        speed_budget=args.speed_budget
    )

    source = args.source
    show = not args.no_show

    # Déterminer le type de source
    source_path = Path(source) if not source.isdigit() else None
    is_video = source_path and source_path.suffix in [".mp4", ".avi", ".mov", ".mkv"]
    is_image = source_path and source_path.suffix in [".jpg", ".jpeg", ".png", ".bmp"]
    is_webcam = source.isdigit()

    if is_image:
        predictor.predict_image(source, save_path=args.save, show=show)
    elif is_video or is_webcam:
        predictor.predict_video(source, save_path=args.save, show=show)
    else:
        print(f"Source non reconnue : {source}")


if __name__ == "__main__":
    main()
