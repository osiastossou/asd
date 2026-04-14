"""
visdrone_dataset.py
-------------------
Dataset loader pour VisDrone2019-DET.

Structure attendue (format Kaggle) :
    /kaggle/input/visdrone/
        VisDrone2019-DET-train/
            images/          *.jpg
            annotations/     *.txt
        VisDrone2019-DET-val/
            images/
            annotations/

Format annotation VisDrone (.txt) — une ligne par objet :
    <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<category>,<truncation>,<occlusion>

Catégories VisDrone (0-indexées dans notre mapping) :
    0: ignored region  → ignoré
    1: pedestrian
    2: people
    3: bicycle
    4: car
    5: van
    6: truck
    7: tricycle
    8: awning-tricycle
    9: bus
    10: motor
    11: others          → ignoré
"""

import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import random

# Catégories VisDrone valides (on ignore 0=ignored region et 11=others)
VISDRONE_CLASSES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}

# Remapping vers indices 0-9 continus
VISDRONE_LABEL_MAP = {orig: new for new, orig in enumerate(sorted(VISDRONE_CLASSES.keys()))}
NUM_CLASSES = len(VISDRONE_CLASSES)  # 10


class VisDroneDataset(Dataset):
    """
    Dataset VisDrone2019-DET pour ASD.

    Particularités VisDrone importantes pour ASD :
    - Images haute résolution (typiquement 1920×1080 ou 2000×1500)
    - Objets très petits (souvent < 20px)
    - Densité variable : de 0 à 800+ objets par image
    - Forte proportion d'occlusions et de troncatures
    → Complexité scénique très variable = idéal pour le Complexity Router

    Args:
        img_dir   : dossier des images
        ann_dir   : dossier des annotations .txt
        img_size  : taille de resize (carré)
        augment   : activer les augmentations
        mosaic    : activer l'augmentation mosaïque
        cache     : mettre les images en RAM (accélère l'entraînement)
    """

    def __init__(self, img_dir, ann_dir, img_size=640,
                 augment=True, mosaic=True, cache=False):
        self.img_dir  = Path(img_dir)
        self.ann_dir  = Path(ann_dir)
        self.img_size = img_size
        self.augment  = augment
        self.mosaic   = mosaic

        # Indexer les images
        self.img_files = sorted([
            f for f in self.img_dir.iterdir()
            if f.suffix.lower() in [".jpg", ".jpeg", ".png"]
        ])

        if len(self.img_files) == 0:
            raise RuntimeError(f"Aucune image trouvée dans {img_dir}")

        print(f"VisDrone dataset: {len(self.img_files)} images ({img_dir.name})")

        # Cache optionnel
        self.cache = {}
        if cache:
            print("Mise en cache des images...")
            for f in self.img_files:
                self.cache[f] = cv2.imread(str(f))
            print(f"Cache OK ({len(self.cache)} images)")

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        if self.augment and self.mosaic and random.random() < 0.5:
            return self._mosaic(idx)
        return self._load_single(idx)

    # ── Lecture d'une image + annotations ────────────────────────────────
    def _read_image(self, img_path):
        if img_path in self.cache:
            return self.cache[img_path].copy()
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Image non lisible: {img_path}")
        return img

    def _read_annotations(self, img_path):
        """
        Lit le fichier .txt VisDrone correspondant à img_path.
        Retourne boxes (N,4) en xyxy absolu et labels (N,).
        """
        ann_path = self.ann_dir / (img_path.stem + ".txt")
        boxes, labels = [], []

        if not ann_path.exists():
            return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.int64)

        with open(ann_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) < 6:
                    continue
                x, y, w, h = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
                cat = int(parts[5])

                # Ignorer catégories invalides
                if cat not in VISDRONE_LABEL_MAP:
                    continue
                # Ignorer boîtes dégénérées
                if w <= 0 or h <= 0:
                    continue

                boxes.append([x, y, x + w, y + h])
                labels.append(VISDRONE_LABEL_MAP[cat])

        if boxes:
            return np.array(boxes, dtype=np.float32), np.array(labels, dtype=np.int64)
        return np.zeros((0, 4), dtype=np.float32), np.zeros(0, dtype=np.int64)

    # ── Letterbox resize ─────────────────────────────────────────────────
    def _letterbox(self, img, boxes):
        h, w = img.shape[:2]
        s = self.img_size
        ratio = min(s / h, s / w)
        new_h, new_w = int(h * ratio), int(w * ratio)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        pad_h = (s - new_h) // 2
        pad_w = (s - new_w) // 2
        img = cv2.copyMakeBorder(img, pad_h, s - new_h - pad_h,
                                 pad_w, s - new_w - pad_w,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))

        if len(boxes):
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * ratio + pad_w
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * ratio + pad_h

        return img, boxes, ratio, (pad_w, pad_h)

    # ── Augmentations ────────────────────────────────────────────────────
    def _augment_img(self, img, boxes):
        # Flip horizontal
        if random.random() > 0.5:
            img = img[:, ::-1, :].copy()
            if len(boxes):
                w = img.shape[1]
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

        # HSV jitter
        if random.random() > 0.3:
            img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
            img_hsv[:, :, 0] *= 1 + random.uniform(-0.015, 0.015)
            img_hsv[:, :, 1] *= 1 + random.uniform(-0.7,   0.7)
            img_hsv[:, :, 2] *= 1 + random.uniform(-0.4,   0.4)
            img = cv2.cvtColor(img_hsv.clip(0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)

        # Scale jitter (important pour les petits objets de VisDrone)
        if random.random() > 0.5:
            scale = random.uniform(0.6, 1.4)
            h, w = img.shape[:2]
            new_h, new_w = int(h * scale), int(w * scale)
            img = cv2.resize(img, (new_w, new_h))
            # Crop ou pad vers img_size
            img, boxes, _, _ = self._letterbox(img, boxes)

        return img, boxes

    # ── Mosaic 4 images ──────────────────────────────────────────────────
    def _mosaic(self, idx):
        """
        Combine 4 images VisDrone en mosaïque.
        Particulièrement utile pour les petits objets.
        """
        indices = [idx] + random.choices(range(len(self)), k=3)
        s = self.img_size
        mosaic = np.full((s, s, 3), 114, dtype=np.uint8)
        all_boxes, all_labels = [], []

        positions = [(0, 0), (s//2, 0), (0, s//2), (s//2, s//2)]

        for i, idx_ in enumerate(indices):
            f = self.img_files[idx_]
            img = self._read_image(f)
            boxes, labels = self._read_annotations(f)

            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            h, w = img.shape[:2]
            tile_size = s // 2

            # Resize tile
            r = min(tile_size / h, tile_size / w)
            nh, nw = int(h * r), int(w * r)
            img_r = cv2.resize(img, (nw, nh))

            x0, y0 = positions[i]
            mosaic[y0:y0+nh, x0:x0+nw] = img_r[:tile_size, :tile_size]

            if len(boxes):
                b = boxes.copy()
                b[:, [0, 2]] = (b[:, [0, 2]] * r + x0).clip(0, s)
                b[:, [1, 3]] = (b[:, [1, 3]] * r + y0).clip(0, s)
                # Filtrer les boîtes trop petites après resize
                valid = (b[:, 2] - b[:, 0] > 2) & (b[:, 3] - b[:, 1] > 2)
                all_boxes.append(b[valid])
                all_labels.append(labels[valid])

        boxes  = np.concatenate(all_boxes,  0) if all_boxes  else np.zeros((0,4), np.float32)
        labels = np.concatenate(all_labels, 0) if all_labels else np.zeros(0, np.int64)

        img_t = torch.from_numpy(mosaic.astype(np.float32) / 255.).permute(2, 0, 1)
        return img_t, {"boxes": torch.from_numpy(boxes),
                       "labels": torch.from_numpy(labels),
                       "image_id": torch.tensor(idx)}

    # ── Chargement simple ────────────────────────────────────────────────
    def _load_single(self, idx):
        f = self.img_files[idx]
        img = self._read_image(f)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        boxes, labels = self._read_annotations(f)

        img, boxes, _, _ = self._letterbox(img, boxes)

        if self.augment:
            img, boxes = self._augment_img(img, boxes)

        # Clip final
        if len(boxes):
            s = self.img_size
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, s)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, s)
            valid = (boxes[:, 2] - boxes[:, 0] > 1) & (boxes[:, 3] - boxes[:, 1] > 1)
            boxes, labels = boxes[valid], labels[valid]

        img_t = torch.from_numpy(img.astype(np.float32) / 255.).permute(2, 0, 1)
        return img_t, {"boxes": torch.from_numpy(boxes),
                       "labels": torch.from_numpy(labels),
                       "image_id": torch.tensor(idx)}

    # ── Statistiques du dataset ──────────────────────────────────────────
    def compute_stats(self, max_imgs=500):
        """
        Analyse rapide : distribution des objets par image.
        Utile pour comprendre la complexité du dataset.
        """
        counts = []
        for f in self.img_files[:max_imgs]:
            boxes, _ = self._read_annotations(f)
            counts.append(len(boxes))
        counts = np.array(counts)
        print(f"\n=== VisDrone Stats ({min(max_imgs, len(self.img_files))} images) ===")
        print(f"  Objets/image : min={counts.min()}, max={counts.max()}, "
              f"mean={counts.mean():.1f}, median={np.median(counts):.0f}")
        print(f"  Images vides : {(counts==0).sum()}")
        print(f"  Images denses (>50 obj) : {(counts>50).sum()}")
        return counts


def collate_fn(batch):
    imgs, targets = zip(*batch)
    return torch.stack(imgs), list(targets)


def get_visdrone_loaders(base_dir, img_size=640,
                         batch_size=8, num_workers=4,
                         cache=False):
    """
    Crée les DataLoaders train et val pour VisDrone.

    Args:
        base_dir : racine du dataset, ex: /kaggle/input/visdrone
    """
    base = Path(base_dir)

    train_ds = VisDroneDataset(
        img_dir  = base / "VisDrone2019-DET-train" / "images",
        ann_dir  = base / "VisDrone2019-DET-train" / "annotations",
        img_size = img_size,
        augment  = True,
        mosaic   = True,
        cache    = cache,
    )
    val_ds = VisDroneDataset(
        img_dir  = base / "VisDrone2019-DET-val" / "images",
        ann_dir  = base / "VisDrone2019-DET-val" / "annotations",
        img_size = img_size,
        augment  = False,
        mosaic   = False,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True,
                              collate_fn=collate_fn, drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True,
                              collate_fn=collate_fn)

    return train_loader, val_loader, train_ds, val_ds
