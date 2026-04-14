"""
dataset.py
----------
Dataset compatible COCO et custom pour ASD.
Gère les augmentations : Mosaic, MixUp, Flips, HSV.
"""

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import numpy as np
import cv2
import json
import os
import random
from pathlib import Path


class COCODataset(Dataset):
    """
    Dataset COCO pour la détection d'objets.
    Compatible avec les annotations COCO format JSON.
    """

    def __init__(self, img_dir, ann_file, img_size=640,
                 augment=True, mosaic=True, mixup=False):
        self.img_dir = Path(img_dir)
        self.img_size = img_size
        self.augment = augment
        self.mosaic = mosaic
        self.mixup = mixup

        # Charger les annotations
        with open(ann_file) as f:
            data = json.load(f)

        self.images = {img["id"]: img for img in data["images"]}
        self.categories = {cat["id"]: cat for cat in data["categories"]}

        # Indexer les annotations par image
        self.annotations = {}
        for ann in data["annotations"]:
            img_id = ann["image_id"]
            if img_id not in self.annotations:
                self.annotations[img_id] = []
            self.annotations[img_id].append(ann)

        self.img_ids = list(self.images.keys())

        # Mapping catégories → indices continus
        cat_ids = sorted(self.categories.keys())
        self.cat_id_to_label = {cat_id: i for i, cat_id in enumerate(cat_ids)}

        print(f"Dataset chargé : {len(self.img_ids)} images, "
              f"{len(self.categories)} classes")

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]

        if self.augment and self.mosaic and random.random() < 0.5:
            return self._load_mosaic(idx)
        else:
            return self._load_single(img_id)

    def _load_image(self, img_id):
        """Charge une image et ses annotations."""
        img_info = self.images[img_id]
        img_path = self.img_dir / img_info["file_name"]
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        anns = self.annotations.get(img_id, [])
        boxes = []
        labels = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            # Convertir COCO (x,y,w,h) → (x1,y1,x2,y2)
            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat_id_to_label[ann["category_id"]])

        boxes = np.array(boxes, dtype=np.float32) if boxes else np.zeros((0, 4))
        labels = np.array(labels, dtype=np.int64) if labels else np.zeros(0)

        return img, boxes, labels

    def _load_single(self, img_id):
        """Charge et prépare une seule image."""
        img, boxes, labels = self._load_image(img_id)

        # Resize
        img, boxes = self._resize(img, boxes)

        # Augmentations
        if self.augment:
            img, boxes = self._augment(img, boxes)

        # Normalisation
        img = self._normalize(img)
        img = torch.from_numpy(img).permute(2, 0, 1).float()

        target = {
            "boxes": torch.from_numpy(boxes),
            "labels": torch.from_numpy(labels),
            "image_id": torch.tensor(img_id)
        }

        return img, target

    def _load_mosaic(self, idx):
        """
        Augmentation Mosaic : combine 4 images en une.
        Très efficace pour détecter les petits objets.
        """
        # Sélectionner 3 autres images aléatoirement
        indices = [idx] + random.choices(range(len(self)), k=3)
        imgs, all_boxes, all_labels = [], [], []

        s = self.img_size
        xc = int(random.uniform(s * 0.25, s * 0.75))
        yc = int(random.uniform(s * 0.25, s * 0.75))

        mosaic_img = np.zeros((s, s, 3), dtype=np.uint8)

        for i, idx_ in enumerate(indices):
            img_id = self.img_ids[idx_]
            img, boxes, labels = self._load_image(img_id)

            h, w = img.shape[:2]
            img_r = cv2.resize(img, (s // 2, s // 2))
            hr, wr = img_r.shape[:2]

            # Positions dans la mosaïque
            if i == 0:     # haut-gauche
                x1, y1 = 0, 0
            elif i == 1:   # haut-droite
                x1, y1 = s // 2, 0
            elif i == 2:   # bas-gauche
                x1, y1 = 0, s // 2
            else:          # bas-droite
                x1, y1 = s // 2, s // 2

            mosaic_img[y1:y1+hr, x1:x1+wr] = img_r

            # Adapter les boîtes
            if len(boxes) > 0:
                scale_x = wr / w
                scale_y = hr / h
                boxes_scaled = boxes.copy()
                boxes_scaled[:, [0, 2]] = boxes[:, [0, 2]] * scale_x + x1
                boxes_scaled[:, [1, 3]] = boxes[:, [1, 3]] * scale_y + y1
                all_boxes.append(boxes_scaled)
                all_labels.append(labels)

        # Concaténer les annotations
        if all_boxes:
            all_boxes = np.concatenate(all_boxes, axis=0)
            all_labels = np.concatenate(all_labels, axis=0)
        else:
            all_boxes = np.zeros((0, 4))
            all_labels = np.zeros(0, dtype=np.int64)

        # Clip aux dimensions
        all_boxes[:, [0, 2]] = all_boxes[:, [0, 2]].clip(0, s)
        all_boxes[:, [1, 3]] = all_boxes[:, [1, 3]].clip(0, s)

        img = self._normalize(mosaic_img)
        img = torch.from_numpy(img).permute(2, 0, 1).float()

        target = {
            "boxes": torch.from_numpy(all_boxes),
            "labels": torch.from_numpy(all_labels),
            "image_id": torch.tensor(self.img_ids[idx])
        }

        return img, target

    def _resize(self, img, boxes):
        """Resize l'image en gardant le ratio (letterbox)."""
        h, w = img.shape[:2]
        s = self.img_size
        ratio = min(s / h, s / w)
        new_h, new_w = int(h * ratio), int(w * ratio)
        img = cv2.resize(img, (new_w, new_h))

        # Padding
        pad_h = (s - new_h) // 2
        pad_w = (s - new_w) // 2
        img = cv2.copyMakeBorder(img, pad_h, s-new_h-pad_h,
                                 pad_w, s-new_w-pad_w,
                                 cv2.BORDER_CONSTANT, value=(114, 114, 114))
        # Adapter les boîtes
        if len(boxes) > 0:
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * ratio + pad_w
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * ratio + pad_h

        return img, boxes

    def _augment(self, img, boxes):
        """Augmentations standard."""
        # Flip horizontal
        if random.random() > 0.5:
            img = img[:, ::-1, :].copy()
            if len(boxes) > 0:
                w = img.shape[1]
                boxes[:, [0, 2]] = w - boxes[:, [2, 0]]

        # HSV
        if random.random() > 0.5:
            img = self._hsv_augment(img)

        return img, boxes

    def _hsv_augment(self, img, hgain=0.015, sgain=0.7, vgain=0.4):
        """Augmentation couleur HSV."""
        img_hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        img_hsv[:, :, 0] *= 1 + random.uniform(-hgain, hgain)
        img_hsv[:, :, 1] *= 1 + random.uniform(-sgain, sgain)
        img_hsv[:, :, 2] *= 1 + random.uniform(-vgain, vgain)
        img_hsv = img_hsv.clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(img_hsv, cv2.COLOR_HSV2RGB)

    def _normalize(self, img):
        """Normalisation [0,255] → [0,1]."""
        return img.astype(np.float32) / 255.0


def collate_fn(batch):
    """Fonction de collation pour DataLoader (gère les tailles variables)."""
    imgs, targets = zip(*batch)
    imgs = torch.stack(imgs, 0)
    return imgs, list(targets)


def get_dataloader(img_dir, ann_file, img_size=640,
                   batch_size=16, num_workers=4,
                   augment=True, shuffle=True):
    """Factory pour créer un DataLoader ASD."""
    dataset = COCODataset(
        img_dir=img_dir,
        ann_file=ann_file,
        img_size=img_size,
        augment=augment
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn,
        drop_last=True
    )

    return loader, dataset
