"""
visdrone_to_coco.py
-------------------
Convertit le dataset VisDrone au format COCO JSON
compatible avec le DataLoader ASD.

Structure VisDrone attendue :
    VisDrone/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── annotations/
        ├── train/   (fichiers .txt)
        ├── val/
        └── test/

Usage :
    python utils/visdrone_to_coco.py \
        --visdrone-dir /path/to/VisDrone \
        --output-dir /path/to/VisDrone/coco_annotations
"""

import os
import json
import argparse
from pathlib import Path
from PIL import Image
from tqdm import tqdm

# Classes VisDrone (0-indexed)
VISDRONE_CLASSES = [
    "pedestrian",       # 1
    "people",           # 2
    "bicycle",          # 3
    "car",              # 4
    "van",              # 5
    "truck",            # 6
    "tricycle",         # 7
    "awning-tricycle",  # 8
    "bus",              # 9
    "motor",            # 10
]

# VisDrone ignore classes 0 (ignored) et 11 (others)
IGNORED_CLASSES = {0, 11}


def parse_visdrone_annotation(ann_path):
    """
    Parse un fichier annotation VisDrone.
    Format : x, y, w, h, score, category, truncation, occlusion
    """
    boxes = []
    with open(ann_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 6:
                continue

            x, y, w, h = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
            category = int(parts[5])

            # Ignorer les classes non pertinentes
            if category in IGNORED_CLASSES:
                continue
            # Ignorer les boîtes nulles
            if w <= 0 or h <= 0:
                continue

            boxes.append({
                "bbox_xywh": [x, y, w, h],
                "category": category - 1,  # 1-indexed → 0-indexed
            })

    return boxes


def convert_split(visdrone_dir, split, output_dir):
    """
    Convertit un split (train/val/test) de VisDrone en COCO JSON.
    """
    img_dir = Path(visdrone_dir) / "images" / split
    ann_dir = Path(visdrone_dir) / "annotations" / split

    if not img_dir.exists():
        # Certaines versions ont une structure différente
        img_dir = Path(visdrone_dir) / split / "images"
        ann_dir = Path(visdrone_dir) / split / "annotations"

    if not img_dir.exists():
        print(f"  ⚠️  Dossier introuvable : {img_dir}")
        return None

    images = []
    annotations = []
    ann_id = 1

    img_files = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
    print(f"  {split}: {len(img_files)} images trouvées")

    for img_id, img_path in enumerate(tqdm(img_files, desc=f"  Conversion {split}")):
        # Dimensions image
        try:
            with Image.open(img_path) as img:
                w_img, h_img = img.size
        except Exception:
            continue

        images.append({
            "id": img_id,
            "file_name": img_path.name,
            "width": w_img,
            "height": h_img
        })

        # Annotation correspondante
        ann_path = ann_dir / (img_path.stem + ".txt")
        if not ann_path.exists():
            continue

        boxes = parse_visdrone_annotation(ann_path)

        for box in boxes:
            x, y, w, h = box["bbox_xywh"]

            # Clip aux dimensions de l'image
            x = max(0, min(x, w_img - 1))
            y = max(0, min(y, h_img - 1))
            w = min(w, w_img - x)
            h = min(h, h_img - y)

            if w <= 2 or h <= 2:
                continue

            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": box["category"],
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0
            })
            ann_id += 1

    categories = [
        {"id": i, "name": name, "supercategory": "object"}
        for i, name in enumerate(VISDRONE_CLASSES)
    ]

    coco_dict = {
        "images": images,
        "annotations": annotations,
        "categories": categories
    }

    output_path = Path(output_dir) / f"instances_{split}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(coco_dict, f)

    print(f"  ✅ {split}: {len(images)} images, {len(annotations)} annotations → {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--visdrone-dir", required=True,
                        help="Racine du dataset VisDrone")
    parser.add_argument("--output-dir", required=True,
                        help="Dossier de sortie pour les JSON COCO")
    parser.add_argument("--splits", nargs="+", default=["train", "val"],
                        help="Splits à convertir")
    args = parser.parse_args()

    print("Conversion VisDrone → COCO")
    print(f"  Source : {args.visdrone_dir}")
    print(f"  Output : {args.output_dir}")

    for split in args.splits:
        print(f"\nTraitement du split '{split}'...")
        convert_split(args.visdrone_dir, split, args.output_dir)

    print("\nConversion terminée !")
    print("\nPour lancer l'entraînement :")
    print(f"  python scripts/train.py \\")
    print(f"    --img-dir {args.visdrone_dir}/images/train \\")
    print(f"    --ann {args.output_dir}/instances_train.json")


if __name__ == "__main__":
    main()
