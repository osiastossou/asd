# ASD — Adaptive-Stage Detector

> Un détecteur d'objets hybride qui choisit dynamiquement entre one-stage et two-stage à l'inférence, région par région, en fonction de la complexité visuelle de la scène.

---

## Concept

Les détecteurs existants ont une architecture fixe : qu'une image soit simple ou complexe, le même calcul est effectué. ASD introduit un **Complexity Router** qui décide en temps réel quelle branche utiliser :

- **One-Stage (YOLO Head)** → zones simples, peu d'objets, grande taille
- **Two-Stage (RPN + RoI)** → zones denses, petits objets, occlusions

```
Image → Backbone (ResNet50 + FPN) → Complexity Router
                                          ↓              ↓
                                    One-Stage       Two-Stage
                                          ↓              ↓
                                       Fusion NMS unifiée
```

---

## Structure du projet

```
ASD/
├── configs/
│   └── asd_config.yaml          # Configuration générale
├── models/
│   ├── backbone.py              # ResNet50 + FPN
│   ├── router.py                # Complexity Router
│   ├── one_stage_head.py        # Tête YOLO one-stage
│   ├── two_stage_head.py        # Tête RPN + RoI two-stage
│   └── asd.py                   # Modèle complet ASD
├── utils/
│   ├── losses.py                # Loss function hybride
│   ├── metrics.py               # mAP, FPS, routing stats
│   ├── dataset.py               # Dataset COCO/custom
│   ├── nms.py                   # NMS unifié
│   └── visualize.py             # Visualisation des résultats
├── scripts/
│   ├── train.py                 # Entraînement
│   ├── evaluate.py              # Évaluation
│   └── inference.py             # Inférence
├── notebooks/
│   └── demo.ipynb               # Démonstration Kaggle
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/yourname/ASD.git
cd ASD
pip install -r requirements.txt
```

---

## Utilisation rapide

```python
from models.asd import AdaptiveStageDetector

model = AdaptiveStageDetector(num_classes=80)
model.load_weights("checkpoints/asd_coco.pth")

results = model.predict("image.jpg", speed_budget=30)  # 30ms max
results.show()
```

---

## Entraînement

```bash
# Sur COCO
python scripts/train.py --config configs/asd_config.yaml --data coco

# Sur dataset custom
python scripts/train.py --config configs/asd_config.yaml --data custom --img-dir ./data/images --ann ./data/annotations.json
```

---

## Résultats attendus

| Mode | FPS | mAP@50 |
|------|-----|--------|
| Full One-Stage | ~200 | 48.2 |
| Full Two-Stage | ~20  | 56.1 |
| **ASD Adaptive** | **~90** | **54.8** |

---

## Contribution

Projet de recherche — Port Autonome de Cotonou / Équipe Data.
