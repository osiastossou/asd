"""
train.py
--------
Script d'entraînement principal pour ASD.

Usage :
    python scripts/train.py --config configs/asd_config.yaml \
                            --data coco \
                            --img-dir /path/to/images \
                            --ann /path/to/annotations.json

Sur Kaggle :
    python scripts/train.py --config configs/asd_config.yaml \
                            --data coco \
                            --img-dir /kaggle/input/coco2017/train2017 \
                            --ann /kaggle/input/coco2017/annotations/instances_train2017.json
"""

import argparse
import os
import sys
import yaml
import torch
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from pathlib import Path
import logging
import json
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.asd import AdaptiveStageDetector, build_asd
from utils.losses import ASDLoss
from utils.metrics import MeanAveragePrecision, FPSBenchmark
from utils.dataset import get_dataloader


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger("ASD-Train")


def setup_optimizer(model, config):
    """Configure l'optimiseur avec des LR différenciés par composant."""
    # Groupes de paramètres avec LR différents
    backbone_params = list(model.backbone.parameters())
    router_params = list(model.router.parameters())
    head_params = (list(model.one_stage.parameters()) +
                   list(model.two_stage.parameters()))

    lr = config["training"]["optimizer"]["lr"]
    wd = config["training"]["optimizer"]["weight_decay"]

    param_groups = [
        {"params": backbone_params, "lr": lr * 0.1, "name": "backbone"},
        {"params": router_params,   "lr": lr * 2.0, "name": "router"},
        {"params": head_params,     "lr": lr,        "name": "heads"},
    ]

    optimizer_type = config["training"]["optimizer"]["type"]
    if optimizer_type == "AdamW":
        optimizer = optim.AdamW(param_groups, weight_decay=wd)
    elif optimizer_type == "SGD":
        optimizer = optim.SGD(param_groups, momentum=0.937, weight_decay=wd)
    else:
        raise ValueError(f"Optimiseur non supporté : {optimizer_type}")

    return optimizer


def setup_scheduler(optimizer, config):
    """Configure le scheduler de LR."""
    sched_config = config["training"]["scheduler"]
    sched_type = sched_config["type"]

    if sched_type == "CosineAnnealingLR":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=sched_config["T_max"],
            eta_min=sched_config["eta_min"]
        )
    elif sched_type == "OneCycleLR":
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=config["training"]["optimizer"]["lr"],
            epochs=config["training"]["epochs"],
            steps_per_epoch=1000  # À ajuster
        )
    else:
        scheduler = None

    return scheduler


class Trainer:
    """
    Classe principale d'entraînement pour ASD.
    Gère :
    - Le training loop avec AMP (mixed precision)
    - La validation avec mAP
    - Le checkpoint et logging
    - L'adaptation progressive du routage
    """

    def __init__(self, config_path, args):
        with open(config_path) as f:
            self.config = yaml.safe_load(f)

        self.args = args
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Device : {self.device}")

        # Créer le dossier de sortie
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.out_dir = Path(f"runs/asd_{timestamp}")
        self.out_dir.mkdir(parents=True, exist_ok=True)

        # Modèle
        self.model = build_asd(self.config).to(self.device)
        logger.info(f"Modèle ASD initialisé — {self._count_params():.1f}M paramètres")

        # Loss
        train_cfg = self.config["training"]
        self.criterion = ASDLoss(
            num_classes=self.config["model"]["num_classes"],
            lambda_det=train_cfg["loss"]["lambda_det"],
            lambda_routing=train_cfg["loss"]["lambda_routing"],
            lambda_efficiency=train_cfg["loss"]["lambda_efficiency"],
            alpha_warmup_epochs=train_cfg["loss"]["alpha_warmup_epochs"]
        )

        # Optimiseur & Scheduler
        self.optimizer = setup_optimizer(self.model, self.config)
        self.scheduler = setup_scheduler(self.optimizer, self.config)

        # Mixed Precision
        self.scaler = GradScaler()

        # Dataloaders
        self.train_loader, self.train_dataset = get_dataloader(
            img_dir=args.img_dir,
            ann_file=args.ann,
            img_size=self.config["model"]["img_size"],
            batch_size=train_cfg["batch_size"],
            num_workers=train_cfg["num_workers"],
            augment=True,
            shuffle=True
        )

        # Métriques
        self.map_metric = MeanAveragePrecision(
            num_classes=self.config["model"]["num_classes"]
        )

        # Historique
        self.history = {
            "train_loss": [], "val_map50": [], "val_map5095": [],
            "routing_ratio": [], "lr": []
        }

        self.best_map = 0.0

    def _count_params(self):
        return sum(p.numel() for p in self.model.parameters()) / 1e6

    def train_epoch(self, epoch):
        """Un epoch d'entraînement."""
        self.model.train()
        self.criterion.set_epoch(epoch)

        total_loss = 0.0
        routing_ratios = []
        n_batches = len(self.train_loader)

        for batch_idx, (images, targets) in enumerate(self.train_loader):
            images = images.to(self.device)
            targets = [{k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                        for k, v in t.items()} for t in targets]

            self.optimizer.zero_grad()

            # Mixed precision forward
            with autocast():
                output = self.model(images, targets)
                losses = self.criterion(output, targets)

            # Backward
            self.scaler.scale(losses["total"]).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += losses["total"].item()
            routing_ratios.append(output["routing"]["routing_ratio"])

            # Log tous les 50 batches
            if batch_idx % 50 == 0:
                ratio = output["routing"]["routing_ratio"]
                warmup_str = " [WARMUP]" if losses["warmup_active"] else ""
                logger.info(
                    f"Epoch {epoch+1} [{batch_idx}/{n_batches}] "
                    f"Loss: {losses['total'].item():.4f} "
                    f"OS: {losses['one_stage_det'].item():.3f} "
                    f"TS: {losses['two_stage_det'].item():.3f} "
                    f"Router: {losses['routing'].item():.3f} "
                    f"2S ratio: {ratio*100:.0f}%{warmup_str}"
                )

        avg_loss = total_loss / n_batches
        avg_ratio = sum(routing_ratios) / len(routing_ratios)

        return avg_loss, avg_ratio

    def validate(self):
        """Validation avec calcul du mAP."""
        self.model.eval()
        self.map_metric.reset()

        with torch.no_grad():
            for images, targets in self.train_loader:   # Utiliser val_loader en pratique
                images = images.to(self.device)
                predictions = self.model(images)
                self.map_metric.update(predictions, targets)
                break   # Quick validation sur 1 batch pour démo

        metrics = self.map_metric.compute()
        return metrics

    def save_checkpoint(self, epoch, metrics, is_best=False):
        """Sauvegarde un checkpoint."""
        checkpoint = {
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "metrics": metrics,
            "config": self.config,
            "router_threshold": self.model.router.threshold
        }

        path = self.out_dir / f"checkpoint_epoch{epoch+1}.pth"
        torch.save(checkpoint, path)

        if is_best:
            best_path = self.out_dir / "best.pth"
            torch.save(checkpoint, best_path)
            logger.info(f"Meilleur modèle sauvegardé : mAP@50={metrics['mAP@50']:.4f}")

    def train(self):
        """Boucle d'entraînement complète."""
        epochs = self.config["training"]["epochs"]
        logger.info(f"Début de l'entraînement pour {epochs} epochs")
        logger.info(f"Outputs : {self.out_dir}")

        for epoch in range(epochs):
            # Stratégie de LR pour le backbone :
            # Dégeler progressivement après 10 epochs
            if epoch == 0:
                self.model.freeze_backbone()
                logger.info("Backbone gelé pour les 10 premières epochs")
            elif epoch == 10:
                self.model.unfreeze_backbone()
                logger.info("Backbone dégelé")

            # Training
            train_loss, routing_ratio = self.train_epoch(epoch)

            # Scheduler
            if self.scheduler:
                self.scheduler.step()

            # Validation (tous les 5 epochs)
            if (epoch + 1) % 5 == 0 or epoch == epochs - 1:
                metrics = self.validate()
                map50 = metrics["mAP@50"]
                map5095 = metrics["mAP@50:95"]

                is_best = map50 > self.best_map
                if is_best:
                    self.best_map = map50

                self.save_checkpoint(epoch, metrics, is_best)

                logger.info(
                    f"Epoch {epoch+1}/{epochs} — "
                    f"Loss: {train_loss:.4f} | "
                    f"mAP@50: {map50:.4f} | "
                    f"mAP@50:95: {map5095:.4f} | "
                    f"2S ratio: {routing_ratio*100:.1f}% | "
                    f"LR: {self.optimizer.param_groups[2]['lr']:.6f}"
                )

                # Sauvegarder l'historique
                self.history["train_loss"].append(train_loss)
                self.history["val_map50"].append(map50)
                self.history["val_map5095"].append(map5095)
                self.history["routing_ratio"].append(routing_ratio)

        # Sauvegarder l'historique final
        with open(self.out_dir / "history.json", "w") as f:
            json.dump(self.history, f, indent=2)

        # Benchmark final
        logger.info("Benchmark de vitesse final...")
        benchmark = FPSBenchmark(self.model, device=str(self.device))
        fps_results = benchmark.benchmark()
        logger.info(f"FPS — One-Stage: {fps_results['one_stage_fps']} | "
                    f"Two-Stage: {fps_results['two_stage_fps']} | "
                    f"Adaptatif: {fps_results['adaptive_fps']}")

        logger.info(f"Entraînement terminé. Meilleur mAP@50 : {self.best_map:.4f}")
        return self.history


def main():
    parser = argparse.ArgumentParser(description="ASD Training")
    parser.add_argument("--config", default="configs/asd_config.yaml")
    parser.add_argument("--data", default="coco", choices=["coco", "custom"])
    parser.add_argument("--img-dir", default="/kaggle/input/coco2017/train2017")
    parser.add_argument("--ann", default="/kaggle/input/coco2017/annotations/instances_train2017.json")
    parser.add_argument("--resume", default=None, help="Chemin vers un checkpoint")
    args = parser.parse_args()

    trainer = Trainer(args.config, args)

    # Reprendre depuis un checkpoint
    if args.resume:
        checkpoint = torch.load(args.resume)
        trainer.model.load_state_dict(checkpoint["model_state"])
        trainer.optimizer.load_state_dict(checkpoint["optimizer_state"])
        logger.info(f"Reprise depuis epoch {checkpoint['epoch']}")

    trainer.train()


if __name__ == "__main__":
    main()
