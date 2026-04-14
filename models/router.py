"""
router.py
---------
Complexity Router — Le coeur de l'innovation ASD.

Analyse les features extraites par le backbone et décide,
région par région, quelle branche utiliser :
  - Score < threshold → One-Stage (rapide)
  - Score >= threshold → Two-Stage (précis)

Le router est entraîné conjointement avec le reste du modèle
via une loss qui récompense les bonnes décisions de routage
tout en pénalisant l'usage excessif du two-stage.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ComplexityEstimator(nn.Module):
    """
    Estime la complexité visuelle globale d'une image.
    Utilisé pour le routage au niveau image.
    """

    def __init__(self, in_channels=2048, hidden_dim=256, pool_size=4):
        super().__init__()

        self.pool = nn.AdaptiveAvgPool2d(pool_size)
        flat_dim = in_channels * pool_size * pool_size

        self.estimator = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, c5_features):
        """
        Args:
            c5_features: (B, 2048, H/32, W/32)
        Returns:
            scores: (B, 1) — complexité entre 0 (simple) et 1 (complexe)
        """
        pooled = self.pool(c5_features)
        scores = self.estimator(pooled)
        return scores


class RegionComplexityEstimator(nn.Module):
    """
    Estime la complexité au niveau région (patch de la feature map).
    Utilisé pour le routage fin région par région.
    """

    def __init__(self, in_channels=256, hidden_dim=128):
        super().__init__()

        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim // 2, 1, kernel_size=1),
            nn.Sigmoid()
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, fpn_feature):
        """
        Args:
            fpn_feature: (B, C, H, W) — feature map d'un niveau FPN
        Returns:
            region_scores: (B, 1, H, W) — score par position spatiale
        """
        return self.conv_layers(fpn_feature)


class ContextAwareRouter(nn.Module):
    """
    Router avec mémoire temporelle pour les vidéos.
    Prend en compte les frames précédentes pour anticiper la complexité.
    """

    def __init__(self, in_channels=256, hidden_dim=128):
        super().__init__()

        self.region_estimator = RegionComplexityEstimator(in_channels, hidden_dim)

        # GRU pour la mémoire temporelle
        self.temporal_gru = nn.GRUCell(
            input_size=hidden_dim,
            hidden_size=hidden_dim
        )

        self.temporal_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, hidden_dim)
        )

        self.output_proj = nn.Linear(hidden_dim, 1)
        self.hidden_state = None

    def reset_temporal_state(self):
        self.hidden_state = None

    def forward(self, fpn_feature):
        """
        Args:
            fpn_feature: (B, C, H, W)
        Returns:
            scores: (B, 1, H, W)
        """
        region_scores = self.region_estimator(fpn_feature)

        # Mise à jour temporelle
        temporal_input = self.temporal_proj(fpn_feature)
        B = fpn_feature.shape[0]

        if self.hidden_state is None or self.hidden_state.shape[0] != B:
            self.hidden_state = torch.zeros(
                B, temporal_input.shape[-1],
                device=fpn_feature.device
            )

        self.hidden_state = self.temporal_gru(temporal_input, self.hidden_state)
        temporal_correction = torch.sigmoid(
            self.output_proj(self.hidden_state)
        ).view(B, 1, 1, 1)

        # Fusion score régional + contexte temporel
        final_scores = 0.7 * region_scores + 0.3 * temporal_correction
        return final_scores


class ComplexityRouter(nn.Module):
    """
    Router principal du modèle ASD.

    Combine :
    - Estimation globale de complexité (niveau image)
    - Estimation locale (niveau région par niveau FPN)
    - Décision de routage avec threshold adaptatif
    """

    def __init__(self, backbone_channels=2048, fpn_channels=256,
                 hidden_dim=256, threshold=0.5,
                 use_temporal=False):
        super().__init__()

        self.threshold = threshold
        self.use_temporal = use_temporal

        # Estimateur global (niveau image)
        self.global_estimator = ComplexityEstimator(
            in_channels=backbone_channels,
            hidden_dim=hidden_dim
        )

        # Estimateurs locaux (un par niveau FPN)
        if use_temporal:
            self.local_estimators = nn.ModuleList([
                ContextAwareRouter(fpn_channels, hidden_dim // 2)
                for _ in range(3)   # P3, P4, P5
            ])
        else:
            self.local_estimators = nn.ModuleList([
                RegionComplexityEstimator(fpn_channels, hidden_dim // 2)
                for _ in range(3)
            ])

        # Fusion global + local
        self.fusion = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, features_raw, fpn_features):
        """
        Args:
            features_raw: dict {"c2","c3","c4","c5"} du backbone
            fpn_features: list [P3, P4, P5, ...]
        Returns:
            routing_decision: dict avec scores et décisions
        """
        # Score global (niveau image)
        global_score = self.global_estimator(features_raw["c5"])   # (B, 1)

        # Scores locaux par niveau FPN
        local_scores = []
        for i, estimator in enumerate(self.local_estimators):
            if i < len(fpn_features):
                score = estimator(fpn_features[i])   # (B, 1, H, W)
                # Agrégation spatiale pour fusion
                score_agg = score.mean(dim=[2, 3])   # (B, 1)
                local_scores.append(score_agg)

        # Fusion des scores locaux
        local_score_mean = torch.stack(local_scores, dim=1).mean(dim=1)  # (B, 1)

        # Fusion global + local
        fusion_input = torch.cat([global_score, local_score_mean], dim=1)  # (B, 2)
        final_score = self.fusion(fusion_input)   # (B, 1)

        # Décision binaire
        use_two_stage = (final_score >= self.threshold).float()

        return {
            "global_score": global_score,
            "local_scores": local_scores,
            "final_score": final_score,
            "use_two_stage": use_two_stage,   # (B, 1) — 1 = two-stage, 0 = one-stage
            "routing_ratio": use_two_stage.mean().item()
        }

    def get_routing_stats(self, routing_decision):
        """Retourne des stats lisibles sur la décision de routage."""
        ratio = routing_decision["routing_ratio"]
        return {
            "two_stage_ratio": f"{ratio * 100:.1f}%",
            "one_stage_ratio": f"{(1 - ratio) * 100:.1f}%",
            "mean_score": routing_decision["final_score"].mean().item()
        }


if __name__ == "__main__":
    # Test du router
    B = 4

    # Simuler les sorties du backbone
    features_raw = {
        "c2": torch.randn(B, 256, 160, 160),
        "c3": torch.randn(B, 512, 80, 80),
        "c4": torch.randn(B, 1024, 40, 40),
        "c5": torch.randn(B, 2048, 20, 20),
    }
    fpn_features = [
        torch.randn(B, 256, 80, 80),   # P3
        torch.randn(B, 256, 40, 40),   # P4
        torch.randn(B, 256, 20, 20),   # P5
    ]

    router = ComplexityRouter()
    decision = router(features_raw, fpn_features)

    print("Router output:")
    print(f"  Global score:   {decision['global_score'].squeeze().tolist()}")
    print(f"  Final score:    {decision['final_score'].squeeze().tolist()}")
    print(f"  Use two-stage:  {decision['use_two_stage'].squeeze().tolist()}")
    stats = router.get_routing_stats(decision)
    print(f"  Stats: {stats}")
