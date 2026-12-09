from __future__ import annotations

import os
from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# Configuration for Option A: Corporate Recruiting
WEIGHTS = {
    "Participation_Score": 0.30,
    "Fluency_Score": 0.25,
    "Vocal_Delivery_Score": 0.20,
    "Etiquette_Score": 0.25,
}

MODULE_DIR = Path(__file__).resolve().parent
DEFAULT_ELASTICNET_PATH = MODULE_DIR / "models" / "audio_multitask_elasticnet.joblib"
LEGACY_TORCH_MODEL_PATH = MODULE_DIR / "models" / "audio_evaluator_torch.pt"
LEGACY_SCALER_PATH = MODULE_DIR / "models" / "audio_preprocessor.joblib"


class AudioMultiTaskNet(nn.Module):
    def __init__(self, in_features: int, num_targets: int = 4, dropout_rate: float = 0.20):
        super().__init__()
        self.shared_trunk = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.75),
        )
        self.head_participation = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.head_fluency = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.head_vocal = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.head_etiquette = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.shared_trunk(x)
        p = self.head_participation(feat)
        f = self.head_fluency(feat)
        v = self.head_vocal(feat)
        e = self.head_etiquette(feat)
        return torch.cat([p, f, v, e], dim=1)


class AudioModelEvaluator:
    """Singleton model evaluator for instant inference and candidate ranking.
    Uses Multi-Task Elastic Net (MultiTaskElasticNetCV) with convex L21 group sparsity
    regularization, perfectly calibrated for GD evaluation dimensions.
    """

    def __init__(
        self,
        model_path: Path = DEFAULT_ELASTICNET_PATH,
        scaler_path: Path | None = None,
    ):
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path) if scaler_path else None
        self.model: Any = None
        self.imputer: Any = None
        self.scaler: Any = None
        self.feature_cols: list[str] = []
        self.target_cols: list[str] = []
        self.model_type: str = "MultiTaskElasticNetCV"
        self._load_artifacts()

    def _load_artifacts(self) -> None:
        if self.model_path.suffix == ".joblib" and self.model_path.exists():
            # Load self-contained MultiTaskElasticNetCV bundle
            bundle = joblib.load(self.model_path)
            self.model = bundle["model"]
            self.imputer = bundle["imputer"]
            self.scaler = bundle["scaler"]
            self.feature_cols = bundle["feature_cols"]
            self.target_cols = bundle["target_cols"]
            self.model_type = "MultiTaskElasticNetCV"
        elif LEGACY_TORCH_MODEL_PATH.exists() and (self.scaler_path or LEGACY_SCALER_PATH).exists():
            # Graceful legacy fallback to PyTorch
            s_path = self.scaler_path or LEGACY_SCALER_PATH
            scaler_bundle = joblib.load(s_path)
            self.imputer = scaler_bundle["imputer"]
            self.scaler = scaler_bundle["scaler"]
            self.feature_cols = scaler_bundle["feature_cols"]

            model_bundle = torch.load(LEGACY_TORCH_MODEL_PATH, map_location="cpu")
            self.target_cols = model_bundle.get(
                "target_cols",
                ["Participation_Score", "Fluency_Score", "Vocal_Delivery_Score", "Etiquette_Score"],
            )
            self.model = AudioMultiTaskNet(in_features=len(self.feature_cols))
            self.model.load_state_dict(model_bundle["model_state_dict"])
            self.model.eval()
            self.model_type = "PyTorch_DNN"
        else:
            raise FileNotFoundError(
                f"Evaluation model bundle not found! Expected:\n  {self.model_path}"
            )

    def predict_scores(self, participants: list[dict[str, Any]]) -> np.ndarray:
        """Runs model inference and returns clipped [1.0, 10.0] scores (N x 4)."""
        if not participants:
            return np.empty((0, 4))

        df_input = pd.DataFrame(participants)

        # Ensure all expected feature columns exist (fill missing with NaN for imputer)
        for col in self.feature_cols:
            if col not in df_input.columns:
                df_input[col] = np.nan

        X_raw = df_input[self.feature_cols].copy()

        # Impute and standardize
        X_imp = self.imputer.transform(X_raw)
        X_scaled = self.scaler.transform(X_imp)

        if self.model_type == "MultiTaskElasticNetCV" and hasattr(self.model, "predict"):
            raw_preds = self.model.predict(X_scaled)
        else:
            with torch.no_grad():
                x_tensor = torch.tensor(X_scaled, dtype=torch.float32)
                raw_preds = self.model(x_tensor).numpy()

        # Bound scores to valid [1.00, 10.00] range and round to 2 decimals
        clipped_preds = np.clip(raw_preds, 1.0, 10.0)
        return np.round(clipped_preds, 2)

    @staticmethod
    def get_tier(score: float) -> str:
        if score < 8.2:
            return "Developing (<8.2)"
        elif score < 9.3:
            return "Proficient (8.2-9.3)"
        else:
            return "Exemplary (>=9.3)"

    @staticmethod
    def generate_feedback(p_score: float, f_score: float, v_score: float, e_score: float) -> str:
        scores = {
            "Participation": p_score,
            "Fluency": f_score,
            "Vocal Delivery": v_score,
            "Etiquette": e_score,
        }
        best_dim = max(scores, key=scores.get)
        lowest_dim = min(scores, key=scores.get)

        if scores[lowest_dim] >= 9.0:
            return f"🌟 Outstanding all-round communicator with strong {best_dim.lower()}."
        elif scores[lowest_dim] >= 8.2:
            return f"👍 Solid performance; strongest in {best_dim.lower()}, minor polish needed in {lowest_dim.lower()}."
        else:
            return f"⚠️ Needs improvement in {lowest_dim.lower()}; demonstrates good {best_dim.lower()}."

    def evaluate_and_rank(self, participants: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Evaluates all participants, appends the 4 predicted scores, computes Option A
        weighted composite score, and assigns ordinal rankings.
        """
        if not participants:
            return []

        preds = self.predict_scores(participants)
        evaluated: list[dict[str, Any]] = []

        for idx, p in enumerate(participants):
            p_copy = dict(p)
            part_score = float(preds[idx, 0])
            flue_score = float(preds[idx, 1])
            vocal_score = float(preds[idx, 2])
            etiq_score = float(preds[idx, 3])

            # Corporate Recruiting Weighted Composite Score (Option A)
            composite = (
                WEIGHTS["Participation_Score"] * part_score
                + WEIGHTS["Fluency_Score"] * flue_score
                + WEIGHTS["Vocal_Delivery_Score"] * vocal_score
                + WEIGHTS["Etiquette_Score"] * etiq_score
            )
            composite = round(composite, 2)

            p_copy["Participation_Score"] = part_score
            p_copy["Fluency_Score"] = flue_score
            p_copy["Vocal_Delivery_Score"] = vocal_score
            p_copy["Etiquette_Score"] = etiq_score
            p_copy["Composite_Score"] = composite

            p_copy["Participation_Tier"] = self.get_tier(part_score)
            p_copy["Fluency_Tier"] = self.get_tier(flue_score)
            p_copy["Vocal_Delivery_Tier"] = self.get_tier(vocal_score)
            p_copy["Etiquette_Tier"] = self.get_tier(etiq_score)
            p_copy["Overall_Tier"] = self.get_tier(composite)

            p_copy["Evaluator_Feedback"] = self.generate_feedback(
                part_score, flue_score, vocal_score, etiq_score
            )
            evaluated.append(p_copy)

        # Sort descending by Composite Score
        evaluated.sort(key=lambda x: x["Composite_Score"], reverse=True)

        # Assign ranks with medal indicators
        for rank_idx, p in enumerate(evaluated, start=1):
            p["Rank"] = rank_idx
            if rank_idx == 1:
                p["Rank_Badge"] = "🥇 1st"
            elif rank_idx == 2:
                p["Rank_Badge"] = "🥈 2nd"
            elif rank_idx == 3:
                p["Rank_Badge"] = "🥉 3rd"
            else:
                p["Rank_Badge"] = f"#{rank_idx}"

        return evaluated


# Singleton instance
_evaluator_instance: AudioModelEvaluator | None = None


def get_evaluator() -> AudioModelEvaluator:
    global _evaluator_instance
    if _evaluator_instance is None:
        _evaluator_instance = AudioModelEvaluator()
    return _evaluator_instance


def evaluate_and_rank_participants(participants: list[dict[str, Any]]) -> list[dict[str, Any]]:
    evaluator = get_evaluator()
    return evaluator.evaluate_and_rank(participants)
