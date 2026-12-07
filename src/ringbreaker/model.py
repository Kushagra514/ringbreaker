"""Model bundle: LightGBM booster + the metadata needed to feed it at serving time.

One place defines how a feature dict becomes a model row (column order, payment-format
vocabulary, missing values), so the API, the Kafka worker and the benchmark cannot disagree.
"""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np


class ModelBundle:
    def __init__(self, model_dir: str | Path, name: str = "B2_lgbm_graph"):
        model_dir = Path(model_dir)
        self.name = name
        self.booster = lgb.Booster(model_file=str(model_dir / f"{name}.txt"))
        meta = json.loads((model_dir / f"{name}.meta.json").read_text())
        self.features: list[str] = meta["features"]
        self.threshold: float = meta["threshold"]
        self._fmt = {v: float(i) for i, v in enumerate(meta["fmt_vocab"])}
        self._fmt_unknown = float(len(meta["fmt_vocab"]))

    def vector(self, feats: dict) -> np.ndarray:
        row = np.empty(len(self.features), dtype=np.float32)
        for i, name in enumerate(self.features):
            v = feats[name]
            if name == "fmt":
                v = self._fmt.get(v, self._fmt_unknown)
            row[i] = np.nan if v is None else v
        return row

    def predict(self, feats: list[dict]) -> np.ndarray:
        return self.booster.predict(np.stack([self.vector(f) for f in feats]))
