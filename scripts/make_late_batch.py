"""Write the most recent months of the synthetic data as a 'production batch' for the drift demo."""

from pathlib import Path

from mlp.config import Settings
from mlp.data import FEATURES, TIME_COL
from mlp.train import load_data

cfg = Settings()
late = load_data(cfg).query(f"{TIME_COL} >= 30")[FEATURES]
out = cfg.artifacts_dir / "late_batch.csv"
out.parent.mkdir(exist_ok=True)
late.to_csv(out, index=False)
print(f"wrote {len(late)} rows to {Path(out)}")
