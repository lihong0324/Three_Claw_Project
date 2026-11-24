"""Project-relative paths; no machine-specific absolute paths live here."""

from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


@dataclass(frozen=True)
class DefaultPaths:
    config: Path = PROJECT_ROOT / "configs" / "contact_model.json"
    checkpoint: Path = PROJECT_ROOT / "assets" / "checkpoints" / "contact_prior_k3.pkl"
    memory_bank: Path = PROJECT_ROOT / "assets" / "memory_banks" / "memory_bank_train.pt"
    feature_weights: Path = (
        PROJECT_ROOT / "assets" / "checkpoints" / "pointnet2_ssg_wo_normals.pth"
    )
