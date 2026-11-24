"""Load a contact checkpoint with only project-local assets."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from contact_gen.cmtdiffusion.models.pointnet2_with_pcld_condition import (
    PointNet2CloudCondition,
)

from .config import load_config
from .diffusion import build_diffusion_schedule
from .paths import DefaultPaths, project_path


@dataclass
class LoadedContactModel:
    network: torch.nn.Module
    diffusion: dict
    device: torch.device
    prior_input: bool
    contact_mean: float
    contact_std: float
    prior_align: str
    prior_knn: int
    prior_temperature: float


def _load_checkpoint(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _resolve_device(requested: str | torch.device | None) -> torch.device:
    if requested is None or str(requested) == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type != "cuda":
        raise RuntimeError(
            "The bundled PointNet++ backend is CUDA-only. Use a CUDA-enabled PyTorch "
            "environment and pass device='cuda'."
        )
    return device


def _require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def load_contact_model(
    *,
    config_path: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    memory_bank_path: str | Path | None = None,
    feature_weights_path: str | Path | None = None,
    retrieval_k: int | None = None,
    device: str | torch.device | None = "auto",
) -> LoadedContactModel:
    defaults = DefaultPaths()
    checkpoint = project_path(checkpoint_path or defaults.checkpoint)
    memory_bank = project_path(memory_bank_path or defaults.memory_bank)
    feature_weights = project_path(feature_weights_path or defaults.feature_weights)
    for path, label in (
        (checkpoint, "Contact checkpoint"),
        (memory_bank, "Memory bank"),
        (feature_weights, "Retrieval PointNet weights"),
    ):
        _require_file(path, label)

    runtime_device = _resolve_device(device)
    config = load_config(config_path)
    pointnet_config = config["pointnet_config"]
    retrieval = pointnet_config["retrieval_condition"]
    retrieval["memory_bank_path"] = str(memory_bank)
    retrieval["pointnet_weights_path"] = str(feature_weights)
    if retrieval_k is not None:
        retrieval["k"] = int(retrieval_k)

    saved = _load_checkpoint(checkpoint)
    prior_input = int(saved.get("in_fea_dim", 1)) == 2
    pointnet_config["in_fea_dim"] = 2 if prior_input else 1
    use_clip_text = bool(saved.get("use_clip_text", False))
    retrieval["use_clip_text"] = use_clip_text
    if not use_clip_text:
        retrieval["lambda_geo"] = 1.0
        retrieval["lambda_task"] = 0.0

    network = PointNet2CloudCondition(pointnet_config).to(runtime_device)
    network.eval()

    state = dict(saved["model_state_dict"])
    if prior_input and saved.get("ema_state_dict"):
        state.update(saved["ema_state_dict"])
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    missing, unexpected = network.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            "Checkpoint architecture mismatch: "
            f"{len(missing)} missing and {len(unexpected)} unexpected keys"
        )

    diffusion = build_diffusion_schedule(config["diffusion_config"], runtime_device)
    return LoadedContactModel(
        network=network,
        diffusion=diffusion,
        device=runtime_device,
        prior_input=prior_input,
        contact_mean=float(saved.get("contact_mean", 0.0) or 0.0),
        contact_std=float(saved.get("contact_std", 1.0) or 1.0),
        prior_align=str(saved.get("prior_align", "pca")),
        prior_knn=int(saved.get("prior_knn", 3)),
        prior_temperature=float(saved.get("prior_temperature", 1.0)),
    )
