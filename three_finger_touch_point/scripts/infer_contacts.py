#!/usr/bin/env python3
"""Generate one or more contact maps with a configurable region-count limit."""

# Use this copy of the project without changing the Python environment.
import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "src"), str(_ROOT / "third_party")]

import argparse
import json
from pathlib import Path

import numpy as np

from contact_prior.candidates import generate_contact_candidates, validate_sampling_options
from contact_prior.point_cloud import prepare_point_cloud
from contact_regions import RegionConfig


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate contact candidates; each map is clustered independently."
    )
    parser.add_argument("--input", required=True, help="NPZ with points/obj_verts [2048,3]")
    parser.add_argument("--output", required=True, help="New or empty output directory for candidate NPZs and manifest.json")
    parser.add_argument("--num-candidates", type=int, default=1, help="Number of diffusion samples to keep (default: 1)")
    parser.add_argument("--action", default="use")
    parser.add_argument("--object-name", default="query")
    parser.add_argument("--config")
    parser.add_argument("--checkpoint")
    parser.add_argument("--memory-bank")
    parser.add_argument("--feature-weights")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=0, help="Base seed; candidate i uses seed+i, starting at i=0 (default: 0)")
    parser.add_argument("--no-center", action="store_true")
    parser.add_argument("--max-regions", type=int, default=5, help="Maximum regions per candidate, not a guaranteed count (default: 5)")
    parser.add_argument("--contact-threshold", type=float, default=0.5)
    parser.add_argument("--min-region-points", type=int, default=8)
    return parser.parse_args(argv)


def _first(data: np.lib.npyio.NpzFile, *names: str) -> np.ndarray | None:
    for name in names:
        if name in data:
            return data[name]
    return None


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    validate_sampling_options(num_candidates=args.num_candidates, seed=args.seed)
    if args.max_regions < 1 or args.min_region_points < 1:
        raise ValueError("max-regions and min-region-points must be positive")
    if args.steps < 1:
        raise ValueError("steps must be positive")
    if not 0.0 <= args.contact_threshold <= 1.0:
        raise ValueError("contact-threshold must be between 0 and 1")
    output = Path(args.output)
    if output.suffix.lower() == ".npz":
        raise ValueError("--output must be a directory, not a .npz file")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError("Output must be a new or empty directory; use a different run name")
    with np.load(args.input, allow_pickle=False) as data:
        points = _first(data, "points", "obj_verts")
        normals = _first(data, "normals", "obj_vn")
    if points is None:
        raise KeyError("Input NPZ must contain 'points' or 'obj_verts'")

    prepare_point_cloud(points, normals, center=not args.no_center)
    from contact_prior.model_loader import load_contact_model

    model = load_contact_model(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        memory_bank_path=args.memory_bank,
        feature_weights_path=args.feature_weights,
        device=args.device,
    )
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"input": str(Path(args.input).resolve()), "settings": vars(args),
                "num_candidates": args.num_candidates, "complete": False, "candidates": []}
    manifest_path = output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    for payload in generate_contact_candidates(
        model, points, normals,
        center=not args.no_center, action_text=args.action,
        object_name=args.object_name, guidance=args.guidance,
        steps=args.steps, seed=args.seed, num_candidates=args.num_candidates,
        region_config=RegionConfig(
            normalized_threshold=args.contact_threshold,
            max_regions=args.max_regions,
            min_region_points=args.min_region_points,
        ),
    ):
        candidate_id = int(payload["candidate_id"])
        candidate_seed = int(payload["seed"])
        filename = f"candidate_{candidate_id:02d}_seed_{candidate_seed}.npz"
        np.savez_compressed(output / filename, **payload)
        manifest["candidates"].append({
            "candidate_id": candidate_id, "seed": candidate_seed,
            "file": filename, "num_regions": int(payload["num_regions"]),
        })
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"saved={output / filename} num_regions={int(payload['num_regions'])}", flush=True)
    manifest["complete"] = True
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
