#!/usr/bin/env python3
"""Command-line entry point for converting a PLY mesh to a sampled NPZ."""

from __future__ import annotations

# Use this copy of the project without changing the Python environment.
import sys
from pathlib import Path as _Path

_ROOT = _Path(__file__).resolve().parents[1]
sys.path[:0] = [str(_ROOT / "src"), str(_ROOT / "third_party")]

import argparse
from pathlib import Path

import numpy as np

from preprocessing.mesh_sampling import convert_ply_to_npz


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Uniformly sample a triangular PLY surface into an NPZ point cloud."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input .ply mesh")
    parser.add_argument("--output", required=True, type=Path, help="Output .npz file")
    parser.add_argument(
        "--num-points",
        type=int,
        default=2048,
        help="Number of surface points to sample (default: 2048)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=7,
        help="Random seed for reproducible sampling (default: 7)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    point_cloud = convert_ply_to_npz(
        input_path=args.input,
        output_path=args.output,
        num_points=args.num_points,
        seed=args.seed,
    )
    extents = np.ptp(point_cloud.points, axis=0)
    print(f"Saved: {args.output.resolve()}")
    print(f"Points: {len(point_cloud.points)}")
    print(f"Extents: {extents.tolist()}")


if __name__ == "__main__":
    main()
