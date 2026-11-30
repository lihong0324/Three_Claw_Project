"""Download the Isaac Sim 6.0 object assets the scene configs use (isaac://...) from NVIDIA's public asset
server, with every USD / texture / MDL file they reference, into a local asset root.

    pip install -e "scan2cad[assets]"            # usd-core, to read USD references (scan2cad env)
    python scan2cad/scripts/fetch_assets.py      # -> scan2cad/.asset_cache/Assets/Isaac/6.0

That folder is the default ISAAC_ASSET_ROOTS (common/paths.py); set it in .env only to use another folder.
Files already present are kept.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import unquote, urljoin
from urllib.request import urlopen

import os
os.environ.setdefault("PXR_USDC_EMIT_DEPRECATION_WARNINGS", "0")
from pxr import Sdf  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
BASE = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/"
PREFIX = "Assets/Isaac/6.0/"


def mdl_dependencies(source):
    """Package-relative modules imported by an MDL file (standard / Isaac-bundled modules are skipped)."""
    source = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.S)
    modules = set(re.findall(r"\busing\s+([.\w:]+)\s+import\s+", source))
    for statement in re.findall(r"\bimport\s+([^;]+);", source):
        for name in statement.split(","):
            name = name.strip()
            if "::" in name:
                modules.add(name.rsplit("::", 1)[0])
    return ["/".join(m.split("::")) + ".mdl" for m in sorted(modules) if not m.startswith("::")]


def fetch(key, root, done, stats):
    if key in done:
        return
    done.add(key)
    path = (root / key).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"asset path escapes the cache: {key}")
    if path.exists():
        stats["kept"] += 1
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(3):
            try:
                data = urlopen(BASE + key, timeout=60).read()
                tmp = path.with_name(path.name + ".partial")
                tmp.write_bytes(data)
                tmp.replace(path)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)
        stats["downloaded"] += 1
        stats["bytes"] += path.stat().st_size
    refs = []
    if path.suffix.lower() in (".usd", ".usda", ".usdc"):
        layer = Sdf.Layer.FindOrOpen(str(path))
        if not layer:
            raise ValueError(f"cannot parse USD: {path}")
        refs = re.findall(r"@([^@\n]*)@", layer.ExportToString())
    elif path.suffix.lower() == ".mdl":
        refs = mdl_dependencies(path.read_text(errors="ignore"))
    for ref in sorted(set(refs)):
        if not ref or ("/" not in ref and ref.endswith(".mdl") and path.suffix != ".mdl"):
            continue  # OmniPBR / OmniSurface ship with Isaac Sim
        url = urljoin(BASE + key, ref)
        if not url.startswith(BASE):
            raise ValueError(f"unexpected external dependency: {url}")
        fetch(unquote(url[len(BASE):]), root, done, stats)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", nargs="*", type=Path, help="scene configs (default: configs/scenes/*.json)")
    ap.add_argument("--root", type=Path, default=HERE / ".asset_cache", help="writes <root>/Assets/Isaac/6.0/...")
    a = ap.parse_args()
    scenes = a.scenes or sorted((HERE / "configs/scenes").glob("*.json"))
    wanted = set()
    for s in scenes:
        wanted |= set(re.findall(r'"isaac://([^"]+)"', s.read_text()))
    done, stats = set(), {"downloaded": 0, "kept": 0, "bytes": 0}
    for rel in sorted(wanted):
        print(f"[assets] {rel}", flush=True)
        fetch(PREFIX + rel, a.root, done, stats)
    out = (a.root / PREFIX).resolve()
    print(json.dumps({**stats, "assets": len(wanted), "files": len(done), "asset_root": str(out)}, indent=1))
    if out != (HERE / ".asset_cache" / PREFIX).resolve():
        print(f"\nAdd to .env:  ISAAC_ASSET_ROOTS={out}", file=sys.stderr)


if __name__ == "__main__":
    main()
