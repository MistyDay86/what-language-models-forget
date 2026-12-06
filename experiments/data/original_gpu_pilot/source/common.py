from __future__ import annotations
import csv
import hashlib
import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        writer.writerows(rows)


def stable_rng(seed, *parts):
    # Arm/order independent streams; never use Python's randomized hash().
    h = canonical_hash([int(seed), *map(str, parts)])
    return np.random.default_rng(int(h[:16], 16))


def environment():
    result = {"python": platform.python_version(), "platform": platform.platform(),
              "numpy": np.__version__, "utc": datetime.now(timezone.utc).isoformat()}
    try:
        import torch
        result.update(torch=torch.__version__, cuda=torch.version.cuda,
                      gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        result["torch"] = None
    return result


def run_directory(root, stage, config, resume=True):
    root = Path(root)
    protocol = json.loads((root / "config/protocol.json").read_text())
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in sorted((root / "autophagy").glob("*.py"))}
    digest = canonical_hash({"protocol": protocol, "config": config, "source": source_hashes})
    path = root / "runs" / stage / digest[:16]
    path.mkdir(parents=True, exist_ok=True)
    manifest_path = path / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if old["run_hash"] != digest:
            raise RuntimeError("Hash collision or modified manifest: create a new run.")
        if not resume:
            raise RuntimeError("Run already exists. Enable resume or change the configuration.")
    else:
        atomic_json(manifest_path, {"stage": stage, "run_hash": digest,
                    "protocol_hash": canonical_hash(protocol), "config": config,
                    "source_hashes": source_hashes, "environment": environment(), "status": "CREATED"})
    return path


def complete_run(path, summary):
    path = Path(path)
    atomic_json(path / "summary.json", summary)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["status"] = "COMPLETE"
    atomic_json(path / "manifest.json", manifest)


def publish_summary(root, stage, path, summary):
    root = Path(root)
    target = root / "RESULTS_FOR_CHAT.json"
    old = json.loads(target.read_text()) if target.exists() else {}
    old[stage] = {"run_directory": str(path), **summary}
    atomic_json(target, old)
    print(json.dumps({"stage": stage, "path": str(path), **summary}, indent=2))
