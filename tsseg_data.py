"""
Official 75-Dataset TSSB (Time-Series Segmentation Benchmark, Ermshaus, Schafer & Leser,
DAMI 2023) data downloader, SHA-256 manifest pinner, and strictly label-blind loader.

Source repository:
  https://github.com/ermshaua/time-series-segmentation-benchmark
Contains 75 real-world multi-regime human-activity, physiological, ECG, sensor, and
industrial time series with official window sizes and ground-truth change-point indices
(including 0-changepoint negative-control series).
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import concurrent.futures
import hashlib
import json
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "tssb_raw"
MANIFEST_PATH = DATA_DIR / "manifest_tssb75_sha256.json"
RAW_BASE_URL = "https://raw.githubusercontent.com/ermshaua/time-series-segmentation-benchmark/main/tssb/datasets"


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _download_bytes(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "BW-TSSEG-PRISM/1.0"})
    with urllib.request.urlopen(req, timeout=45) as resp:
        return resp.read()


def fetch_all_tssb75() -> Dict:
    """Download verbatim desc.txt + all 75 official .txt series and write SHA-256 manifest."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    desc_path = RAW_DIR / "desc.txt"
    if not desc_path.exists():
        desc_path.write_bytes(_download_bytes(f"{RAW_BASE_URL}/desc.txt"))
    desc_raw = desc_path.read_bytes()
    desc_lines = [ln.strip() for ln in desc_raw.decode("utf-8").splitlines() if ln.strip()]
    assert len(desc_lines) == 75, f"Expected 75 TSSB datasets, got {len(desc_lines)}"

    entries: List[Tuple[str, int, List[int]]] = []
    for ln in desc_lines:
        parts = [p.strip() for p in ln.split(",") if p.strip()]
        name = parts[0]
        ws = int(parts[1])
        cps = [int(x) for x in parts[2:]]
        entries.append((name, ws, cps))

    def _fetch_one(item: Tuple[str, int, List[int]]) -> Tuple[str, Dict]:
        name, ws, cps = item
        fp = RAW_DIR / f"{name}.txt"
        if not fp.exists():
            fp.write_bytes(_download_bytes(f"{RAW_BASE_URL}/{name}.txt"))
        raw = fp.read_bytes()
        arr = np.loadtxt(fp, dtype=np.float64)
        return name, {
            "file": f"tssb_raw/{name}.txt",
            "sha256": _sha256_bytes(raw),
            "bytes": len(raw),
            "length": int(len(arr)),
            "official_window_size": int(ws),
            "n_true_cps": int(len(cps)),
            "true_cps": cps,
        }

    datasets: Dict[str, Dict] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        for name, meta in ex.map(_fetch_one, entries):
            datasets[name] = meta

    total_pts = sum(v["length"] for v in datasets.values())
    total_cps = sum(v["n_true_cps"] for v in datasets.values())
    manifest = {
        "benchmark": "Official 75-Dataset TSSB Time-Series Segmentation Benchmark (Ermshaus, Schafer & Leser, DAMI 2023)",
        "source_url": RAW_BASE_URL,
        "desc_file": "tssb_raw/desc.txt",
        "desc_sha256": _sha256_bytes(desc_raw),
        "desc_bytes": len(desc_raw),
        "n_datasets": len(datasets),
        "total_points": int(total_pts),
        "total_true_cps": int(total_cps),
        "dataset_order": [e[0] for e in entries],
        "datasets": datasets,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[tsseg_data] Pinned {len(datasets)}/75 official TSSB datasets ({total_pts:,} points, {total_cps} true CPs) -> {MANIFEST_PATH}")
    return manifest


def load_manifest() -> Dict:
    if not MANIFEST_PATH.exists():
        return fetch_all_tssb75()
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def load_tssb_series_blind(name: str) -> Tuple[np.ndarray, int]:
    """Strictly label-blind loader: returns ONLY (1D float64 time series, official_window_size).
    NEVER returns ground-truth change points."""
    m = load_manifest()
    info = m["datasets"][name]
    fp = DATA_DIR / info["file"]
    ts = np.loadtxt(fp, dtype=np.float64)
    return np.ascontiguousarray(ts, dtype=np.float64), int(info["official_window_size"])


def load_tssb_ground_truth(name: str) -> List[int]:
    """Evaluation-only ground truth change-point indices (never passed to any detector)."""
    m = load_manifest()
    return list(m["datasets"][name]["true_cps"])


if __name__ == "__main__":
    fetch_all_tssb75()
