from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import psutil
import yaml


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    root = Path(__file__).resolve().parents[2]
    path = Path(config_path) if config_path else root / "configs" / "default.yaml"
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["_project_root"] = str(root)
    cfg["_config_path"] = str(path)
    return cfg


def resolve_path(cfg: dict[str, Any], rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    return Path(cfg["_project_root"]) / p


def hash_dict(data: dict[str, Any]) -> str:
    canonical = json.dumps(data, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()[:16]


def hash_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def get_code_version(project_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(project_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except Exception:
        # Hash src/*.py mtimes/sizes as fallback version fingerprint
        h = hashlib.sha256()
        src_dir = project_root / "src"
        if src_dir.exists():
            for p in sorted(src_dir.rglob("*.py")):
                h.update(p.read_bytes())
        return f"src-{h.hexdigest()[:12]}"


def get_hardware_info() -> dict[str, Any]:
    mem = psutil.virtual_memory()
    return {
        "os": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
        "total_ram_gb": round(mem.total / (1024**3), 2),
    }


@dataclass
class StageBenchmark:
    stage_name: str
    elapsed_seconds: float
    rss_before_mb: float
    rss_after_mb: float
    peak_rss_mb: float
    rows_processed: int = 0
    notes: str = ""


@dataclass
class PerformanceTracker:
    hardware: dict[str, Any] = field(default_factory=get_hardware_info)
    stages: list[StageBenchmark] = field(default_factory=list)
    _process: psutil.Process = field(default_factory=lambda: psutil.Process(os.getpid()), repr=False)

    def current_rss_mb(self) -> float:
        return self._process.memory_info().rss / (1024**2)

    def peak_rss_mb(self) -> float:
        # On macOS ru_maxrss is in bytes; on Linux it is in kilobytes
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if platform.system() == "Darwin":
            return usage / (1024**2)
        return usage / 1024.0

    def record(
        self,
        stage_name: str,
        t_start: float,
        rss_before_mb: float,
        rows_processed: int = 0,
        notes: str = "",
    ) -> StageBenchmark:
        bm = StageBenchmark(
            stage_name=stage_name,
            elapsed_seconds=round(time.perf_counter() - t_start, 4),
            rss_before_mb=round(rss_before_mb, 2),
            rss_after_mb=round(self.current_rss_mb(), 2),
            peak_rss_mb=round(self.peak_rss_mb(), 2),
            rows_processed=int(rows_processed),
            notes=notes,
        )
        self.stages.append(bm)
        return bm

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware": self.hardware,
            "overall_peak_rss_mb": round(self.peak_rss_mb(), 2),
            "stages": [
                {
                    "stage_name": s.stage_name,
                    "elapsed_seconds": s.elapsed_seconds,
                    "rss_before_mb": s.rss_before_mb,
                    "rss_after_mb": s.rss_after_mb,
                    "peak_rss_mb": s.peak_rss_mb,
                    "rows_processed": s.rows_processed,
                    "throughput_rows_per_sec": (
                        round(s.rows_processed / s.elapsed_seconds, 1)
                        if s.elapsed_seconds > 0 and s.rows_processed > 0
                        else None
                    ),
                    "notes": s.notes,
                }
                for s in self.stages
            ],
        }
