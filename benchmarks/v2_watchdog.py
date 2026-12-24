#!/usr/bin/env python3
"""Cooperative hardware watchdog for unattended RTX 5090 / WSL2 v2.0.0 runs (zero ML imports).

Polls every `--interval` seconds (default 30s) for:
- GPU temperature (`temperature.gpu` parsed as float, e.g. `34.40`, breach > `87.0°C`)
- WSL2 SwapUsed (`/proc/meminfo`, breach > `0.50 GiB`)
- Disk free on `/` and `/mnt/c` (breach `min < 25.0 GiB`)
- `/dev/shm` used (breach > `2.0 GiB`)

On breach, atomically writes `<work_dir>/PAUSE_REQUESTED.json`; runners check `check_pause_requested()`
between arms/steps and exit cleanly with code `75`.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

PAUSE_EXIT_CODE = 75


def _parse_nvsmi_float(val: str) -> float:
    s = val.strip()
    if not s or "N/A" in s.upper():
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def poll_hardware_health(
    *,
    max_temp_c: float = 87.0,
    max_swap_gib: float = 1.0,
    min_disk_gib: float = 25.0,
    max_shm_gib: float = 3.0,
    min_mem_avail_gib: float = 6.0,
) -> dict[str, Any]:
    """Take one non-destructive snapshot of GPU temp, SwapUsed, MemAvailable, disk free, and /dev/shm usage."""
    gpu_temp_c = 0.0
    gpu_mem_used_mib = 0.0
    gpu_mem_free_mib = 0.0
    gpu_power_w = 0.0
    try:
        cp = subprocess.run(
            ["nvidia-smi", "--query-gpu=temperature.gpu,memory.used,memory.free,power.draw", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if cp.returncode == 0 and cp.stdout.strip():
            parts = [p.strip() for p in cp.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 1:
                gpu_temp_c = _parse_nvsmi_float(parts[0])
            if len(parts) >= 2:
                gpu_mem_used_mib = _parse_nvsmi_float(parts[1])
            if len(parts) >= 3:
                gpu_mem_free_mib = _parse_nvsmi_float(parts[2])
            if len(parts) >= 4:
                gpu_power_w = _parse_nvsmi_float(parts[3])
    except Exception:
        pass

    swap_used_gib = 0.0
    mem_avail_gib = 999.0
    try:
        mi: dict[str, int] = {}
        for ln in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            ps = ln.split()
            if len(ps) >= 2 and ps[0] in ("SwapTotal:", "SwapFree:", "MemAvailable:"):
                mi[ps[0]] = int(ps[1])
        swap_used_gib = max(0, mi.get("SwapTotal:", 0) - mi.get("SwapFree:", 0)) / float(1024**2)
        if "MemAvailable:" in mi:
            mem_avail_gib = mi["MemAvailable:"] / float(1024**2)
    except OSError:
        pass

    gb = float(1024**3)
    disk_free_root_gib = shutil.disk_usage("/").free / gb
    disk_free_mnt_c_gib = shutil.disk_usage("/mnt/c").free / gb if Path("/mnt/c").exists() else disk_free_root_gib
    min_disk_seen_gib = min(disk_free_root_gib, disk_free_mnt_c_gib)

    shm_used_gib = 0.0
    if Path("/dev/shm").exists():
        with contextlib.suppress(OSError):
            shm_used_gib = shutil.disk_usage("/dev/shm").used / gb

    reasons: list[str] = []
    immediate = False
    if gpu_temp_c > float(max_temp_c):
        reasons.append(f"gpu_temp_c={gpu_temp_c:.1f} > {max_temp_c}")
        if gpu_temp_c >= 92.0:
            immediate = True
    if swap_used_gib > float(max_swap_gib):
        reasons.append(f"swap_used_gib={swap_used_gib:.3f} > {max_swap_gib}")
    if mem_avail_gib < float(min_mem_avail_gib):
        reasons.append(f"mem_avail_gib={mem_avail_gib:.2f} < {min_mem_avail_gib}")
    if min_disk_seen_gib < float(min_disk_gib):
        reasons.append(f"min_disk_free_gib={min_disk_seen_gib:.2f} < {min_disk_gib}")
        immediate = True
    if shm_used_gib > float(max_shm_gib):
        reasons.append(f"shm_used_gib={shm_used_gib:.3f} > {max_shm_gib}")

    return {
        "ts": round(time.time(), 2),
        "ok": not reasons,
        "immediate_breach": immediate,
        "reasons": reasons,
        "gpu_temp_c": round(gpu_temp_c, 2),
        "gpu_mem_used_mib": round(gpu_mem_used_mib, 1),
        "gpu_mem_free_mib": round(gpu_mem_free_mib, 1),
        "gpu_power_w": round(gpu_power_w, 2),
        "swap_used_gib": round(swap_used_gib, 4),
        "mem_avail_gib": round(mem_avail_gib, 3),
        "disk_free_root_gib": round(disk_free_root_gib, 2),
        "disk_free_mnt_c_gib": round(disk_free_mnt_c_gib, 2),
        "shm_used_gib": round(shm_used_gib, 4),
    }


def write_pause_requested(work_dir: Path, snap: dict[str, Any]) -> Path:
    p = work_dir / "PAUSE_REQUESTED.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(snap, indent=2, allow_nan=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, p)
    return p


def check_pause_requested(work_dir: Path) -> dict[str, Any] | None:
    p = work_dir / "PAUSE_REQUESTED.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Cooperative hardware watchdog for NullSpace-LoRA v2.0.0 runs")
    ap.add_argument("--work-dir", type=Path, default=Path(os.environ.get("NULLSPACE_V2_WORK_DIR", ".v2_bench_cache")))
    ap.add_argument("--interval", type=float, default=30.0)
    ap.add_argument("--once", action="store_true", help="Poll once and exit")
    ap.add_argument("--max-temp-c", type=float, default=87.0)
    ap.add_argument("--max-swap-gib", type=float, default=1.0)
    ap.add_argument("--min-disk-gib", type=float, default=25.0)
    ap.add_argument("--max-shm-gib", type=float, default=3.0)
    ap.add_argument("--min-mem-avail-gib", type=float, default=6.0)
    ap.add_argument("--consecutive", type=int, default=2, help="Consecutive non-immediate breaches before pause")
    ap.add_argument("--parent-pid", type=int, default=0, help="Exit 0 automatically if parent PID exits")
    ap.add_argument("--log-jsonl", type=Path, default=None, help="Optional JSONL telemetry log path")
    args = ap.parse_args(argv)
    streak = 0
    while True:
        if args.parent_pid > 0 and not _pid_alive(args.parent_pid):
            return 0
        snap = poll_hardware_health(
            max_temp_c=args.max_temp_c,
            max_swap_gib=args.max_swap_gib,
            min_disk_gib=args.min_disk_gib,
            max_shm_gib=args.max_shm_gib,
            min_mem_avail_gib=args.min_mem_avail_gib,
        )
        if args.log_jsonl is not None:
            args.log_jsonl.parent.mkdir(parents=True, exist_ok=True)
            with args.log_jsonl.open("a", encoding="utf-8", newline="\n") as lf:
                lf.write(json.dumps(snap, allow_nan=False) + "\n")
        if not snap["ok"]:
            streak += 1
            if snap.get("immediate_breach") or streak >= max(1, int(args.consecutive)) or args.once:
                p = write_pause_requested(args.work_dir, snap)
                print(f"[watchdog] BREACH (streak={streak}) -> wrote {p}: {snap['reasons']}", flush=True)
                return PAUSE_EXIT_CODE
        else:
            streak = 0
        if args.once:
            print(json.dumps(snap, allow_nan=False))
            return 0
        time.sleep(max(1.0, float(args.interval)))


if __name__ == "__main__":
    raise SystemExit(main())
