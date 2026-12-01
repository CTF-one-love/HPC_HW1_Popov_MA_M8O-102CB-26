"""Воспроизводимые эксперименты: сырые замеры и сводные метрики CSV."""

import argparse
import csv
import io
import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from statistics import median

from main import FIELDS
from sorting import PATTERNS


ROOT = Path(__file__).resolve().parent
SUMMARY_FIELDS = (
    "n", "processes", "seed", "pattern", "repeats", "t_serial_s",
    "t_mpi_s", "t_mpi_1_s", "speedup", "efficiency", "cost_process_s",
    "speedup_mpi_1", "min_s", "max_s",
)


def run_command(command: list[str], repeats: int) -> list[dict[str, str]]:
    completed = subprocess.run(
        command, cwd=ROOT, check=True, text=True, capture_output=True
    )
    reader = csv.DictReader(io.StringIO(completed.stdout))
    if tuple(reader.fieldnames or ()) != FIELDS:
        raise RuntimeError(f"Invalid CSV output: {completed.stdout!r}")
    rows = list(reader)
    if len(rows) != repeats or any(row["ok"] != "1" for row in rows):
        raise RuntimeError("Wrong number of measurements or failed validation")
    if any(float(row["time_s"]) <= 0 for row in rows):
        raise RuntimeError("Timer resolution insufficient; increase size")
    return rows


def save_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int,
                        default=[10_000, 100_000, 500_000, 1_000_000])
    parser.add_argument("--processes", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pattern", choices=PATTERNS, default="random")
    parser.add_argument("--launcher", default="mpiexec")
    parser.add_argument("--launcher-arg", action="append", default=[])
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--serial-only", action="store_true")
    args = parser.parse_args()
    if min(args.sizes) < 1 or min(args.processes) < 1 or args.repeats < 1:
        parser.error("Sizes, process counts and repeats must be positive")
    sizes = sorted(set(args.sizes))
    processes = sorted(set(args.processes) | {1})
    args.output.mkdir(parents=True, exist_ok=True)
    raw, summary = [], []
    metadata = {
        "python": sys.version, "platform": platform.platform(),
        "processor": platform.processor(), "logical_cpus": os.cpu_count(),
        "sizes": sizes, "processes": [] if args.serial_only else processes,
        "repeats": args.repeats, "seed": args.seed, "pattern": args.pattern,
        "launcher": [args.launcher, *args.launcher_arg],
    }
    if not args.serial_only:
        metadata["mpi_library"] = subprocess.check_output(
            [sys.executable, "-c", "from mpi4py import MPI; "
             "print(MPI.Get_library_version())"], text=True
        ).strip()
    (args.output / "environment.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for n in sizes:
        flags = ["--size", str(n), "--seed", str(args.seed),
                 "--pattern", args.pattern, "--repeats", str(args.repeats)]
        serial = run_command([sys.executable, "main.py", "serial", *flags],
                             args.repeats)
        raw.extend(serial)
        save_csv(args.output / "raw.csv", FIELDS, raw)
        t_serial = median(float(row["time_s"]) for row in serial)
        print(f"n={n}: serial={t_serial:.6f} s", flush=True)
        if args.serial_only:
            continue
        t_mpi_1 = None
        for p in processes:
            command = [
                args.launcher, *args.launcher_arg, "-n", str(p),
                sys.executable, "-m", "mpi4py", "main.py", "mpi", *flags,
            ]
            rows = run_command(command, args.repeats)
            if any(int(row["processes"]) != p for row in rows):
                raise RuntimeError("Unexpected MPI process count")
            raw.extend(rows)
            save_csv(args.output / "raw.csv", FIELDS, raw)
            times = [float(row["time_s"]) for row in rows]
            t = median(times)
            if p == 1:
                t_mpi_1 = t
            speedup = t_serial / t
            summary.append(dict(zip(SUMMARY_FIELDS, (
                n, p, args.seed, args.pattern, args.repeats, t_serial, t,
                t_mpi_1, speedup, speedup / p, p * t, t_mpi_1 / t,
                min(times), max(times),
            ))))
            save_csv(args.output / "summary.csv", SUMMARY_FIELDS, summary)
            print(f"  p={p}: {t:.6f} s; S={speedup:.3f}; E={speedup/p:.3f}",
                  flush=True)


if __name__ == "__main__":
    main()
