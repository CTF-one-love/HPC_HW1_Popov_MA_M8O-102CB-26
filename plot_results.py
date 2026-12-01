"""Построение графиков по реально измеренным данным summary.csv."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("results/summary.csv")
    )
    parser.add_argument("--output", type=Path, default=Path("results/plots"))
    args = parser.parse_args()
    with args.input.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("No experimental results")
    args.output.mkdir(parents=True, exist_ok=True)
    sizes = sorted({int(row["n"]) for row in rows})
    processes = sorted({int(row["processes"]) for row in rows})
    metrics = (
        ("t_mpi_s", "Время, с", "time_by_processes", 1),
        ("speedup", "Ускорение", "speedup", 1),
        ("efficiency", "Эффективность, %", "efficiency", 100),
    )
    for field, ylabel, name, scale in metrics:
        fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
        for n in sizes:
            group = sorted((r for r in rows if int(r["n"]) == n),
                           key=lambda r: int(r["processes"]))
            ax.plot([int(r["processes"]) for r in group],
                    [float(r[field]) * scale for r in group],
                    marker="o", label=f"n={n:,}")
        if field == "speedup":
            ax.plot(processes, processes, "--", label="Идеальное ускорение")
        elif field == "efficiency":
            ax.axhline(100, linestyle="--", label="Идеальная эффективность")
        ax.set(xlabel="Количество MPI-процессов", ylabel=ylabel)
        ax.set_xticks(processes)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.savefig(args.output / f"{name}.png", dpi=180)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    baseline = {int(r["n"]): float(r["t_serial_s"]) for r in rows}
    ax.plot(sizes, [baseline[n] for n in sizes], marker="o", label="Serial")
    for p in processes:
        group = sorted((r for r in rows if int(r["processes"]) == p),
                       key=lambda r: int(r["n"]))
        ax.plot([int(r["n"]) for r in group],
                [float(r["t_mpi_s"]) for r in group],
                marker="o", label=f"MPI p={p}")
    ax.set(xlabel="Количество элементов", ylabel="Время, с",
           xscale="log", yscale="log")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.savefig(args.output / "time_by_size.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
