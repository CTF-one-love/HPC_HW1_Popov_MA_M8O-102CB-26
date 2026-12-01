"""Точка входа: последовательный и MPI-режимы, измерения и проверка."""

import argparse
import csv
import sys
from array import array
from collections.abc import Iterable
from time import perf_counter
from typing import Protocol

from sorting import PATTERNS, TYPE_CODE, generate_data, quick_sort


FIELDS = (
    "mode", "n", "processes", "seed", "pattern", "repeat", "time_s", "ok",
)
DEMO = (8, 3, 7, 1, 9, 4, 6, 2, 12, 10, 5, 11)


class CsvWriter(Protocol):
    """Минимальный интерфейс объекта записи CSV."""

    def writerow(self, row: Iterable[object], /) -> object: ...


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("serial", "mpi"))
    parser.add_argument("--size", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pattern", choices=PATTERNS, default="random")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()
    if args.size < 0 or args.size > 2**31 - 1 or args.repeats < 1:
        parser.error("Require 0 <= size <= 2**31-1 and repeats >= 1")
    if args.demo:
        args.size = len(DEMO)
        args.pattern = "demo"
    return args


def create_input(args: argparse.Namespace) -> array:
    if args.demo:
        return array(TYPE_CODE, DEMO)
    return generate_data(args.size, args.seed, args.pattern)


def write_row(
    writer: CsvWriter, args: argparse.Namespace, processes: int,
    repeat: int, duration: float, ok: bool,
) -> None:
    writer.writerow((args.mode, args.size, processes, args.seed,
                     args.pattern, repeat, f"{duration:.12g}", int(ok)))


def run_serial(args: argparse.Namespace) -> int:
    original = create_input(args)
    expected = array(TYPE_CODE, sorted(original))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(FIELDS)

    for repeat in range(1, args.repeats + 1):
        result = original[:]
        start = perf_counter()
        quick_sort(result)
        duration = perf_counter() - start
        ok = result == expected
        write_row(writer, args, 1, repeat, duration, ok)
        if not ok:
            return 1

    if args.demo:
        print(
            f"Input:  {list(original)}\nSorted: {list(result)}",
            file=sys.stderr,
        )
    return 0


def run_mpi(args: argparse.Namespace) -> int:
    from mpi4py import MPI

    from mpi_sort import parallel_quick_sort

    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    n = comm.bcast(args.size if rank == 0 else None, root=0)
    original = create_input(args) if rank == 0 else None
    expected = (
        array(TYPE_CODE, sorted(original)) if original is not None else None
    )
    writer = csv.writer(sys.stdout, lineterminator="\n") if rank == 0 else None
    if writer is not None:
        writer.writerow(FIELDS)

    for repeat in range(1, args.repeats + 1):
        comm.Barrier()
        start = MPI.Wtime()
        result = parallel_quick_sort(original, n, comm)
        duration = MPI.Wtime() - start
        # MAX измеряет длительность наиболее долгого процесса.
        total_time = comm.reduce(duration, op=MPI.MAX, root=0)

        ok = result == expected if rank == 0 else None
        ok = comm.bcast(ok, root=0)
        if writer is not None:
            write_row(writer, args, size, repeat, total_time, ok)
        if not ok:
            return 1

    if rank == 0 and args.demo:
        print(
            f"Input:  {list(original)}\nSorted: {list(result)}",
            file=sys.stderr,
        )
    return 0


def main() -> int:
    args = parse_args()
    if array(TYPE_CODE).itemsize != 8:
        raise RuntimeError("The platform must provide 64-bit array('q')")
    if args.mode == "serial":
        return run_serial(args)
    return run_mpi(args)


if __name__ == "__main__":
    raise SystemExit(main())
