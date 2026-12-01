"""Интеграционный тест, запускаемый командой mpiexec."""

from array import array

from mpi4py import MPI

from mpi_sort import parallel_quick_sort
from sorting import PATTERNS, generate_data


def main() -> None:
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()
    tested = 0
    for n in (0, 1, max(0, size - 1), size, size + 1, 17, 1003):
        for pattern in PATTERNS:
            data = generate_data(n, 42, pattern) if rank == 0 else None
            result = parallel_quick_sort(data, n, comm)
            ok = result == array("q", sorted(data)) if rank == 0 else None
            if not comm.bcast(ok, root=0):
                raise AssertionError(f"Failed: n={n}, p={size}, {pattern}")
            tested += 1
    if rank == 0:
        print(f"PASS: {tested} cases; processes={size}")


if __name__ == "__main__":
    main()
