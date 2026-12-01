"""Распределённая сортировка: Scatterv, QuickSort, дерево слияния."""

from array import array

from mpi4py import MPI

from sorting import TYPE_CODE, merge_sorted, quick_sort, split_layout


def parallel_quick_sort(
    data: array | None, n: int, comm: MPI.Comm
) -> array | None:
    """Вернуть полный отсортированный массив на процессе с рангом 0.

    Все процессы должны вызвать функцию с одинаковым n. Исходный массив
    требуется только на процессе 0. На остальных процессах data = None.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()
    counts, offsets = split_layout(n, size)
    local = array(TYPE_CODE, [0]) * counts[rank]
    datatype = MPI.INT64_T
    send_buffer = [data, counts, offsets, datatype] if rank == 0 else None

    comm.Scatterv(send_buffer, [local, datatype], root=0)
    quick_sort(local)

    # На каждом уровне активные процессы объединяются попарно.
    step = 1
    while step < size:
        if rank % (2 * step) == step:
            comm.Send([local, datatype], dest=rank - step, tag=0)
            return None

        partner = rank + step
        if partner < size:
            # Размер блока известен из первоначального распределения.
            end = min(partner + step, size)
            incoming_size = sum(counts[partner:end])
            incoming = array(TYPE_CODE, [0]) * incoming_size
            comm.Recv([incoming, datatype], source=partner, tag=0)
            local = merge_sorted(local, incoming)

        step *= 2

    return local
