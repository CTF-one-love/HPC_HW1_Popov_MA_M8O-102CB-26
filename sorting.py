"""Алгоритмы сортировки и декомпозиции данных для ЛР № 1."""

from array import array
from itertools import accumulate
from random import Random


TYPE_CODE = "q"  # Знаковое 64-битное целое на целевых платформах.
PATTERNS = ("random", "sorted", "reverse", "equal", "few_unique")


def quick_sort(values: array) -> None:
    """Сортировка Хоара на месте с двусторонним разбиением."""
    _quick_sort(values, 0, len(values) - 1)


def _quick_sort(values: array, left: int, right: int) -> None:
    """Рекурсия по меньшей части, цикл по большей части."""
    while left < right:
        i, j = left, right
        pivot = values[(left + right) // 2]

        while i <= j:
            while values[i] < pivot:
                i += 1
            while values[j] > pivot:
                j -= 1
            if i <= j:
                values[i], values[j] = values[j], values[i]
                i += 1
                j -= 1

        # Рекурсия только по меньшему подмассиву ограничивает стек.
        if j - left < right - i:
            if left < j:
                _quick_sort(values, left, j)
            left = i
        else:
            if i < right:
                _quick_sort(values, i, right)
            right = j


def merge_sorted(left: array, right: array) -> array:
    """Линейное слияние двух отсортированных блоков."""
    result = array(TYPE_CODE)
    i = j = 0
    left_size, right_size = len(left), len(right)

    while i < left_size and j < right_size:
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1

    result.extend(left[i:])
    result.extend(right[j:])
    return result


def split_layout(n: int, processes: int) -> tuple[list[int], list[int]]:
    """Число элементов и смещения для MPI_Scatterv."""
    if n < 0 or processes < 1:
        raise ValueError("n must be >= 0 and processes must be >= 1")
    base, remainder = divmod(n, processes)
    counts = [base + int(rank < remainder) for rank in range(processes)]
    offsets = [0, *accumulate(counts[:-1])]
    return counts, offsets


def generate_data(n: int, seed: int, pattern: str) -> array:
    """Воспроизводимые исходные массивы для тестов и экспериментов."""
    if n < 0 or pattern not in PATTERNS:
        raise ValueError("Invalid size or pattern")
    rng = Random(seed)
    if pattern == "sorted":
        return array(TYPE_CODE, range(n))
    if pattern == "reverse":
        return array(TYPE_CODE, range(n, 0, -1))
    if pattern == "equal":
        return array(TYPE_CODE, [7]) * n
    if pattern == "few_unique":
        return array(TYPE_CODE, (rng.randrange(-5, 6) for _ in range(n)))
    return array(TYPE_CODE, (rng.randrange(-10**9, 10**9) for _ in range(n)))
