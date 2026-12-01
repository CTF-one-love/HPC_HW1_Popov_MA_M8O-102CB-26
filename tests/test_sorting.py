"""Проверка алгоритмов без MPI-окружения."""

import unittest
from array import array
from itertools import product
from random import Random

from sorting import (
    PATTERNS,
    generate_data,
    merge_sorted,
    quick_sort,
    split_layout,
)


class SortingTests(unittest.TestCase):
    def test_exhaustive_small_arrays(self) -> None:
        for n in range(8):
            for values in product((-1, 0, 1), repeat=n):
                actual = array("q", values)
                quick_sort(actual)
                self.assertEqual(list(actual), sorted(values))

    def test_patterns(self) -> None:
        for pattern in PATTERNS:
            with self.subTest(pattern=pattern):
                actual = generate_data(10_003, 42, pattern)
                expected = sorted(actual)
                quick_sort(actual)
                self.assertEqual(list(actual), expected)

    def test_extreme_values(self) -> None:
        actual = array("q", [2**63 - 1, -2**63, 0, 2**63 - 1])
        expected = sorted(actual)
        quick_sort(actual)
        self.assertEqual(list(actual), expected)

    def test_merge(self) -> None:
        for a, b in (([], []), ([], [1]), ([1], []), ([1, 3], [1, 2, 4])):
            result = merge_sorted(array("q", a), array("q", b))
            self.assertEqual(list(result), sorted(a + b))

    def test_distribution(self) -> None:
        for n in range(31):
            for p in range(1, 18):
                counts, offsets = split_layout(n, p)
                self.assertEqual(sum(counts), n)
                self.assertEqual(len(counts), p)
                self.assertLessEqual(max(counts) - min(counts), 1)
                self.assertEqual(offsets, [sum(counts[:i]) for i in range(p)])

    def test_tree_model(self) -> None:
        # Модель топологии, не проверка реального MPI-транспорта.
        rng = Random(42)
        for n in (0, 1, 2, 13, 101):
            for p in range(1, 18):
                data = array("q", (rng.randrange(-10, 11) for _ in range(n)))
                counts, offsets = split_layout(n, p)
                blocks = [data[o:o + c] for c, o in zip(counts, offsets)]
                for block in blocks:
                    quick_sort(block)
                step = 1
                while step < p:
                    for rank in range(0, p, 2 * step):
                        partner = rank + step
                        if partner < p:
                            blocks[rank] = merge_sorted(
                                blocks[rank], blocks[partner]
                            )
                    step *= 2
                self.assertEqual(list(blocks[0]), sorted(data))


if __name__ == "__main__":
    unittest.main()
