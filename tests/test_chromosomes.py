import numpy as np
import pytest

from chromosomes import (
    BinaryChromosome,
    IntegerChromosome,
    PermutationChromosome,
    RealChromosome,
)


def test_binary_chromosome_validation_and_copy():
    chrom = BinaryChromosome([1, 0, 1, 1, 0])
    chrom.fitness = 3.5
    clone = chrom.copy()
    clone.genes[0] = 0

    assert chrom.genes[0] == 1
    assert clone.fitness == 3.5
    assert chrom.is_valid()

    with pytest.raises(ValueError):
        BinaryChromosome([1, 2, 0])


def test_real_chromosome_bounds_and_repair():
    chrom = RealChromosome([0.5, -1.5], lower_bounds=[-2.0, -3.0], upper_bounds=[2.0, 1.0])
    assert chrom.is_valid()

    with pytest.raises(ValueError):
        RealChromosome([5.0, 0.0], lower_bounds=-2.0, upper_bounds=2.0)

    repaired = RealChromosome([5.0, -9.0], lower_bounds=-2.0, upper_bounds=2.0, auto_repair=True)
    assert np.allclose(repaired.genes, [2.0, -2.0])
    assert repaired.is_valid()


def test_integer_chromosome_bounds_and_copy():
    chrom = IntegerChromosome([1, 4, 2], lower_bounds=[0, 2, 1], upper_bounds=[5, 6, 3])
    clone = chrom.copy()
    clone.genes[1] = 6
    assert chrom.genes[1] == 4

    with pytest.raises(ValueError):
        IntegerChromosome([1, 9, 2], lower_bounds=0, upper_bounds=5)


def test_permutation_chromosome_bijection_and_repair():
    perm = PermutationChromosome([3, 0, 2, 1])
    assert perm.is_valid()

    with pytest.raises(ValueError):
        PermutationChromosome([0, 1, 1, 3])

    # Manually corrupt and verify repair restores bijection + invalidates cached fitness
    perm.fitness = 12.0
    perm.genes = np.array([0, 1, 1, 3], dtype=np.int64)
    assert not perm.is_valid()
    perm.repair()
    assert perm.is_valid()
    assert perm.fitness is None