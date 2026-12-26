from __future__ import annotations

import numpy as np
from chromosomes import Chromosome, PermutationChromosome
from problems.base import Problem


class TSPProblem(Problem):
    """Traveling Salesman Problem minimizing total closed-tour length."""

    minimize = True

    def __init__(
        self,
        distance_matrix: np.ndarray,
        coordinates: np.ndarray | None = None,
    ):
        mat = np.asarray(distance_matrix, dtype=np.float64)
        if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 3:
            raise ValueError("distance_matrix must be a square (N x N) array with N >= 3.")
        self.distance_matrix = mat
        self.num_cities = int(mat.shape[0])
        self.coordinates = None if coordinates is None else np.asarray(coordinates, dtype=np.float64)

    @classmethod
    def from_coordinates(cls, coordinates: np.ndarray) -> TSPProblem:
        """Build a Euclidean TSP instance from an (N, 2) array of city coordinates."""
        coords = np.asarray(coordinates, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError("coordinates must have shape (N, 2).")
        diff = coords[:, None, :] - coords[None, :, :]
        dist_matrix = np.linalg.norm(diff, axis=-1)
        return cls(dist_matrix, coordinates=coords)

    @classmethod
    def random_euclidean(
        cls,
        num_cities: int = 20,
        seed: int = 42,
        scale: float = 100.0,
    ) -> TSPProblem:
        """Generate a reproducible random Euclidean TSP instance."""
        rng = np.random.default_rng(seed)
        coords = rng.uniform(0.0, scale, size=(num_cities, 2))
        return cls.from_coordinates(coords)

    @classmethod
    def circle_benchmark(cls, num_cities: int = 15, radius: float = 10.0) -> tuple[TSPProblem, float]:
        """Cities evenly spaced on a circle; returns (problem, exact_optimal_length)."""
        angles = np.linspace(0.0, 2.0 * np.pi, num_cities, endpoint=False)
        coords = np.column_stack([radius * np.cos(angles), radius * np.sin(angles)])
        optimal_length = float(2.0 * num_cities * radius * np.sin(np.pi / num_cities))
        return cls.from_coordinates(coords), optimal_length

    def create_random_chromosome(self, rng: np.random.Generator) -> PermutationChromosome:
        return PermutationChromosome(rng.permutation(self.num_cities))

    def evaluate(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, PermutationChromosome):
            raise TypeError("TSPProblem expects a PermutationChromosome.")
        tour = chromosome.genes
        next_cities = np.roll(tour, -1)
        return float(np.sum(self.distance_matrix[tour, next_cities]))