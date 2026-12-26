from __future__ import annotations

import numpy as np
from scipy.optimize import minimize as scipy_minimize

from chromosomes import BinaryChromosome, Chromosome, RealChromosome
from problems.base import Problem


def rosenbrock_value(x: np.ndarray) -> float:
    """Evaluate the N-dimensional Rosenbrock function (global minimum 0 at [1, ..., 1])."""
    return float(np.sum((1.0 - x[:-1]) ** 2 + 100.0 * (x[1:] - x[:-1] ** 2) ** 2))


class RosenbrockProblem(Problem):
    """Continuous Rosenbrock minimization problem using RealChromosome."""

    minimize = True

    def __init__(
        self,
        dim: int = 2,
        lower_bound: float = -5.0,
        upper_bound: float = 5.0,
    ):
        if dim < 2:
            raise ValueError("Rosenbrock requires dim >= 2.")
        if lower_bound >= upper_bound:
            raise ValueError("lower_bound must be < upper_bound.")
        self.dim = dim
        self.lower_bounds = np.full(dim, lower_bound, dtype=np.float64)
        self.upper_bounds = np.full(dim, upper_bound, dtype=np.float64)

    def create_random_chromosome(self, rng: np.random.Generator) -> RealChromosome:
        genes = rng.uniform(self.lower_bounds, self.upper_bounds)
        return RealChromosome(genes, self.lower_bounds, self.upper_bounds)

    def evaluate(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, RealChromosome):
            raise TypeError("RosenbrockProblem expects a RealChromosome.")
        return rosenbrock_value(chromosome.genes)

    def solve_with_scipy(
        self,
        x0: np.ndarray | None = None,
        method: str = "L-BFGS-B",
        seed: int | None = 42,
    ) -> tuple[np.ndarray, float, int]:
        """Classical numerical solver baseline returning (best_x, best_f, nfev)."""
        if x0 is None:
            rng = np.random.default_rng(seed)
            x0 = rng.uniform(self.lower_bounds, self.upper_bounds)
        bounds = list(zip(self.lower_bounds.tolist(), self.upper_bounds.tolist()))
        res = scipy_minimize(rosenbrock_value, x0, method=method, bounds=bounds)
        return np.asarray(res.x, dtype=np.float64), float(res.fun), int(res.nfev)


class BinaryRosenbrockProblem(Problem):
    """Binary-encoded Rosenbrock problem for comparing Binary vs. Real representations (D1)."""

    minimize = True

    def __init__(
        self,
        dim: int = 2,
        bits_per_var: int = 16,
        lower_bound: float = -5.0,
        upper_bound: float = 5.0,
    ):
        if dim < 2 or bits_per_var < 2:
            raise ValueError("Require dim >= 2 and bits_per_var >= 2.")
        self.dim = dim
        self.bits_per_var = bits_per_var
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self._weights = (2.0 ** np.arange(bits_per_var - 1, -1, -1)) / (2**bits_per_var - 1)

    def decode(self, chromosome: BinaryChromosome) -> np.ndarray:
        """Map bitstring segments linearly into [lower_bound, upper_bound]^dim."""
        bits = chromosome.genes.reshape(self.dim, self.bits_per_var)
        unit = bits @ self._weights
        return self.lower_bound + unit * (self.upper_bound - self.lower_bound)

    def create_random_chromosome(self, rng: np.random.Generator) -> BinaryChromosome:
        genes = rng.integers(0, 2, size=self.dim * self.bits_per_var, dtype=np.int8)
        return BinaryChromosome(genes)

    def evaluate(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, BinaryChromosome):
            raise TypeError("BinaryRosenbrockProblem expects a BinaryChromosome.")
        return rosenbrock_value(self.decode(chromosome))