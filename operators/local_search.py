from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from scipy.optimize import minimize as scipy_minimize

from chromosomes import (
    BinaryChromosome,
    Chromosome,
    PermutationChromosome,
    RealChromosome,
)
from core.individual import Individual
from problems.base import Problem


class BaseLocalSearchOperator(ABC):
    """Abstract base class for Memetic / Hybrid GA local refinement operators."""

    supported_chromosomes: tuple[type[Chromosome], ...] = ()

    def __init__(
        self,
        application_rate: float = 0.2,
        top_k: int | None = None,
        lamarckian: bool = True,
    ):
        if not (0.0 <= application_rate <= 1.0):
            raise ValueError("application_rate must be in [0.0, 1.0].")
        if top_k is not None and top_k < 1:
            raise ValueError("top_k must be >= 1 or None.")

        self.application_rate = application_rate
        self.top_k = top_k
        self.lamarckian = lamarckian

    def _is_better(self, candidate: float, reference: float, minimize: bool) -> bool:
        return candidate < reference if minimize else candidate > reference

    def _validate(self, chromosome: Chromosome) -> None:
        if self.supported_chromosomes and not isinstance(chromosome, self.supported_chromosomes):
            allowed = ", ".join(cls.__name__ for cls in self.supported_chromosomes)
            raise TypeError(
                f"{self.__class__.__name__} does not support {type(chromosome).__name__}. "
                f"Supported types: {allowed}."
            )

    def _select_indices(
        self,
        individuals: list[Individual],
        minimize: bool,
        rng: np.random.Generator,
    ) -> list[int]:
        if not individuals:
            return []
        if self.top_k is not None:
            ranked = sorted(
                range(len(individuals)),
                key=lambda idx: individuals[idx].fitness,  # type: ignore[arg-type, return-value]
                reverse=not minimize,
            )
            return ranked[: min(self.top_k, len(individuals))]
        return [idx for idx in range(len(individuals)) if rng.random() < self.application_rate]

    def refine(
        self,
        individuals: list[Individual],
        problem: Problem,
        minimize: bool,
        rng: np.random.Generator,
    ) -> tuple[list[Individual], int]:
        """Refine selected individuals and return (updated_list, extra_evaluations)."""
        if not individuals:
            return individuals, 0

        self._validate(individuals[0].chromosome)
        indices = self._select_indices(individuals, minimize, rng)
        updated = list(individuals)
        total_evals = 0

        for idx in indices:
            orig = updated[idx]
            refined_chrom, used = self._refine_one(orig.chromosome, problem, minimize, rng)
            total_evals += used

            if self.lamarckian:
                updated[idx] = Individual(refined_chrom, age=orig.age)
            else:
                # Baldwinian update: keep original genotype, adopt refined fitness
                baldwin = orig.copy()
                baldwin.fitness = refined_chrom.fitness
                updated[idx] = baldwin

        return updated, total_evals

    @abstractmethod
    def _refine_one(
        self,
        chromosome: Chromosome,
        problem: Problem,
        minimize: bool,
        rng: np.random.Generator,
    ) -> tuple[Chromosome, int]:
        """Locally improve a single chromosome; return (improved_chromosome, evals_used)."""


# ---------------------------------------------------------------------------
# Continuous Local Search (Real-Valued)
# ---------------------------------------------------------------------------
class HillClimbingLocalSearch(BaseLocalSearchOperator):
    """Stochastic hill climbing for RealChromosome with adaptive step decay."""

    supported_chromosomes = (RealChromosome,)

    def __init__(
        self,
        max_steps: int = 15,
        step_size: float = 0.05,
        step_decay: float = 0.95,
        application_rate: float = 0.2,
        top_k: int | None = None,
        lamarckian: bool = True,
    ):
        super().__init__(application_rate=application_rate, top_k=top_k, lamarckian=lamarckian)
        if max_steps < 1 or step_size <= 0.0:
            raise ValueError("Require max_steps >= 1 and step_size > 0.")
        self.max_steps = max_steps
        self.step_size = step_size
        self.step_decay = step_decay

    def _refine_one(
        self,
        chromosome: Chromosome,
        problem: Problem,
        minimize: bool,
        rng: np.random.Generator,
    ) -> tuple[RealChromosome, int]:
        best = chromosome.copy()
        assert isinstance(best, RealChromosome)
        evals = 0

        if best.fitness is None:
            best.fitness = problem.evaluate_with_penalty(best)
            evals += 1

        span = best.upper_bounds - best.lower_bounds
        scale = self.step_size

        for _ in range(self.max_steps):
            delta = rng.normal(0.0, scale, size=len(best)) * np.where(span > 0, span, 1.0)
            candidate_genes = np.clip(best.genes + delta, best.lower_bounds, best.upper_bounds)
            candidate = RealChromosome(candidate_genes, best.lower_bounds, best.upper_bounds)
            cand_fit = problem.evaluate_with_penalty(candidate)
            evals += 1

            if self._is_better(cand_fit, best.fitness, minimize):
                candidate.fitness = cand_fit
                best = candidate
            else:
                scale *= self.step_decay

        return best, evals


class NelderMeadLocalSearch(BaseLocalSearchOperator):
    """Simplex local refinement for RealChromosome backed by scipy.optimize (Nelder-Mead)."""

    supported_chromosomes = (RealChromosome,)

    def __init__(
        self,
        max_evals: int = 40,
        application_rate: float = 0.1,
        top_k: int | None = 2,
        lamarckian: bool = True,
    ):
        super().__init__(application_rate=application_rate, top_k=top_k, lamarckian=lamarckian)
        if max_evals < 5:
            raise ValueError("max_evals must be >= 5.")
        self.max_evals = max_evals

    def _refine_one(
        self,
        chromosome: Chromosome,
        problem: Problem,
        minimize: bool,
        rng: np.random.Generator,
    ) -> tuple[RealChromosome, int]:
        best = chromosome.copy()
        assert isinstance(best, RealChromosome)
        evals = 0

        if best.fitness is None:
            best.fitness = problem.evaluate_with_penalty(best)
            evals += 1

        low, high = best.lower_bounds, best.upper_bounds

        def objective(x: np.ndarray) -> float:
            nonlocal evals
            clipped = np.clip(x, low, high)
            cand = RealChromosome(clipped, low, high)
            val = problem.evaluate_with_penalty(cand)
            evals += 1
            return val if minimize else -val

        res = scipy_minimize(
            objective,
            best.genes.copy(),
            method="Nelder-Mead",
            options={"maxfev": self.max_evals, "xatol": 1e-5, "fatol": 1e-5},
        )
        refined_genes = np.clip(res.x, low, high)
        refined_fit = float(res.fun if minimize else -res.fun)

        if self._is_better(refined_fit, best.fitness, minimize):
            refined = RealChromosome(refined_genes, low, high)
            refined.fitness = refined_fit
            return refined, evals

        return best, evals


# ---------------------------------------------------------------------------
# Permutation Local Search (2-Opt for TSP / Routing)
# ---------------------------------------------------------------------------
class TwoOptLocalSearch(BaseLocalSearchOperator):
    """2-opt segment-reversal refinement for PermutationChromosome."""

    supported_chromosomes = (PermutationChromosome,)

    def __init__(
        self,
        max_iterations: int = 25,
        application_rate: float = 0.2,
        top_k: int | None = 3,
        lamarckian: bool = True,
    ):
        super().__init__(application_rate=application_rate, top_k=top_k, lamarckian=lamarckian)
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1.")
        self.max_iterations = max_iterations

    def _refine_one(
        self,
        chromosome: Chromosome,
        problem: Problem,
        minimize: bool,
        rng: np.random.Generator,
    ) -> tuple[PermutationChromosome, int]:
        best = chromosome.copy()
        assert isinstance(best, PermutationChromosome)
        n = len(best)
        evals = 0

        if best.fitness is None:
            best.fitness = problem.evaluate_with_penalty(best)
            evals += 1
        if n < 4:
            return best, evals

        for _ in range(self.max_iterations):
            i, j = sorted(rng.choice(n, size=2, replace=False).tolist())
            if j - i < 1 or (i == 0 and j == n - 1):
                continue

            cand_genes = best.genes.copy()
            cand_genes[i : j + 1] = cand_genes[i : j + 1][::-1]
            candidate = PermutationChromosome(cand_genes)
            cand_fit = problem.evaluate_with_penalty(candidate)
            evals += 1

            if self._is_better(cand_fit, best.fitness, minimize):
                candidate.fitness = cand_fit
                best = candidate

        return best, evals


# ---------------------------------------------------------------------------
# Binary Local Search (Greedy 1-Bit Flip for Feature Selection / Knapsack)
# ---------------------------------------------------------------------------
class BitFlipLocalSearch(BaseLocalSearchOperator):
    """Greedy single-bit neighborhood search for BinaryChromosome."""

    supported_chromosomes = (BinaryChromosome,)

    def __init__(
        self,
        max_flips: int = 10,
        application_rate: float = 0.2,
        top_k: int | None = 2,
        lamarckian: bool = True,
    ):
        super().__init__(application_rate=application_rate, top_k=top_k, lamarckian=lamarckian)
        if max_flips < 1:
            raise ValueError("max_flips must be >= 1.")
        self.max_flips = max_flips

    def _refine_one(
        self,
        chromosome: Chromosome,
        problem: Problem,
        minimize: bool,
        rng: np.random.Generator,
    ) -> tuple[BinaryChromosome, int]:
        best = chromosome.copy()
        assert isinstance(best, BinaryChromosome)
        evals = 0

        if best.fitness is None:
            best.fitness = problem.evaluate_with_penalty(best)
            evals += 1

        n = len(best)
        probe_indices = rng.choice(n, size=min(self.max_flips, n), replace=False)

        for idx in probe_indices:
            cand_genes = best.genes.copy()
            cand_genes[idx] = 1 - cand_genes[idx]
            candidate = BinaryChromosome(cand_genes)
            cand_fit = problem.evaluate_with_penalty(candidate)
            evals += 1

            if self._is_better(cand_fit, best.fitness, minimize):
                candidate.fitness = cand_fit
                best = candidate

        return best, evals