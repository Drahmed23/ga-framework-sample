from __future__ import annotations

from abc import ABC, abstractmethod
from .result import GenerationStats


class StoppingCriterion(ABC):
    """Abstract interface for deciding when the evolutionary loop terminates."""

    @abstractmethod
    def should_stop(
        self,
        generation: int,
        history: list[GenerationStats],
        minimize: bool,
    ) -> bool:
        """Return True when optimization should stop."""


class MaxGenerationsCriterion(StoppingCriterion):
    """Stops once the generation counter reaches max_generations."""

    def __init__(self, max_generations: int):
        if max_generations < 1:
            raise ValueError("max_generations must be >= 1.")
        self.max_generations = max_generations

    def should_stop(
        self,
        generation: int,
        history: list[GenerationStats],
        minimize: bool,
    ) -> bool:
        return generation >= self.max_generations


class TargetFitnessCriterion(StoppingCriterion):
    """Stops when best fitness reaches target_fitness (within tolerance) or hits max_generations."""

    def __init__(
        self,
        target_fitness: float,
        tolerance: float = 1e-9,
        max_generations: int | None = None,
    ):
        self.target_fitness = target_fitness
        self.tolerance = tolerance
        self.max_generations = max_generations

    def should_stop(
        self,
        generation: int,
        history: list[GenerationStats],
        minimize: bool,
    ) -> bool:
        if self.max_generations is not None and generation >= self.max_generations:
            return True
        if not history:
            return False
        best = history[-1].best_fitness
        if minimize:
            return best <= self.target_fitness + self.tolerance
        return best >= self.target_fitness - self.tolerance


class StagnationCriterion(StoppingCriterion):
    """Stops if best fitness fails to improve by min_delta for 'patience' generations."""

    def __init__(
        self,
        patience: int = 50,
        min_delta: float = 1e-6,
        max_generations: int | None = 500,
    ):
        if patience < 1:
            raise ValueError("patience must be >= 1.")
        self.patience = patience
        self.min_delta = min_delta
        self.max_generations = max_generations

    def should_stop(
        self,
        generation: int,
        history: list[GenerationStats],
        minimize: bool,
    ) -> bool:
        if self.max_generations is not None and generation >= self.max_generations:
            return True
        if len(history) <= self.patience:
            return False

        recent = [s.best_fitness for s in history[-(self.patience + 1) :]]
        start_best = recent[0]
        window_best = min(recent[1:]) if minimize else max(recent[1:])
        improvement = (start_best - window_best) if minimize else (window_best - start_best)
        return improvement < self.min_delta


class CompositeStoppingCriterion(StoppingCriterion):
    """Combines multiple stopping criteria using logical 'any' (OR) or 'all' (AND)."""

    def __init__(self, criteria: list[StoppingCriterion], mode: str = "any"):
        if not criteria:
            raise ValueError("CompositeStoppingCriterion requires at least one criterion.")
        if mode not in ("any", "all"):
            raise ValueError("mode must be 'any' or 'all'.")
        self.criteria = criteria
        self.mode = mode

    def should_stop(
        self,
        generation: int,
        history: list[GenerationStats],
        minimize: bool,
    ) -> bool:
        results = [c.should_stop(generation, history, minimize) for c in self.criteria]
        return any(results) if self.mode == "any" else all(results)