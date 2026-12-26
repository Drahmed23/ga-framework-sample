from __future__ import annotations

from abc import ABC, abstractmethod
import numpy as np
from core.population import Population


class BaseAdaptationStrategy(ABC):
    """Abstract base class for dynamic Pc / Pm controllers (Adaptive GA)."""

    @abstractmethod
    def reset(self) -> None:
        """Reset internal state at the start of a new GA run."""

    @abstractmethod
    def adapt(
        self,
        population: Population,
        generation: int,
        crossover_prob: float,
        mutation_prob: float,
    ) -> tuple[float, float]:
        """Return updated (crossover_prob, mutation_prob) for the next generation."""


class DiversityAdaptiveStrategy(BaseAdaptationStrategy):
    """Dynamically scales Pm up and moderates Pc as population diversity drops.

    When normalized fitness std approaches 0 (converged/stagnating), Pm rises
    toward pm_max to inject exploration; when diversity is high, Pm stays near
    pm_min and Pc stays near pc_max.
    """

    def __init__(
        self,
        pc_min: float = 0.60,
        pc_max: float = 0.90,
        pm_min: float = 0.02,
        pm_max: float = 0.30,
        smoothing: float = 0.30,
    ):
        if not (0.0 <= pc_min <= pc_max <= 1.0):
            raise ValueError("Require 0.0 <= pc_min <= pc_max <= 1.0.")
        if not (0.0 <= pm_min <= pm_max <= 1.0):
            raise ValueError("Require 0.0 <= pm_min <= pm_max <= 1.0.")
        if not (0.0 < smoothing <= 1.0):
            raise ValueError("smoothing must be in (0.0, 1.0].")

        self.pc_min = pc_min
        self.pc_max = pc_max
        self.pm_min = pm_min
        self.pm_max = pm_max
        self.smoothing = smoothing
        self._ref_diversity: float | None = None

    def reset(self) -> None:
        self._ref_diversity = None

    def adapt(
        self,
        population: Population,
        generation: int,
        crossover_prob: float,
        mutation_prob: float,
    ) -> tuple[float, float]:
        div = population.diversity()
        if self._ref_diversity is None or div > self._ref_diversity:
            self._ref_diversity = div

        if self._ref_diversity <= 1e-12:
            norm_div = 0.0
        else:
            norm_div = float(np.clip(div / self._ref_diversity, 0.0, 1.0))

        target_pc = self.pc_min + (self.pc_max - self.pc_min) * norm_div
        target_pm = self.pm_min + (self.pm_max - self.pm_min) * (1.0 - norm_div)

        # Exponential smoothing prevents noisy oscillation from generation to generation
        alpha = self.smoothing
        new_pc = float(np.clip((1.0 - alpha) * crossover_prob + alpha * target_pc, self.pc_min, self.pc_max))
        new_pm = float(np.clip((1.0 - alpha) * mutation_prob + alpha * target_pm, self.pm_min, self.pm_max))
        return new_pc, new_pm


class StagnationAdaptiveStrategy(BaseAdaptationStrategy):
    """Boosts Pm after consecutive stagnant generations and cools it once progress resumes."""

    def __init__(
        self,
        patience: int = 5,
        boost_factor: float = 1.5,
        decay_factor: float = 0.85,
        pm_min: float = 0.02,
        pm_max: float = 0.35,
        min_delta: float = 1e-6,
    ):
        if patience < 1:
            raise ValueError("patience must be >= 1.")
        if boost_factor <= 1.0 or not (0.0 < decay_factor < 1.0):
            raise ValueError("Require boost_factor > 1.0 and 0 < decay_factor < 1.")
        if not (0.0 <= pm_min <= pm_max <= 1.0):
            raise ValueError("Require 0.0 <= pm_min <= pm_max <= 1.0.")

        self.patience = patience
        self.boost_factor = boost_factor
        self.decay_factor = decay_factor
        self.pm_min = pm_min
        self.pm_max = pm_max
        self.min_delta = min_delta

        self._best_seen: float | None = None
        self._stagnant_steps: int = 0

    def reset(self) -> None:
        self._best_seen = None
        self._stagnant_steps = 0

    def adapt(
        self,
        population: Population,
        generation: int,
        crossover_prob: float,
        mutation_prob: float,
    ) -> tuple[float, float]:
        best_ind = population.best()
        assert best_ind.fitness is not None
        current_best = best_ind.fitness

        if self._best_seen is None:
            self._best_seen = current_best
            self._stagnant_steps = 0
            return crossover_prob, mutation_prob

        improved = (
            (self._best_seen - current_best) > self.min_delta
            if population.minimize
            else (current_best - self._best_seen) > self.min_delta
        )

        if improved:
            self._best_seen = current_best
            self._stagnant_steps = 0
            new_pm = max(self.pm_min, mutation_prob * self.decay_factor)
        else:
            self._stagnant_steps += 1
            if self._stagnant_steps >= self.patience:
                new_pm = min(self.pm_max, mutation_prob * self.boost_factor)
                self._stagnant_steps = 0
            else:
                new_pm = mutation_prob

        return crossover_prob, float(np.clip(new_pm, self.pm_min, self.pm_max))