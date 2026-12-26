from __future__ import annotations

from abc import ABC, abstractmethod
from core.individual import Individual
from core.population import Population


class ReplacementStrategy(ABC):
    """Abstract interface for forming generation t+1 from parents and offspring."""

    def num_offspring(self, pop_size: int) -> int:
        """Number of offspring the engine should breed per iteration."""
        return pop_size

    @abstractmethod
    def replace(
        self,
        population: Population,
        offspring: list[Individual],
    ) -> Population:
        """Return the next generation Population."""


class GenerationalReplacement(ReplacementStrategy):
    """Replaces the entire parent population with the newly bred offspring."""

    def replace(
        self,
        population: Population,
        offspring: list[Individual],
    ) -> Population:
        target_size = len(population)
        if len(offspring) < target_size:
            raise ValueError(
                f"GenerationalReplacement requires at least {target_size} offspring, "
                f"got {len(offspring)}."
            )
        return Population(offspring[:target_size], minimize=population.minimize)


class ElitistReplacement(ReplacementStrategy):
    """Preserves the top E% parents intact and fills the rest with best offspring."""

    def __init__(self, elitism_rate: float = 0.05, elite_count: int | None = None):
        if elite_count is not None:
            if elite_count < 1:
                raise ValueError("elite_count must be >= 1.")
            self.elite_count: int | None = elite_count
            self.elitism_rate = 0.0
        else:
            if not (0.0 < elitism_rate < 1.0):
                raise ValueError("elitism_rate must be strictly between 0.0 and 1.0.")
            self.elite_count = None
            self.elitism_rate = elitism_rate

    def replace(
        self,
        population: Population,
        offspring: list[Individual],
    ) -> Population:
        pop_size = len(population)
        n_elites = (
            min(self.elite_count, pop_size)
            if self.elite_count is not None
            else max(1, min(pop_size - 1, int(round(pop_size * self.elitism_rate))))
        )

        # Copy elites so parents are never mutated by future generations
        elites = [ind.copy() for ind in population.sorted_individuals()[:n_elites]]
        for elite in elites:
            elite.increment_age()

        sorted_offspring = sorted(
            offspring,
            key=lambda ind: ind.fitness,  # type: ignore[arg-type, return-value]
            reverse=not population.minimize,
        )
        needed = pop_size - n_elites
        next_gen = elites + sorted_offspring[:needed]
        return Population(next_gen, minimize=population.minimize)


class SteadyStateReplacement(ReplacementStrategy):
    """Replaces only the k worst individuals per iteration (incremental update)."""

    def __init__(self, num_replace: int = 2, replace_only_if_better: bool = False):
        if num_replace < 1:
            raise ValueError("num_replace must be >= 1.")
        self.num_replace = num_replace
        self.replace_only_if_better = replace_only_if_better

    def num_offspring(self, pop_size: int) -> int:
        return min(self.num_replace, pop_size)

    def replace(
        self,
        population: Population,
        offspring: list[Individual],
    ) -> Population:
        pop_size = len(population)
        k = min(self.num_replace, len(offspring), pop_size)

        # Age surviving parents
        ranked_parents = [ind.copy() for ind in population.sorted_individuals()]
        for parent in ranked_parents:
            parent.increment_age()

        if self.replace_only_if_better:
            combined = ranked_parents + offspring[:k]
            combined.sort(
                key=lambda ind: ind.fitness,  # type: ignore[arg-type, return-value]
                reverse=not population.minimize,
            )
            return Population(combined[:pop_size], minimize=population.minimize)

        survivors = ranked_parents[: pop_size - k]
        return Population(survivors + offspring[:k], minimize=population.minimize)