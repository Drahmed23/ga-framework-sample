from __future__ import annotations

from chromosomes.base import Chromosome


class Individual:
    """Wrapper combining a Chromosome with population-level metadata."""

    def __init__(self, chromosome: Chromosome, age: int = 0):
        self.chromosome: Chromosome = chromosome
        self.age: int = age

    @property
    def fitness(self) -> float | None:
        return self.chromosome.fitness

    @fitness.setter
    def fitness(self, value: float | None) -> None:
        self.chromosome.fitness = value

    def increment_age(self) -> None:
        self.age += 1

    def copy(self) -> Individual:
        return Individual(self.chromosome.copy(), age=self.age)

    def __repr__(self) -> str:
        return f"Individual(age={self.age}, {self.chromosome!r})"
