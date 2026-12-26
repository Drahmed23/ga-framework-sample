from __future__ import annotations

import time
from typing import Protocol
import numpy as np

from chromosomes.base import Chromosome
from core.individual import Individual
from core.population import Population
from core.result import GenerationStats, OptimizationResult
from core.stopping import MaxGenerationsCriterion, StoppingCriterion
from operators.crossover import CrossoverOperator
from operators.mutation import MutationOperator
from operators.replacement import (
    ElitistReplacement,
    GenerationalReplacement,
    ReplacementStrategy,
)
from operators.selection import SelectionOperator, TournamentSelection
from problems.base import Problem


class AdaptationStrategy(Protocol):
    """Protocol for Adaptive GA (Variant 4) parameter controllers."""

    def reset(self) -> None: ...

    def adapt(
        self,
        population: Population,
        generation: int,
        crossover_prob: float,
        mutation_prob: float,
    ) -> tuple[float, float]: ...


class LocalSearchOperator(Protocol):
    """Protocol for Hybrid / Memetic GA (Variant 5) local refinement plugins."""

    def refine(
        self,
        individuals: list[Individual],
        problem: Problem,
        minimize: bool,
        rng: np.random.Generator,
    ) -> tuple[list[Individual], int]:
        """Return (refined_individuals, extra_evaluations_used)."""
        ...


class GeneticAlgorithm:
    """Generic, problem-agnostic Genetic Algorithm engine using Dependency Injection."""

    def __init__(
        self,
        problem: Problem,
        crossover: CrossoverOperator,
        mutation: MutationOperator,
        population_size: int = 100,
        max_generations: int = 100,
        selection: SelectionOperator | None = None,
        replacement: ReplacementStrategy | None = None,
        stopping_criterion: StoppingCriterion | None = None,
        crossover_prob: float | None = None,
        mutation_prob: float | None = None,
        elitism_rate: float = 0.0,
        minimize: bool | None = None,
        random_seed: int | None = None,
        adaptation_strategy: AdaptationStrategy | None = None,
        local_search: LocalSearchOperator | None = None,
    ):
        if population_size < 2:
            raise ValueError("population_size must be >= 2.")

        self.problem = problem
        self.population_size = population_size
        self.max_generations = max_generations
        self.selection = selection or TournamentSelection(tournament_size=3)
        self.crossover = crossover
        self.mutation = mutation

        if replacement is not None:
            self.replacement = replacement
        elif elitism_rate > 0.0:
            self.replacement = ElitistReplacement(elitism_rate=elitism_rate)
        else:
            self.replacement = GenerationalReplacement()

        self.stopping_criterion = stopping_criterion or MaxGenerationsCriterion(max_generations)
        self.crossover_prob = crossover.probability if crossover_prob is None else crossover_prob
        self.mutation_prob = mutation.probability if mutation_prob is None else mutation_prob
        self.elitism_rate = elitism_rate
        self.minimize = problem.minimize if minimize is None else minimize
        self.random_seed = random_seed
        self.adaptation_strategy = adaptation_strategy
        self.local_search = local_search

        if not (0.0 <= self.crossover_prob <= 1.0):
            raise ValueError("crossover_prob must be in [0.0, 1.0].")
        if not (0.0 <= self.mutation_prob <= 1.0):
            raise ValueError("mutation_prob must be in [0.0, 1.0].")

        # Fail-fast compatibility check using a throwaway probe RNG (does not affect run RNG)
        probe_chrom = self.problem.create_random_chromosome(np.random.default_rng(0))
        self.crossover.validate_parents(probe_chrom, probe_chrom)
        self.mutation.validate_chromosome(probe_chrom)

    def _is_better(self, candidate: float, reference: float) -> bool:
        return candidate < reference if self.minimize else candidate > reference

    def _evaluate_chromosome(self, chromosome: Chromosome) -> tuple[float, int]:
        """Lazy evaluation: reuse cached fitness when unchanged, otherwise call problem."""
        if chromosome.fitness is not None:
            return chromosome.fitness, 0
        score = self.problem.evaluate_with_penalty(chromosome)
        chromosome.fitness = score
        return score, 1

    def _breed(
        self,
        population: Population,
        num_offspring: int,
        current_pc: float,
        current_pm: float,
        rng: np.random.Generator,
    ) -> tuple[list[Individual], int]:
        # Select an even number of parents >= num_offspring and pair consecutively
        num_parents = num_offspring + (num_offspring % 2)
        parents = self.selection.select(population, num_parents, rng)

        # Shuffle selected parent order to pair randomly while preserving SUS frequencies
        order = rng.permutation(len(parents))
        parents = [parents[int(idx)] for idx in order]

        prev_pm = self.mutation.probability
        self.mutation.probability = current_pm

        children: list[Individual] = []
        evals = 0
        try:
            for i in range(0, num_parents, 2):
                p1 = parents[i].chromosome
                p2 = parents[i + 1].chromosome

                if rng.random() < current_pc:
                    pair = self.crossover.crossover(p1, p2, rng)
                else:
                    pair = (p1.copy(), p2.copy())

                for child_chrom in pair:
                    if len(children) >= num_offspring:
                        break
                    mutated = self.mutation.mutate(child_chrom, rng)
                    _, used = self._evaluate_chromosome(mutated)
                    evals += used
                    children.append(Individual(mutated))
        finally:
            self.mutation.probability = prev_pm

        if self.local_search is not None:
            children, ls_evals = self.local_search.refine(
                children, self.problem, self.minimize, rng
            )
            evals += ls_evals

        return children, evals

    def _record_stats(
        self,
        population: Population,
        generation: int,
        total_evals: int,
        current_pc: float,
        current_pm: float,
    ) -> GenerationStats:
        best_ind = population.best()
        assert best_ind.fitness is not None
        return GenerationStats(
            generation=generation,
            best_fitness=best_ind.fitness,
            mean_fitness=population.mean_fitness(),
            median_fitness=population.median_fitness(),
            std_fitness=population.std_fitness(),
            diversity=population.diversity(),
            evaluations=total_evals,
            crossover_prob=current_pc,
            mutation_prob=current_pm,
        )

    def run(self) -> OptimizationResult:
        """Execute the 10-step evolutionary pipeline and return an OptimizationResult."""
        start_time = time.perf_counter()
        rng = np.random.default_rng(self.random_seed)

        current_pc = self.crossover_prob
        current_pm = self.mutation_prob
        if self.adaptation_strategy is not None:
            self.adaptation_strategy.reset()

        # Steps 1 & 2: Initialize and evaluate generation 0
        total_evals = 0
        initial_individuals: list[Individual] = []
        for _ in range(self.population_size):
            chrom = self.problem.create_random_chromosome(rng)
            _, used = self._evaluate_chromosome(chrom)
            total_evals += used
            initial_individuals.append(Individual(chrom))

        population = Population(initial_individuals, minimize=self.minimize)
        global_best = population.best().copy()
        assert global_best.fitness is not None

        generation = 0
        history: list[GenerationStats] = [
            self._record_stats(population, generation, total_evals, current_pc, current_pm)
        ]

        # Steps 3–9: Main evolutionary loop
        while not self.stopping_criterion.should_stop(generation, history, self.minimize):
            num_offspring = self.replacement.num_offspring(self.population_size)
            offspring, evals = self._breed(population, num_offspring, current_pc, current_pm, rng)
            total_evals += evals

            population = self.replacement.replace(population, offspring)
            generation += 1

            gen_best = population.best()
            assert gen_best.fitness is not None
            if self._is_better(gen_best.fitness, global_best.fitness):
                global_best = gen_best.copy()

            if self.adaptation_strategy is not None:
                current_pc, current_pm = self.adaptation_strategy.adapt(
                    population, generation, current_pc, current_pm
                )

            history.append(
                self._record_stats(population, generation, total_evals, current_pc, current_pm)
            )

        elapsed = time.perf_counter() - start_time
        return OptimizationResult(
            best_individual=global_best,
            best_fitness=global_best.fitness,
            generations_run=generation,
            total_evaluations=total_evals,
            execution_time=elapsed,
            minimize=self.minimize,
            seed=self.random_seed,
            history=history,
        )