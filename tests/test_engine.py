import numpy as np
import pytest

from core import GeneticAlgorithm, StagnationCriterion
from operators import (
    BitFlipMutation,
    DiversityAdaptiveStrategy,
    ElitistReplacement,
    GaussianMutation,
    GenerationalReplacement,
    HillClimbingLocalSearch,
    OnePointCrossover,
    OrderCrossover,
    SBXCrossover,
    SteadyStateReplacement,
    SwapMutation,
    TournamentSelection,
    TwoOptLocalSearch,
)
from problems import FeatureSelectionProblem, RosenbrockProblem, TSPProblem
from utils import run_multi_seed_experiment


def test_incompatible_operator_fails_fast():
    prob = RosenbrockProblem(dim=2)
    with pytest.raises(TypeError):
        GeneticAlgorithm(prob, crossover=OrderCrossover(), mutation=GaussianMutation())
    with pytest.raises(TypeError):
        GeneticAlgorithm(prob, crossover=SBXCrossover(), mutation=BitFlipMutation())


def test_lazy_evaluation_skips_unchanged_clones():
    prob = RosenbrockProblem(dim=2)
    res = GeneticAlgorithm(
        prob,
        population_size=20,
        max_generations=15,
        crossover=SBXCrossover(),
        mutation=GaussianMutation(),
        crossover_prob=0.0,
        mutation_prob=0.0,
        random_seed=7,
    ).run()
    assert res.total_evaluations == 20


def test_strict_seed_reproducibility_and_elitist_monotonicity():
    prob = RosenbrockProblem(dim=2)
    ga = GeneticAlgorithm(
        prob,
        population_size=30,
        max_generations=40,
        selection=TournamentSelection(3),
        crossover=SBXCrossover(0.9),
        mutation=GaussianMutation(0.2, sigma=0.25),
        replacement=ElitistReplacement(elitism_rate=0.1),
        random_seed=99,
    )
    r1 = ga.run()
    r2 = ga.run()
    assert np.array_equal(r1.best_history, r2.best_history)
    assert r1.best_fitness == r2.best_fitness
    assert np.all(np.diff(r1.best_history) <= 1e-12)


def test_all_five_variants_run_through_same_engine():
    prob = RosenbrockProblem(dim=2)
    configs = [
        ("SGA", dict(replacement=GenerationalReplacement())),
        ("Elitist", dict(replacement=ElitistReplacement(0.1))),
        ("SteadyState", dict(replacement=SteadyStateReplacement(num_replace=2))),
        ("Adaptive", dict(replacement=ElitistReplacement(0.1), adaptation_strategy=DiversityAdaptiveStrategy())),
        ("Memetic", dict(replacement=ElitistReplacement(0.1), local_search=HillClimbingLocalSearch(max_steps=8, top_k=2))),
    ]
    for name, extra in configs:
        res = GeneticAlgorithm(
            prob,
            population_size=24,
            max_generations=20,
            crossover=SBXCrossover(0.9),
            mutation=GaussianMutation(0.2, sigma=0.2),
            random_seed=42,
            **extra,
        ).run()
        assert np.isfinite(res.best_fitness), f"{name} produced non-finite fitness"
        assert res.best_individual.chromosome.is_valid()


def test_three_mandatory_demo_problems_use_same_engine():
    # 1. Rosenbrock (Real)
    res_rosen = GeneticAlgorithm(
        RosenbrockProblem(dim=2),
        population_size=40,
        max_generations=60,
        crossover=SBXCrossover(0.9),
        mutation=GaussianMutation(0.25, sigma=0.2),
        replacement=ElitistReplacement(0.1),
        local_search=HillClimbingLocalSearch(max_steps=10, top_k=2),
        random_seed=42,
    ).run()
    assert res_rosen.best_fitness < 0.2

    # 2. Feature Selection (Binary)
    fs = FeatureSelectionProblem.from_synthetic(n_samples=120, n_features=12, n_informative=4, cv_folds=3, random_state=42)
    res_fs = GeneticAlgorithm(
        fs,
        population_size=16,
        max_generations=10,
        crossover=OnePointCrossover(0.85),
        mutation=BitFlipMutation(0.1),
        replacement=ElitistReplacement(0.1),
        random_seed=42,
    ).run()
    assert res_fs.best_individual.chromosome.is_valid()

    # 3. TSP (Permutation)
    tsp, opt_len = TSPProblem.circle_benchmark(num_cities=10, radius=10.0)
    res_tsp = GeneticAlgorithm(
        tsp,
        population_size=40,
        max_generations=60,
        crossover=OrderCrossover(0.85),
        mutation=SwapMutation(0.1),
        replacement=ElitistReplacement(0.1),
        local_search=TwoOptLocalSearch(max_iterations=20, top_k=3),
        stopping_criterion=StagnationCriterion(patience=25, max_generations=60),
        random_seed=42,
    ).run()
    assert res_tsp.best_individual.chromosome.is_valid()
    assert res_tsp.best_fitness < opt_len * 1.1


def test_multi_seed_runner():
    prob = RosenbrockProblem(dim=2)
    report = run_multi_seed_experiment(
        label="Elitist",
        ga_factory=lambda s: GeneticAlgorithm(
            prob,
            population_size=20,
            max_generations=15,
            crossover=SBXCrossover(0.9),
            mutation=GaussianMutation(0.2, sigma=0.2),
            replacement=ElitistReplacement(0.1),
            random_seed=s,
        ),
        seeds=3,
    )
    assert len(report.results) == 3
    assert report.convergence_matrix().shape == (3, 16)

    
def test_pid_controller_constraints_and_optimization():
    from problems import PIDControllerProblem

    pid = PIDControllerProblem(criterion="itae", max_overshoot_pct=10.0, max_settling_time=4.0)
    res = GeneticAlgorithm(
        pid,
        population_size=30,
        max_generations=40,
        crossover=SBXCrossover(0.9),
        mutation=GaussianMutation(0.25, sigma=0.3),
        replacement=ElitistReplacement(0.1),
        local_search=HillClimbingLocalSearch(max_steps=8, top_k=2),
        random_seed=42,
    ).run()
    m = pid.simulate(*res.best_genes.tolist())
    assert m.stable
    assert pid.is_feasible(res.best_individual.chromosome)
    assert m.overshoot_pct <= 10.0
    assert m.settling_time <= 4.0