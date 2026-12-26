import numpy as np
import pytest

from chromosomes import (
    BinaryChromosome,
    IntegerChromosome,
    PermutationChromosome,
    RealChromosome,
)
from core.individual import Individual
from core.population import Population
from operators import (
    ArithmeticCrossover,
    BitFlipMutation,
    BLXAlphaCrossover,
    DiversityAdaptiveStrategy,
    ElitistReplacement,
    GaussianMutation,
    GenerationalReplacement,
    InsertionMutation,
    OnePointCrossover,
    OrderCrossover,
    PartiallyMappedCrossover,
    PolynomialMutation,
    RandomResettingMutation,
    RankSelection,
    RouletteWheelSelection,
    SBXCrossover,
    SteadyStateReplacement,
    StochasticUniversalSampling,
    SwapMutation,
    TournamentSelection,
    TwoPointCrossover,
    UniformCrossover,
    UniformMutation,
)


def _make_population(fitnesses: list[float], minimize: bool = True) -> Population:
    inds = []
    for f in fitnesses:
        ind = Individual(BinaryChromosome([1, 0, 1, 0]))
        ind.fitness = f
        inds.append(ind)
    return Population(inds, minimize=minimize)


@pytest.mark.parametrize(
    "selector",
    [
        RouletteWheelSelection(),
        StochasticUniversalSampling(),
        RankSelection(selection_pressure=1.6),
        TournamentSelection(tournament_size=3),
    ],
)
def test_selection_handles_minimization_and_equal_fitness(selector):
    rng = np.random.default_rng(123)

    # Positive costs in minimization mode
    pop_min = _make_population([10.0, 50.0, 100.0, 200.0, 500.0], minimize=True)
    picked = selector.select(pop_min, 10, rng)
    assert len(picked) == 10

    # All-equal fitness edge case must not divide by zero
    pop_eq = _make_population([42.0, 42.0, 42.0, 42.0], minimize=True)
    assert len(selector.select(pop_eq, 4, rng)) == 4


def test_roulette_favors_smaller_cost_when_minimizing():
    rng = np.random.default_rng(0)
    pop = _make_population([1.0, 1000.0], minimize=True)
    picks = RouletteWheelSelection().select(pop, 200, rng)
    best_count = sum(1 for ind in picks if ind.fitness == 1.0)
    assert best_count > 180


@pytest.mark.parametrize("cx", [OnePointCrossover(), TwoPointCrossover(), UniformCrossover()])
def test_binary_and_integer_crossovers_preserve_parents_and_validity(cx):
    rng = np.random.default_rng(42)
    p1 = BinaryChromosome([1, 1, 1, 0, 0, 0])
    p2 = BinaryChromosome([0, 0, 0, 1, 1, 1])
    p1_orig, p2_orig = p1.genes.copy(), p2.genes.copy()

    c1, c2 = cx.crossover(p1, p2, rng)
    assert c1.is_valid() and c2.is_valid()
    assert c1.fitness is None and c2.fitness is None
    assert np.array_equal(p1.genes, p1_orig) and np.array_equal(p2.genes, p2_orig)

    i1 = IntegerChromosome([1, 2, 3, 4, 5], 0, 6)
    i2 = IntegerChromosome([5, 4, 3, 2, 1], 0, 6)
    ic1, ic2 = cx.crossover(i1, i2, rng)
    assert ic1.is_valid() and ic2.is_valid()


@pytest.mark.parametrize("cx", [ArithmeticCrossover(), BLXAlphaCrossover(alpha=0.5), SBXCrossover(eta_c=15.0)])
def test_real_crossovers_stay_within_bounds(cx):
    rng = np.random.default_rng(42)
    p1 = RealChromosome([-4.8, 4.9, 0.0, -2.5], -5.0, 5.0)
    p2 = RealChromosome([4.7, -4.6, 2.0, 4.9], -5.0, 5.0)
    for _ in range(30):
        c1, c2 = cx.crossover(p1, p2, rng)
        assert c1.is_valid() and c2.is_valid()


@pytest.mark.parametrize("cx", [OrderCrossover(), PartiallyMappedCrossover()])
def test_permutation_crossovers_preserve_bijection(cx):
    rng = np.random.default_rng(42)
    for _ in range(40):
        p1 = PermutationChromosome(rng.permutation(12))
        p2 = PermutationChromosome(rng.permutation(12))
        c1, c2 = cx.crossover(p1, p2, rng)
        assert c1.is_valid() and c2.is_valid()
        assert set(c1.genes.tolist()) == set(range(12))
        assert set(c2.genes.tolist()) == set(range(12))


def test_mutations_validity_and_lazy_fitness_caching():
    rng = np.random.default_rng(42)

    b = BinaryChromosome([1, 0, 1, 0, 1, 0])
    b.fitness = 7.0
    assert BitFlipMutation(probability=0.0).mutate(b, rng).fitness == 7.0
    assert BitFlipMutation(probability=1.0).mutate(b, rng).fitness is None

    r = RealChromosome([0.0, 4.9, -4.9], -5.0, 5.0)
    r.fitness = 1.0
    assert GaussianMutation(probability=0.0).mutate(r, rng).fitness == 1.0
    for mut in [GaussianMutation(1.0, sigma=2.0), UniformMutation(1.0), PolynomialMutation(1.0)]:
        out = mut.mutate(r, rng)
        assert out.is_valid() and out.fitness is None

    i = IntegerChromosome([2, 3, 4], 0, 5)
    assert RandomResettingMutation(1.0).mutate(i, rng).is_valid()

    p = PermutationChromosome(np.arange(10))
    for mut in [SwapMutation(1.0), InsertionMutation(1.0)]:
        out = mut.mutate(p, rng)
        assert out.is_valid() and out.fitness is None


def test_replacement_strategies_and_adaptation():
    pop = _make_population([5.0, 20.0, 40.0, 80.0, 100.0], minimize=True)
    offspring = _make_population([15.0, 25.0, 50.0, 60.0, 90.0], minimize=True).individuals

    gen_next = GenerationalReplacement().replace(pop, offspring)
    assert gen_next.best().fitness == 15.0

    elitist_next = ElitistReplacement(elite_count=1).replace(pop, offspring)
    assert elitist_next.best().fitness == 5.0

    ss = SteadyStateReplacement(num_replace=2)
    assert ss.num_offspring(len(pop)) == 2
    ss_next = ss.replace(pop, offspring[:2])
    assert len(ss_next) == 5
    assert ss_next.best().fitness == 5.0

    # Diversity collapses -> Adaptive strategy must push Pm upward
    ada = DiversityAdaptiveStrategy(pm_min=0.02, pm_max=0.30, smoothing=1.0)
    ada.reset()
    _, pm_high_div = ada.adapt(pop, generation=1, crossover_prob=0.85, mutation_prob=0.05)
    collapsed = _make_population([5.0, 5.0, 5.0, 5.0, 5.0], minimize=True)
    _, pm_low_div = ada.adapt(collapsed, generation=2, crossover_prob=0.85, mutation_prob=pm_high_div)
    assert pm_low_div > pm_high_div