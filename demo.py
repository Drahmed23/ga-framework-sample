from __future__ import annotations

from pathlib import Path
import numpy as np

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
from problems import (
    FeatureSelectionProblem,
    RosenbrockProblem,
    SystemIdentificationProblem,
    TSPProblem,
)
from utils import (
    format_summary_table,
    plot_adaptive_dynamics,
    plot_fitness_boxplots,
    plot_multi_seed_convergence,
    plot_system_id_fit,
    plot_tsp_tour,
    run_multi_seed_experiment,
)

OUT_DIR = Path("outputs")


def run_live_demo() -> None:
    print("=" * 72)
    print("MANDATORY LIVE DEMO: ONE UNCHANGED ENGINE ACROSS 4 PROBLEMS & 3 ENCODINGS")
    print("=" * 72)

    # 1. Rosenbrock (Real-Valued)
    rosen = RosenbrockProblem(dim=2)
    res_rosen = GeneticAlgorithm(
        rosen,
        population_size=60,
        max_generations=120,
        selection=TournamentSelection(3),
        crossover=SBXCrossover(0.9),
        mutation=GaussianMutation(0.25, sigma=0.2),
        replacement=ElitistReplacement(0.1),
        local_search=HillClimbingLocalSearch(max_steps=15, top_k=3),
        random_seed=42,
    ).run()
    sp_x, sp_f, _ = rosen.solve_with_scipy()
    print(f"[1] Rosenbrock (Real)      | GA best={res_rosen.best_fitness:.6f} at {np.round(res_rosen.best_genes, 4)} | SciPy={sp_f:.2e}")

    # 2. Feature Selection (Binary)
    fs = FeatureSelectionProblem.from_breast_cancer(lambda_penalty=0.05, cv_folds=5, random_state=42)
    base = fs.baseline_all_features()
    res_fs = GeneticAlgorithm(
        fs,
        population_size=24,
        max_generations=25,
        selection=TournamentSelection(3),
        crossover=OnePointCrossover(0.85),
        mutation=BitFlipMutation(0.08),
        replacement=ElitistReplacement(0.1),
        random_seed=42,
    ).run()
    ga_m = fs.evaluate_subset_metrics(res_fs.best_genes)
    print(
        f"[2] Feature Sel. (Binary)  | Baseline test={base['test_accuracy']:.3f} ({int(base['num_selected'])} feats) | "
        f"GA test={ga_m['test_accuracy']:.3f} ({int(ga_m['num_selected'])} feats, -{ga_m['reduction_pct']:.1f}%)"
    )

    # 3. Traveling Salesman Problem (Permutation)
    tsp = TSPProblem.random_euclidean(num_cities=20, seed=42)
    res_tsp = GeneticAlgorithm(
        tsp,
        population_size=60,
        max_generations=120,
        selection=TournamentSelection(3),
        crossover=OrderCrossover(0.85),
        mutation=SwapMutation(0.15),
        replacement=ElitistReplacement(0.1),
        local_search=TwoOptLocalSearch(max_iterations=30, top_k=4),
        stopping_criterion=StagnationCriterion(patience=35, max_generations=120),
        random_seed=42,
    ).run()
    print(f"[3] TSP 20-City (Perm)     | Best tour length={res_tsp.best_fitness:.2f} (evals={res_tsp.total_evaluations})")
    plot_tsp_tour(tsp, res_tsp.best_genes, title=f"20-City TSP Tour (Length = {res_tsp.best_fitness:.2f})", save_path=OUT_DIR / "tsp_tour.png")

    # 4. System Identification (Real-Valued Control Application B1)
    sys_id = SystemIdentificationProblem.synthetic(true_params=(5.0, 0.35, 2.5), noise_std=0.02, seed=42)
    res_sys = GeneticAlgorithm(
        sys_id,
        population_size=50,
        max_generations=100,
        selection=TournamentSelection(3),
        crossover=SBXCrossover(0.9),
        mutation=GaussianMutation(0.25, sigma=0.2),
        replacement=ElitistReplacement(0.1),
        local_search=HillClimbingLocalSearch(max_steps=15, top_k=3),
        random_seed=42,
    ).run()
    sp_params, sp_mse, _ = sys_id.solve_with_scipy()
    print(
        f"[4] System ID (Real)       | True=[5.0, 0.35, 2.5] | "
        f"GA={np.round(res_sys.best_genes, 3)} (MSE={res_sys.best_fitness:.5f}) | "
        f"SciPy={np.round(sp_params, 3)} (MSE={sp_mse:.5f})"
    )
    plot_system_id_fit(sys_id, res_sys.best_genes, scipy_params=sp_params, save_path=OUT_DIR / "system_id_fit.png")

    # 5. Multi-Seed Comparative Study across all 5 GA Variants (15 seeds)
    print("\n" + "=" * 72)
    print("MULTI-SEED BENCHMARK (15 SEEDS): 5 GA VARIANTS ON 2D ROSENBROCK")
    print("=" * 72)

    n_seeds = 15
    reports = [
        run_multi_seed_experiment(
            "Simple GA (SGA)",
            lambda s: GeneticAlgorithm(
                rosen, population_size=50, max_generations=80,
                selection=TournamentSelection(3), crossover=SBXCrossover(0.9),
                mutation=GaussianMutation(0.2, sigma=0.25),
                replacement=GenerationalReplacement(), random_seed=s,
            ),
            seeds=n_seeds,
        ),
        run_multi_seed_experiment(
            "Elitist GA",
            lambda s: GeneticAlgorithm(
                rosen, population_size=50, max_generations=80,
                selection=TournamentSelection(3), crossover=SBXCrossover(0.9),
                mutation=GaussianMutation(0.2, sigma=0.25),
                replacement=ElitistReplacement(0.1), random_seed=s,
            ),
            seeds=n_seeds,
        ),
        run_multi_seed_experiment(
            "Steady-State GA",
            lambda s: GeneticAlgorithm(
                rosen, population_size=50, max_generations=400,
                selection=TournamentSelection(3), crossover=SBXCrossover(0.9),
                mutation=GaussianMutation(0.2, sigma=0.25),
                replacement=SteadyStateReplacement(num_replace=4), random_seed=s,
            ),
            seeds=n_seeds,
        ),
        run_multi_seed_experiment(
            "Adaptive GA (AGA)",
            lambda s: GeneticAlgorithm(
                rosen, population_size=50, max_generations=80,
                selection=TournamentSelection(3), crossover=SBXCrossover(0.9),
                mutation=GaussianMutation(0.1, sigma=0.25),
                replacement=ElitistReplacement(0.1),
                adaptation_strategy=DiversityAdaptiveStrategy(pm_min=0.05, pm_max=0.35),
                random_seed=s,
            ),
            seeds=n_seeds,
        ),
        run_multi_seed_experiment(
            "Hybrid Memetic GA",
            lambda s: GeneticAlgorithm(
                rosen, population_size=50, max_generations=80,
                selection=TournamentSelection(3), crossover=SBXCrossover(0.9),
                mutation=GaussianMutation(0.2, sigma=0.25),
                replacement=ElitistReplacement(0.1),
                local_search=HillClimbingLocalSearch(max_steps=10, top_k=3),
                random_seed=s,
            ),
            seeds=n_seeds,
        ),
    ]

    print(format_summary_table(reports))

    # Save D4 publication figures
    plot_multi_seed_convergence(
        [reports[0], reports[1], reports[3], reports[4]],
        title="2D Rosenbrock: Multi-Seed Convergence (15 Seeds, ±1 Std)",
        ylabel="Rosenbrock f(x, y) [Minimization]",
        log_scale=True,
        save_path=OUT_DIR / "convergence_comparison.png",
    )
    plot_fitness_boxplots(
        reports,
        title="2D Rosenbrock: Final Best Fitness Across 15 Seeds",
        ylabel="Final f(x, y)",
        save_path=OUT_DIR / "variants_boxplot.png",
    )
    plot_adaptive_dynamics(
        reports[3].results[0],
        title="Adaptive GA Dynamics (Seed 0, 2D Rosenbrock)",
        save_path=OUT_DIR / "adaptive_ga_dynamics.png",
    )
    print(f"\nSaved all 5 figures to: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    run_live_demo()