from __future__ import annotations

import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from core import GeneticAlgorithm
from operators import (
    ArithmeticCrossover,
    BLXAlphaCrossover,
    DiversityAdaptiveStrategy,
    ElitistReplacement,
    GaussianMutation,
    GenerationalReplacement,
    HillClimbingLocalSearch,
    RankSelection,
    RouletteWheelSelection,
    SBXCrossover,
    SteadyStateReplacement,
    StochasticUniversalSampling,
    TournamentSelection,
)
from problems import PIDControllerProblem, SystemIdentificationProblem
from utils import (
    MultiSeedReport,
    format_summary_table,
    plot_adaptive_dynamics,
    plot_fitness_boxplots,
    plot_multi_seed_convergence,
    plot_system_id_fit,
    run_multi_seed_experiment,
)

OUT_DIR = Path("outputs/domain_b")


def save_reports_csv(reports: list[MultiSeedReport], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [r.summary_dict() for r in reports]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_b1_noise_robustness(n_seeds: int) -> None:
    """Application B1: Robustness of GA vs. SciPy under Gaussian measurement noise."""
    print("\n" + "=" * 78)
    print(f"D3 STUDY B1: SYSTEM IDENTIFICATION NOISE ROBUSTNESS ({n_seeds} SEEDS)")
    print("=" * 78)

    true_params = (5.0, 0.35, 2.5)
    noise_levels = [0.0, 0.01, 0.05, 0.10]

    ga_mean_mses, ga_std_mses, scipy_mses = [], [], []
    ga_param_errs, scipy_param_errs = [], []
    csv_rows = []

    for sigma in noise_levels:
        prob = SystemIdentificationProblem.synthetic(
            true_params=true_params, noise_std=sigma, seed=42
        )
        sp_params, sp_mse, _ = prob.solve_with_scipy(seed=42)
        sp_err = float(np.linalg.norm(sp_params - np.asarray(true_params)))

        rep = run_multi_seed_experiment(
            label=f"sigma={sigma:.2f}",
            ga_factory=lambda s, p=prob: GeneticAlgorithm(
                p,
                population_size=50,
                max_generations=80,
                selection=TournamentSelection(3),
                crossover=SBXCrossover(0.9),
                mutation=GaussianMutation(0.25, sigma=0.2),
                replacement=ElitistReplacement(0.1),
                local_search=HillClimbingLocalSearch(max_steps=12, top_k=3),
                random_seed=s,
            ),
            seeds=n_seeds,
        )
        param_errs = [
            float(np.linalg.norm(r.best_genes - np.asarray(true_params)))
            for r in rep.results
        ]

        ga_mean_mses.append(rep.mean_fitness)
        ga_std_mses.append(rep.std_fitness)
        scipy_mses.append(sp_mse)
        ga_param_errs.append(float(np.mean(param_errs)))
        scipy_param_errs.append(sp_err)

        csv_rows.append(
            {
                "noise_sigma": sigma,
                "ga_best_mse": rep.best_fitness,
                "ga_mean_mse": rep.mean_fitness,
                "ga_std_mse": rep.std_fitness,
                "scipy_mse": sp_mse,
                "ga_mean_param_l2_err": float(np.mean(param_errs)),
                "scipy_param_l2_err": sp_err,
            }
        )
        print(
            f"sigma={sigma:4.2f} | GA MSE={rep.mean_fitness:.6f} ± {rep.std_fitness:.6f} "
            f"(param L2 err={np.mean(param_errs):.4f}) | "
            f"SciPy MSE={sp_mse:.6f} (param L2 err={sp_err:.4f})"
        )

        if sigma == 0.05:
            best_run = min(rep.results, key=lambda r: r.best_fitness)
            plot_system_id_fit(
                prob,
                best_run.best_genes,
                scipy_params=sp_params,
                title=f"B1: System Identification Fit under Noise (sigma={sigma})",
                save_path=OUT_DIR / "b1_system_id_fit_sigma005.png",
            )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with (OUT_DIR / "b1_noise_robustness.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Plot noise robustness comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    x = np.arange(len(noise_levels))
    labels = [f"{s:.2f}" for s in noise_levels]

    ax1.errorbar(x, ga_mean_mses, yerr=ga_std_mses, fmt="-o", color="#1B365D", capsize=4, label="Memetic GA (mean ±1 std)")
    ax1.plot(x, scipy_mses, "--s", color="#D97706", label="SciPy least_squares")
    ax1.set_xticks(x, labels)
    ax1.set_xlabel("Measurement Noise Std (sigma)")
    ax1.set_ylabel("Final MSE")
    ax1.set_title("MSE vs. Measurement Noise")
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(fontsize=8.5)

    ax2.plot(x, ga_param_errs, "-o", color="#1B365D", label="Memetic GA (mean L2 error)")
    ax2.plot(x, scipy_param_errs, "--s", color="#D97706", label="SciPy least_squares")
    ax2.set_xticks(x, labels)
    ax2.set_xlabel("Measurement Noise Std (sigma)")
    ax2.set_ylabel("Parameter Error ||X_hat - X_true||_2")
    ax2.set_title("Parameter Recovery Error vs. Noise")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(fontsize=8.5)

    fig.suptitle("Domain B1: Dynamic System Identification Robustness", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "b1_noise_robustness.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_b2_pid_optimization(n_seeds: int) -> None:
    """Application B2: Constrained PID Tuning (IAE vs. ITAE under OS <= 10%, Ts <= 4s)."""
    print("\n" + "=" * 78)
    print(f"D3 STUDY B2: CONSTRAINED PID CONTROLLER OPTIMIZATION ({n_seeds} SEEDS)")
    print("=" * 78)

    pid_itae = PIDControllerProblem(criterion="itae", max_overshoot_pct=10.0, max_settling_time=4.0)
    pid_iae = PIDControllerProblem(criterion="iae", max_overshoot_pct=10.0, max_settling_time=4.0)

    reports = []
    best_metrics = {}
    for label, prob in [("PID (ITAE)", pid_itae), ("PID (IAE)", pid_iae)]:
        rep = run_multi_seed_experiment(
            label=label,
            ga_factory=lambda s, p=prob: GeneticAlgorithm(
                p,
                population_size=50,
                max_generations=70,
                selection=TournamentSelection(3),
                crossover=SBXCrossover(0.9),
                mutation=GaussianMutation(0.25, sigma=0.35),
                replacement=ElitistReplacement(0.1),
                local_search=HillClimbingLocalSearch(max_steps=10, top_k=3),
                random_seed=s,
            ),
            seeds=n_seeds,
        )
        reports.append(rep)
        best_run = min(rep.results, key=lambda r: r.best_fitness)
        m = prob.simulate(*best_run.best_genes.tolist())
        feasible = prob.is_feasible(best_run.best_individual.chromosome)
        best_metrics[label] = (best_run.best_genes, m, feasible)
        print(
            f"{label:<12} | Gains [Kp, Ki, Kd]={np.round(best_run.best_genes, 3)} | "
            f"ITAE={m.itae:.4f} | IAE={m.iae:.4f} | OS={m.overshoot_pct:.2f}% | "
            f"Ts={m.settling_time:.2f}s | Feasible={feasible}"
        )

    save_reports_csv(reports, OUT_DIR / "b2_pid_summary.csv")
    plot_multi_seed_convergence(
        reports,
        title=f"B2: Constrained PID Optimization Convergence ({n_seeds} Seeds, ±1 Std)",
        ylabel="Penalized Objective J(Kp, Ki, Kd)",
        save_path=OUT_DIR / "b2_pid_convergence.png",
    )

    # Plot closed-loop step response vs. open-loop baseline and overshoot constraint
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    y_open = pid_itae.open_loop_step()
    ax.plot(pid_itae.t, y_open, linestyle=":", linewidth=1.8, color="#64748B", label="Uncontrolled Plant (Open-Loop)")
    ax.axhline(1.0, color="#0F172A", linestyle="--", linewidth=1.0, alpha=0.6, label="Reference Setpoint (1.0)")
    ax.axhline(1.10, color="#DC2626", linestyle="--", linewidth=1.1, alpha=0.75, label="Max Overshoot Limit (+10%)")

    for (label, color) in [("PID (ITAE)", "#1B365D"), ("PID (IAE)", "#0D9488")]:
        gains, m, _ = best_metrics[label]
        ax.plot(
            m.t,
            m.y,
            linewidth=2.2,
            color=color,
            label=f"{label}: Kp={gains[0]:.2f}, Ki={gains[1]:.2f}, Kd={gains[2]:.2f} (OS={m.overshoot_pct:.1f}%, Ts={m.settling_time:.2f}s)",
        )

    ax.set_title("B2: Closed-Loop Step Response of GA-Tuned PID Controllers", fontsize=12, fontweight="bold")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Output y(t)")
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "b2_pid_step_response.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_d4_eight_factor_study(n_seeds: int) -> None:
    """Deliverable D4: Systematic 8-factor multi-seed ablation study on B1 System ID."""
    print("\n" + "=" * 78)
    print(f"D4 PROTOCOL: ALL 8 EXPERIMENTAL FACTORS ON B1 SYSTEM ID ({n_seeds} SEEDS)")
    print("=" * 78)

    prob = SystemIdentificationProblem.synthetic(
        true_params=(5.0, 0.35, 2.5), noise_std=0.02, seed=42
    )
    base_gens = 65

    def make_ga(
        seed: int,
        pop_size: int = 50,
        max_gens: int = base_gens,
        selection=None,
        crossover=None,
        mutation=None,
        replacement=None,
        pc: float = 0.85,
        pm: float = 0.20,
        adaptation=None,
        local_search=None,
    ) -> GeneticAlgorithm:
        return GeneticAlgorithm(
            prob,
            population_size=pop_size,
            max_generations=max_gens,
            selection=selection or TournamentSelection(3),
            crossover=crossover or SBXCrossover(pc),
            mutation=mutation or GaussianMutation(pm, sigma=0.25),
            replacement=replacement or ElitistReplacement(0.1),
            crossover_prob=pc,
            mutation_prob=pm,
            adaptation_strategy=adaptation,
            local_search=local_search,
            random_seed=seed,
        )

    factors: list[tuple[str, str, list[tuple[str, callable]]]] = [
        (
            "1_population_size",
            "Factor 1: Impact of Population Size",
            [
                ("Pop = 20", lambda s: make_ga(s, pop_size=20)),
                ("Pop = 50", lambda s: make_ga(s, pop_size=50)),
                ("Pop = 100", lambda s: make_ga(s, pop_size=100)),
            ],
        ),
        (
            "2_crossover_prob",
            "Factor 2: Impact of Crossover Probability (Pc)",
            [
                ("Pc = 0.50", lambda s: make_ga(s, pc=0.50)),
                ("Pc = 0.75", lambda s: make_ga(s, pc=0.75)),
                ("Pc = 0.90", lambda s: make_ga(s, pc=0.90)),
            ],
        ),
        (
            "3_mutation_prob",
            "Factor 3: Impact of Mutation Probability (Pm)",
            [
                ("Pm = 0.05", lambda s: make_ga(s, pm=0.05)),
                ("Pm = 0.20", lambda s: make_ga(s, pm=0.20)),
                ("Pm = 0.45", lambda s: make_ga(s, pm=0.45)),
            ],
        ),
        (
            "4_selection_strategy",
            "Factor 4: Selection Strategy Comparison",
            [
                ("Roulette Wheel", lambda s: make_ga(s, selection=RouletteWheelSelection())),
                ("SUS", lambda s: make_ga(s, selection=StochasticUniversalSampling())),
                ("Rank (s=1.6)", lambda s: make_ga(s, selection=RankSelection(1.6))),
                ("Tournament (k=3)", lambda s: make_ga(s, selection=TournamentSelection(3))),
            ],
        ),
        (
            "5_crossover_operator",
            "Factor 5: Real-Valued Crossover Operator Comparison",
            [
                ("Arithmetic", lambda s: make_ga(s, crossover=ArithmeticCrossover(0.85))),
                ("BLX-alpha (0.5)", lambda s: make_ga(s, crossover=BLXAlphaCrossover(0.85, alpha=0.5))),
                ("SBX (eta=15)", lambda s: make_ga(s, crossover=SBXCrossover(0.85, eta_c=15.0))),
            ],
        ),
        (
            "6_replacement_strategy",
            "Factor 6: Replacement Strategy (Matched Eval Budget)",
            [
                ("Generational", lambda s: make_ga(s, replacement=GenerationalReplacement())),
                ("Elitist (10%)", lambda s: make_ga(s, replacement=ElitistReplacement(0.10))),
                ("Steady-State (k=4)", lambda s: make_ga(s, max_gens=780, replacement=SteadyStateReplacement(num_replace=4))),
            ],
        ),
        (
            "7_elitism_rate",
            "Factor 7: Impact of Elitism Rate",
            [
                ("Elitism 0% (SGA)", lambda s: make_ga(s, replacement=GenerationalReplacement())),
                ("Elitism 5%", lambda s: make_ga(s, replacement=ElitistReplacement(0.05))),
                ("Elitism 10%", lambda s: make_ga(s, replacement=ElitistReplacement(0.10))),
                ("Elitism 25%", lambda s: make_ga(s, replacement=ElitistReplacement(0.25))),
            ],
        ),
        (
            "8_ga_variants",
            "Factor 8: Comparison of All 5 GA Variants",
            [
                ("Simple GA (SGA)", lambda s: make_ga(s, replacement=GenerationalReplacement())),
                ("Elitist GA", lambda s: make_ga(s, replacement=ElitistReplacement(0.10))),
                ("Steady-State GA", lambda s: make_ga(s, max_gens=780, replacement=SteadyStateReplacement(num_replace=4))),
                ("Adaptive GA (AGA)", lambda s: make_ga(s, pm=0.10, adaptation=DiversityAdaptiveStrategy(pm_min=0.05, pm_max=0.40))),
                ("Hybrid Memetic GA", lambda s: make_ga(s, local_search=HillClimbingLocalSearch(max_steps=10, top_k=3))),
            ],
        ),
    ]

    for slug, title, configs in factors:
        print(f"\n--- {title} ---")
        reports = [run_multi_seed_experiment(lbl, fn, seeds=n_seeds) for lbl, fn in configs]
        print(format_summary_table(reports))
        save_reports_csv(reports, OUT_DIR / f"d4_{slug}.csv")

        # For convergence plots, exclude Steady-State when its iteration axis (780) differs from generational (65)
        conv_reports = [r for r in reports if "Steady-State" not in r.label]
        plot_multi_seed_convergence(
            conv_reports,
            title=f"{title} ({n_seeds} Seeds, ±1 Std)",
            ylabel="System ID MSE [Minimization]",
            log_scale=True,
            save_path=OUT_DIR / f"d4_{slug}_convergence.png",
        )
        plot_fitness_boxplots(
            reports,
            title=f"{title} — Final MSE ({n_seeds} Seeds)",
            ylabel="Final Best MSE",
            save_path=OUT_DIR / f"d4_{slug}_boxplot.png",
        )

        if slug == "8_ga_variants":
            aga_report = next(r for r in reports if "Adaptive" in r.label)
            plot_adaptive_dynamics(
                aga_report.results[0],
                title="B1 System ID: Adaptive GA Dynamics (Seed 0)",
                save_path=OUT_DIR / "d4_adaptive_dynamics.png",
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Domain B (D3 + D4) Experimental Suite")
    parser.add_argument("--seeds", type=int, default=15, help="Independent random seeds per config (15–30 recommended)")
    args = parser.parse_args()

    run_b1_noise_robustness(args.seeds)
    run_b2_pid_optimization(args.seeds)
    run_d4_eight_factor_study(args.seeds)
    print(f"\nAll Domain B tables (CSV) and figures (PNG) saved to: {OUT_DIR.resolve()}")


if __name__ == "__main__":
    main()