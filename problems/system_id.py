from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from chromosomes import Chromosome, RealChromosome
from problems.base import Problem


def simulate_second_order_step(
    t: np.ndarray,
    k: float,
    zeta: float,
    omega_n: float,
) -> np.ndarray:
    """Exact analytical unit-step response of G(s) = K / (s^2 + 2*zeta*wn*s + wn^2)."""
    dc_gain = k / (omega_n**2)

    if zeta < 1.0 - 1e-6:
        # Underdamped
        beta = np.sqrt(1.0 - zeta**2)
        omega_d = omega_n * beta
        envelope = np.exp(-zeta * omega_n * t)
        y = dc_gain * (1.0 - envelope * (np.cos(omega_d * t) + (zeta / beta) * np.sin(omega_d * t)))
    elif zeta > 1.0 + 1e-6:
        # Overdamped
        beta = np.sqrt(zeta**2 - 1.0)
        r1 = omega_n * (zeta - beta)
        r2 = omega_n * (zeta + beta)
        y = dc_gain * (
            1.0 - ((zeta + beta) * np.exp(-r1 * t) - (zeta - beta) * np.exp(-r2 * t)) / (2.0 * beta)
        )
    else:
        # Critically damped (zeta ~ 1)
        y = dc_gain * (1.0 - np.exp(-omega_n * t) * (1.0 + omega_n * t))

    return y


class SystemIdentificationProblem(Problem):
    """Identify [K, zeta, omega_n] of a second-order system by minimizing step-response MSE."""

    minimize = True

    def __init__(
        self,
        t: np.ndarray,
        y_measured: np.ndarray,
        lower_bounds: tuple[float, float, float] = (0.1, 0.05, 0.2),
        upper_bounds: tuple[float, float, float] = (20.0, 2.5, 10.0),
        true_params: tuple[float, float, float] | None = None,
    ):
        self.t = np.asarray(t, dtype=np.float64)
        self.y_measured = np.asarray(y_measured, dtype=np.float64)
        if self.t.shape != self.y_measured.shape:
            raise ValueError("t and y_measured must have identical shapes.")
        self.lower_bounds = np.asarray(lower_bounds, dtype=np.float64)
        self.upper_bounds = np.asarray(upper_bounds, dtype=np.float64)
        self.true_params = true_params

    @classmethod
    def synthetic(
        cls,
        true_params: tuple[float, float, float] = (5.0, 0.35, 2.5),
        noise_std: float = 0.02,
        n_points: int = 200,
        t_end: float = 10.0,
        seed: int = 42,
    ) -> SystemIdentificationProblem:
        """Create a synthetic noisy measurement benchmark for robustness studies."""
        rng = np.random.default_rng(seed)
        t = np.linspace(0.0, t_end, n_points)
        y_clean = simulate_second_order_step(t, *true_params)
        y_noisy = y_clean + rng.normal(0.0, noise_std, size=n_points) if noise_std > 0 else y_clean
        return cls(t=t, y_measured=y_noisy, true_params=true_params)

    def create_random_chromosome(self, rng: np.random.Generator) -> RealChromosome:
        genes = rng.uniform(self.lower_bounds, self.upper_bounds)
        return RealChromosome(genes, self.lower_bounds, self.upper_bounds)

    def evaluate(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, RealChromosome):
            raise TypeError("SystemIdentificationProblem expects a RealChromosome.")
        k, zeta, omega_n = chromosome.genes
        y_sim = simulate_second_order_step(self.t, float(k), float(zeta), float(omega_n))
        return float(np.mean((self.y_measured - y_sim) ** 2))

    def solve_with_scipy(
        self,
        x0: np.ndarray | None = None,
        seed: int = 42,
    ) -> tuple[np.ndarray, float, int]:
        """Compare against scipy.optimize.least_squares bounded nonlinear solver."""
        if x0 is None:
            rng = np.random.default_rng(seed)
            x0 = rng.uniform(self.lower_bounds, self.upper_bounds)

        def residuals(params: np.ndarray) -> np.ndarray:
            y_sim = simulate_second_order_step(self.t, float(params[0]), float(params[1]), float(params[2]))
            return self.y_measured - y_sim

        res = least_squares(residuals, x0, bounds=(self.lower_bounds, self.upper_bounds))
        mse = float(np.mean(res.fun**2))
        return np.asarray(res.x, dtype=np.float64), mse, int(res.nfev)