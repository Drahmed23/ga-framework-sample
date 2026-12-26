from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy import signal

from chromosomes import Chromosome, RealChromosome
from problems.base import Problem


def _trapezoid(y: np.ndarray, dt: np.ndarray) -> float:
    """NumPy 1.x & 2.x compatible trapezoidal integration."""
    return float(np.sum(0.5 * (y[:-1] + y[1:]) * dt))


@dataclass
class PIDResponseMetrics:
    """Closed-loop performance and constraint metrics for a PID gain vector [Kp, Ki, Kd]."""

    stable: bool
    t: np.ndarray
    y: np.ndarray
    iae: float
    itae: float
    overshoot_pct: float
    settling_time: float
    steady_state_error: float


class PIDControllerProblem(Problem):
    """Constrained PID gain optimization [Kp, Ki, Kd] for a second-order plant.

    Plant:       G_p(s) = b / (s^2 + a1*s + a0)
    Controller:  C(s)   = Kp + Ki/s + Kd*s
    Closed-loop: T(s)   = b*(Kd*s^2 + Kp*s + Ki) / (s^3 + (a1 + b*Kd)*s^2 + (a0 + b*Kp)*s + b*Ki)

    Minimizes IAE or ITAE subject to:
      1. Closed-loop asymptotic stability (Routh-Hurwitz: c2, c1, c0 > 0 and c2*c1 > c0)
      2. Maximum percent overshoot <= max_overshoot_pct
      3. 2% settling time <= max_settling_time
    """

    minimize = True

    def __init__(
        self,
        plant_b: float = 1.0,
        plant_a1: float = 1.2,
        plant_a0: float = 1.0,
        criterion: str = "itae",
        max_overshoot_pct: float = 10.0,
        max_settling_time: float = 4.0,
        lower_bounds: tuple[float, float, float] = (0.05, 0.05, 0.0),
        upper_bounds: tuple[float, float, float] = (20.0, 20.0, 10.0),
        t_end: float = 10.0,
        n_points: int = 250,
        overshoot_weight: float = 2.0,
        settling_weight: float = 5.0,
        instability_penalty: float = 1000.0,
    ):
        if criterion not in ("iae", "itae"):
            raise ValueError("criterion must be 'iae' or 'itae'.")
        self.plant_b = float(plant_b)
        self.plant_a1 = float(plant_a1)
        self.plant_a0 = float(plant_a0)
        self.criterion = criterion
        self.max_overshoot_pct = float(max_overshoot_pct)
        self.max_settling_time = float(max_settling_time)
        self.lower_bounds = np.asarray(lower_bounds, dtype=np.float64)
        self.upper_bounds = np.asarray(upper_bounds, dtype=np.float64)
        self.t = np.linspace(0.0, t_end, n_points)
        self._dt = np.diff(self.t)
        self.t_end = float(t_end)
        self.overshoot_weight = float(overshoot_weight)
        self.settling_weight = float(settling_weight)
        self.instability_penalty = float(instability_penalty)

    def simulate(self, kp: float, ki: float, kd: float) -> PIDResponseMetrics:
        """Compute exact closed-loop unit-step response and performance indices."""
        b, a1, a0 = self.plant_b, self.plant_a1, self.plant_a0
        c2 = a1 + b * kd
        c1 = a0 + b * kp
        c0 = b * ki

        # Exact Routh-Hurwitz stability check for s^3 + c2*s^2 + c1*s + c0
        routh_margin = c2 * c1 - c0
        if c2 <= 1e-6 or c1 <= 1e-6 or c0 <= 1e-6 or routh_margin <= 1e-6:
            return PIDResponseMetrics(
                stable=False,
                t=self.t,
                y=np.zeros_like(self.t),
                iae=self.t_end * 10.0,
                itae=0.5 * (self.t_end**2) * 10.0,
                overshoot_pct=100.0,
                settling_time=self.t_end,
                steady_state_error=1.0,
            )

        # Fast exact state-space modal step response with SciPy fallback for repeated roots
        A = np.array(
            [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-c0, -c1, -c2]],
            dtype=np.float64,
        )
        eigvals, V = np.linalg.eig(A)
        if np.any(np.real(eigvals) >= -1e-7) or np.linalg.cond(V) > 1e8:
            _, y = signal.step(([b * kd, b * kp, b * ki], [1.0, c2, c1, c0]), T=self.t)
            y = np.asarray(y, dtype=np.float64)
        else:
            x_ss = np.array([1.0 / c0, 0.0, 0.0], dtype=np.complex128)
            coeffs = np.linalg.solve(V, x_ss)
            C = np.array([b * ki, b * kp, b * kd], dtype=np.complex128)
            weights = (C @ V) * coeffs
            y = 1.0 - np.real(np.exp(np.outer(self.t, eigvals)) @ weights)

        e = 1.0 - y
        abs_e = np.abs(e)
        iae = _trapezoid(abs_e, self._dt)
        itae = _trapezoid(self.t * abs_e, self._dt)
        overshoot_pct = float(max(0.0, (float(np.max(y)) - 1.0) * 100.0))

        outside_band = np.where(np.abs(y - 1.0) > 0.02)[0]
        settling_time = float(self.t[outside_band[-1]]) if len(outside_band) > 0 else 0.0
        ss_err = float(abs(1.0 - y[-1]))

        return PIDResponseMetrics(
            stable=True,
            t=self.t,
            y=y,
            iae=iae,
            itae=itae,
            overshoot_pct=overshoot_pct,
            settling_time=settling_time,
            steady_state_error=ss_err,
        )

    def open_loop_step(self) -> np.ndarray:
        """Return the uncontrolled plant's unit-step response for baseline plotting."""
        _, y = signal.step(([self.plant_b], [1.0, self.plant_a1, self.plant_a0]), T=self.t)
        return np.asarray(y, dtype=np.float64)

    def create_random_chromosome(self, rng: np.random.Generator) -> RealChromosome:
        genes = rng.uniform(self.lower_bounds, self.upper_bounds)
        return RealChromosome(genes, self.lower_bounds, self.upper_bounds)

    def is_feasible(self, chromosome: Chromosome) -> bool:
        if not isinstance(chromosome, RealChromosome) or not chromosome.is_valid():
            return False
        m = self.simulate(*chromosome.genes.tolist())
        return (
            m.stable
            and m.overshoot_pct <= self.max_overshoot_pct
            and m.settling_time <= self.max_settling_time
        )

    def penalty(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, RealChromosome):
            raise TypeError("PIDControllerProblem expects a RealChromosome.")
        m = self.simulate(*chromosome.genes.tolist())
        if not m.stable:
            return self.instability_penalty

        pen = 0.0
        if m.overshoot_pct > self.max_overshoot_pct:
            pen += self.overshoot_weight * (m.overshoot_pct - self.max_overshoot_pct)
        if m.settling_time > self.max_settling_time:
            pen += self.settling_weight * (m.settling_time - self.max_settling_time)
        return float(pen)

    def evaluate(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, RealChromosome):
            raise TypeError("PIDControllerProblem expects a RealChromosome.")
        m = self.simulate(*chromosome.genes.tolist())
        return m.itae if self.criterion == "itae" else m.iae