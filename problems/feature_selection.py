from __future__ import annotations

from typing import Any
import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_breast_cancer, make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from chromosomes import BinaryChromosome, Chromosome
from problems.base import Problem


class FeatureSelectionProblem(Problem):
    """Binary feature selection minimizing CV classification error + lambda * feature_ratio."""

    minimize = True

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        estimator: Any | None = None,
        lambda_penalty: float = 0.05,
        cv_folds: int = 5,
        test_size: float = 0.25,
        random_state: int = 42,
    ):
        if X.ndim != 2 or X.shape[1] < 2:
            raise ValueError("X must be a 2D array with at least 2 features.")
        self.num_features = int(X.shape[1])
        self.lambda_penalty = float(lambda_penalty)
        self.random_state = random_state

        # Hold out a clean test set that the GA NEVER sees during evolution
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=random_state
        )

        self.estimator = estimator or make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=500, random_state=random_state),
        )
        self.cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        self._eval_cache: dict[bytes, float] = {}

    @classmethod
    def from_breast_cancer(
        cls,
        lambda_penalty: float = 0.05,
        cv_folds: int = 5,
        random_state: int = 42,
    ) -> FeatureSelectionProblem:
        """Load the built-in 30-feature Breast Cancer Wisconsin dataset (offline)."""
        data = load_breast_cancer()
        return cls(
            data.data,
            data.target,
            lambda_penalty=lambda_penalty,
            cv_folds=cv_folds,
            random_state=random_state,
        )

    @classmethod
    def from_synthetic(
        cls,
        n_samples: int = 300,
        n_features: int = 25,
        n_informative: int = 6,
        lambda_penalty: float = 0.05,
        cv_folds: int = 5,
        random_state: int = 42,
    ) -> FeatureSelectionProblem:
        """Generate a synthetic classification dataset with noisy redundant features."""
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=n_informative,
            n_redundant=4,
            random_state=random_state,
        )
        return cls(
            X,
            y,
            lambda_penalty=lambda_penalty,
            cv_folds=cv_folds,
            random_state=random_state,
        )

    def create_random_chromosome(self, rng: np.random.Generator) -> BinaryChromosome:
        genes = rng.integers(0, 2, size=self.num_features, dtype=np.int8)
        if not np.any(genes):
            genes[int(rng.integers(0, self.num_features))] = 1
        return BinaryChromosome(genes)

    def is_feasible(self, chromosome: Chromosome) -> bool:
        return isinstance(chromosome, BinaryChromosome) and bool(np.any(chromosome.genes))

    def penalty(self, chromosome: Chromosome) -> float:
        # Penalize empty feature subset cleanly without crashing sklearn
        return 10.0 if not self.is_feasible(chromosome) else 0.0

    def evaluate(self, chromosome: Chromosome) -> float:
        if not isinstance(chromosome, BinaryChromosome):
            raise TypeError("FeatureSelectionProblem expects a BinaryChromosome.")
        if not np.any(chromosome.genes):
            return 1.0  # worst possible classification error; penalty() adds 10.0 on top

        key = chromosome.genes.tobytes()
        if key in self._eval_cache:
            return self._eval_cache[key]

        selected = chromosome.genes.astype(bool)
        X_sub = self.X_train[:, selected]
        scores = cross_val_score(clone(self.estimator), X_sub, self.y_train, cv=self.cv)
        cv_error = 1.0 - float(np.mean(scores))
        feature_ratio = float(np.sum(selected)) / self.num_features
        objective = cv_error + self.lambda_penalty * feature_ratio

        self._eval_cache[key] = objective
        return objective

    def evaluate_subset_metrics(self, mask: np.ndarray) -> dict[str, float]:
        """Compute CV accuracy, held-out test accuracy, and feature count for reporting."""
        selected = np.asarray(mask, dtype=bool)
        if not np.any(selected):
            return {"cv_accuracy": 0.0, "test_accuracy": 0.0, "num_selected": 0.0, "reduction_pct": 100.0}

        X_tr = self.X_train[:, selected]
        X_te = self.X_test[:, selected]
        cv_acc = float(np.mean(cross_val_score(clone(self.estimator), X_tr, self.y_train, cv=self.cv)))

        model = clone(self.estimator)
        model.fit(X_tr, self.y_train)
        test_acc = float(model.score(X_te, self.y_test))
        count = int(np.sum(selected))
        return {
            "cv_accuracy": cv_acc,
            "test_accuracy": test_acc,
            "num_selected": float(count),
            "reduction_pct": 100.0 * (1.0 - count / self.num_features),
        }

    def baseline_all_features(self) -> dict[str, float]:
        """Evaluate the baseline classifier trained on all features."""
        return self.evaluate_subset_metrics(np.ones(self.num_features, dtype=bool))