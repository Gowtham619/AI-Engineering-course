"""Solutions to the coding exercises for lesson 4.2."""
from __future__ import annotations

import numpy as np

from linear_logistic import LogisticRegression


def ridge_exact(x: np.ndarray, y: np.ndarray, l2: float) -> tuple[np.ndarray, float]:
    """Exercise 1: least squares with an L2 penalty on the weights (not the bias).

    Centring x and y removes the bias from the problem; then
    w = (X^T X + l2 * I)^-1 X^T y.
    """
    x_mean, y_mean = x.mean(axis=0), y.mean()
    xc, yc = x - x_mean, y - y_mean
    w = np.linalg.solve(xc.T @ xc + l2 * np.eye(x.shape[1]), xc.T @ yc)
    return w, float(y_mean - x_mean @ w)


def polynomial_features(x: np.ndarray, degree: int) -> np.ndarray:
    """Exercise 2: columns x, x^2, ..., x^degree for a one-dimensional input."""
    return np.column_stack([x ** d for d in range(1, degree + 1)])


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exercise 3: the fraction of the variance in y that the model explains.

    1 is perfect; 0 is no better than predicting the mean; negative is worse.
    """
    residual = np.sum((y_true - y_pred) ** 2)
    total = np.sum((y_true - y_true.mean()) ** 2)
    return float(1 - residual / total)


class OneVsRest:
    """Exercise 4: multi-class classification from binary classifiers.

    Train one "this class or not" model per class and predict the class whose
    model is most confident.
    """

    def fit(self, x: np.ndarray, y: np.ndarray, **kwargs) -> OneVsRest:
        self.classes_ = np.unique(y)
        self.models_ = [LogisticRegression().fit(x, (y == c).astype(float), **kwargs)
                        for c in self.classes_]
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        scores = np.column_stack([m.predict_proba(x) for m in self.models_])
        return self.classes_[scores.argmax(axis=1)]


def decision_boundary_x2(w: np.ndarray, b: float, x1: float) -> float:
    """Exercise 5: for a two-feature logistic model, the x2 at which p = 0.5 for a given x1.

    p = 0.5 exactly where the logit w1*x1 + w2*x2 + b is zero: a straight line.
    """
    return float(-(w[0] * x1 + b) / w[1])
