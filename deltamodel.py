import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone


def circular_delta(target, current):
    return (target - current + 180) % 360 - 180


class DeltaModel(BaseEstimator, RegressorMixin):
    def __init__(self, estimator, base_col, circular=False, lo=None, hi=None):
        self.estimator = estimator
        self.base_col = base_col 
        self.circular = circular 
        self.lo = lo
        self.hi = hi

    def fit(self, X, y):
        base = X[self.base_col].to_numpy(dtype=float)
        y = np.asarray(y, dtype=float)
        delta = circular_delta(y, base) if self.circular else y - base
        self.estimator_ = clone(self.estimator).fit(X, delta)
        return self

    def predict(self, X):
        base = X[self.base_col].to_numpy(dtype=float)
        pred = base + self.estimator_.predict(X)
        if self.circular:
            return pred % 360
        if self.lo is not None or self.hi is not None:
            pred = np.clip(pred, self.lo, self.hi)
        return pred



