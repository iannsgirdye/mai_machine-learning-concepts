from math import ceil
from numbers import Integral, Real

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted


def find_best_split(feature_vector, target_vector, *, min_samples_leaf=1):
    """Return candidate thresholds, their scores, and the best threshold and score.

    The score is the negative weighted Gini impurity of the two children.
    Targets are binary. If there is no valid split, the arrays are empty
    and both best values are None.
    """
    values = np.asarray(feature_vector, dtype=float)
    targets = np.asarray(target_vector)
    if values.ndim != 1 or targets.shape != values.shape:
        raise ValueError("Feature and target must be vectors of the same length")
    if not np.isfinite(values).all():
        raise ValueError("A numerical feature must contain finite values")

    order = np.argsort(values, kind="stable")
    sorted_values = values[order]
    boundaries = np.flatnonzero(sorted_values[:-1] < sorted_values[1:]) + 1
    n = values.size
    boundaries = boundaries[
        (boundaries >= min_samples_leaf) & (n - boundaries >= min_samples_leaf)
    ]
    if boundaries.size == 0:
        return np.empty(0), np.empty(0), None, None

    lower = sorted_values[boundaries - 1]
    upper = sorted_values[boundaries]
    thresholds = lower / 2 + upper / 2
    # Keep the two groups distinct when the midpoint rounds up to upper.
    thresholds = np.clip(thresholds, lower, np.nextafter(upper, lower))

    sorted_targets = targets[order]
    cumulative_count = np.cumsum(sorted_targets == sorted_targets[0])
    n_left = boundaries
    n_right = n - n_left
    count_left = cumulative_count[boundaries - 1].astype(float)
    count_right = cumulative_count[-1] - count_left
    other_left = n_left - count_left
    other_right = n_right - count_right

    # For each child, H = 2 * p_0 * p_1. Apply the two size weights.
    numerator = count_left * other_left * n_right + count_right * other_right * n_left
    ginis = -2 * numerator / (float(n) * n_left * n_right)
    best = np.argmax(ginis)
    return thresholds, ginis, thresholds[best], ginis[best]


def _sample_limit(value, minimum, n_samples, name):
    if value is None:
        return minimum
    if isinstance(value, Integral) and value >= minimum:
        return int(value)
    if isinstance(value, Real) and not isinstance(value, Integral) and 0 < value <= 1:
        return max(minimum, ceil(value * n_samples))
    raise ValueError(f"{name} must be an integer >= {minimum} or a fraction in (0, 1]")


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def _fit_node(self, sub_X, sub_y, node, depth, min_samples_split, min_samples_leaf):
        n = sub_y.size
        positives = np.count_nonzero(sub_y)
        can_split = (
            0 < positives < n
            and (self.max_depth is None or depth < self.max_depth)
            and n >= max(min_samples_split, 2 * min_samples_leaf)
        )
        feature_best = None
        gini_best = -np.inf

        if can_split:
            for feature, feature_type in enumerate(self.feature_types):
                feature_vector = sub_X[:, feature]
                ordered_categories = None
                if feature_type == "categorical":
                    categories, codes = np.unique(feature_vector, return_inverse=True)
                    category_counts = np.bincount(codes)
                    positive_counts = np.bincount(codes, weights=sub_y)
                    order = np.argsort(positive_counts / category_counts, kind="stable")
                    ordered_categories = categories[order]
                    rank = np.empty_like(order)
                    rank[order] = np.arange(order.size)
                    feature_vector = rank[codes]
                else:
                    feature_vector = feature_vector.astype(float, copy=False)

                _, _, threshold, gini = find_best_split(
                    feature_vector, sub_y, min_samples_leaf=min_samples_leaf
                )
                if threshold is not None and gini > gini_best:
                    feature_best = feature
                    threshold_best = threshold
                    gini_best = gini
                    values_best = feature_vector
                    categories_best = ordered_categories

        if feature_best is None:
            node["type"] = "terminal"
            node["class"] = int(2 * positives > n)
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if categories_best is None:
            node["threshold"] = threshold_best
        else:
            left_ranks = np.arange(categories_best.size) <= threshold_best
            node["categories_split"] = frozenset(categories_best[left_ranks].tolist())

        left = values_best <= threshold_best
        right = ~left
        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(
            sub_X[left], sub_y[left], node["left_child"], depth + 1,
            min_samples_split, min_samples_leaf,
        )
        self._fit_node(
            sub_X[right], sub_y[right], node["right_child"], depth + 1,
            min_samples_split, min_samples_leaf,
        )

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            value = x[node["feature_split"]]
            if "categories_split" in node:
                go_left = value in node["categories_split"]
            else:
                go_left = float(value) <= node["threshold"]

            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X, y = check_X_y(X, y, dtype=None)
        if len(self.feature_types) != X.shape[1] or any(
            kind not in ("real", "categorical") for kind in self.feature_types
        ):
            raise ValueError("Specify 'real' or 'categorical' for each feature")

        classes, labels = np.unique(y, return_inverse=True)
        if classes.size > 2:
            raise ValueError("DecisionTree supports binary classification")

        if self.max_depth is not None and (
            not isinstance(self.max_depth, Integral) or self.max_depth < 1
        ):
            raise ValueError("max_depth must be a positive integer or None")

        min_samples_split = _sample_limit(self.min_samples_split, 2, len(y), "min_samples_split")
        min_samples_leaf = _sample_limit(self.min_samples_leaf, 1, len(y), "min_samples_leaf")
        tree = {}
        self._fit_node(X, labels, tree, 0, min_samples_split, min_samples_leaf)
        self._tree = tree
        self.n_features_in_ = X.shape[1]
        self.classes_ = classes
        return self

    def predict(self, X):
        check_is_fitted(self)
        X = check_array(X, dtype=None)
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} features, got {X.shape[1]}")

        indices = np.fromiter(
            (self._predict_node(x, self._tree) for x in X), dtype=np.intp, count=len(X)
        )
        return self.classes_[indices]
