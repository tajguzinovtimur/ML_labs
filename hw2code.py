import numbers

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


def _split_candidates(feature_vector, target_vector):
    x = np.asarray(feature_vector, dtype=float)
    y = np.asarray(target_vector, dtype=np.int64)
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]

    # Порог допустим только между различными соседними значениями.
    positions = np.flatnonzero(x[:-1] < x[1:])
    thresholds = x[positions] / 2 + x[positions + 1] / 2
    left_size = positions + 1
    right_size = len(x) - left_size

    # Префиксные суммы позволяют получить числа объектов класса 1
    # сразу для всех порогов за один проход по отсортированной выборке.
    cumulative = np.cumsum(y)
    left_positive = cumulative[positions]
    right_positive = cumulative[-1] - left_positive if len(x) else np.array([], dtype=int)
    left_negative = left_size - left_positive
    right_negative = right_size - right_positive

    if not len(thresholds):
        return thresholds, np.array([], dtype=float), left_size

    # Q = - (|L| H(L) + |R| H(R)) / n,
    # H = 2 p(1-p) для бинарной классификации.
    ginis = -2.0 / len(x) * (
        left_positive * left_negative / left_size
        + right_positive * right_negative / right_size
    )
    return thresholds, ginis, left_size


def _best_index(ginis):
    # При численно равных значениях выбираем первый, т.е. меньший порог.
    return int(np.flatnonzero(np.isclose(ginis, ginis.max(), rtol=0, atol=1e-14))[0])


def find_best_split(feature_vector, target_vector):
    """
    Найти все допустимые пороги и значения отрицательной взвешенной
    неоднородности Джини для бинарных меток 0/1.

    Возвращает thresholds, ginis, threshold_best, gini_best.
    Для постоянного признака: пустые массивы и два None.
    При равенстве оценок выбирается минимальный порог.
    """
    thresholds, ginis, _ = _split_candidates(feature_vector, target_vector)
    if thresholds.size == 0:
        return thresholds, ginis, None, None
    best = _best_index(ginis)
    return thresholds, ginis, float(thresholds[best]), float(ginis[best])


class DecisionTree(ClassifierMixin, BaseEstimator):
    """Бинарное решающее дерево с критерием Джини.

    Вещественные признаки: пороговое разбиение.
    Категориальные: упорядочивание категорий по доле класса 1 в узле.
    Неизвестная при обучении узла категория: класс большинства узла.
    """

    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        if any(feature_type not in ("real", "categorical") for feature_type in feature_types):
            raise ValueError("There is unknown feature type")
        # Параметры конструктора не изменяются — это нужно sklearn.clone.
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self._tree = {}
        self._feature_types = feature_types
        self._max_depth = max_depth
        self._min_samples_split = min_samples_split
        self._min_samples_leaf = min_samples_leaf

    @staticmethod
    def _sample_limit(value, n_samples, default, minimum, name):
        if value is None:
            return default
        if isinstance(value, numbers.Integral) and not isinstance(value, bool):
            if value < minimum:
                raise ValueError(f"{name} must be >= {minimum}")
            return int(value)
        if isinstance(value, numbers.Real) and 0 < value <= 1:
            return max(minimum, int(np.ceil(value * n_samples)))
        raise ValueError(f"Invalid value of {name}")

    def _fit_node(self, sub_X, sub_y, node, depth=0):
        n = len(sub_y)
        majority = int(np.argmax(np.bincount(sub_y, minlength=len(self.classes_))))
        node["class"] = self.classes_[majority]
        node["n_samples"] = n

        # Сначала проверяем условия останова (в т.ч. бонусные ограничения).
        if (
            np.all(sub_y == sub_y[0])
            or n < self._min_split
            or n < 2 * self._min_leaf
            or (self.max_depth is not None and depth >= self.max_depth)
        ):
            node["type"] = "terminal"
            return

        feature_best = threshold_best = split_best = categories_best = known_best = None
        gini_best = -np.inf

        for feature in range(sub_X.shape[1]):
            feature_type = self.feature_types[feature]
            column = sub_X[:, feature]

            if feature_type == "real":
                feature_vector = column.astype(float)
            else:
                categories, inverse = np.unique(column, return_inverse=True)
                if len(categories) < 2:
                    continue

                # Упорядочивание категорий по P(y=1 | category, node).
                counts = np.bincount(inverse)
                positive = np.bincount(inverse, weights=sub_y)
                order = np.argsort(positive / counts, kind="stable")
                ranks = np.empty(len(categories), dtype=int)
                ranks[order] = np.arange(len(categories))
                feature_vector = ranks[inverse]

            thresholds, ginis, left_sizes = _split_candidates(feature_vector, sub_y)
            allowed = (left_sizes >= self._min_leaf) & (n - left_sizes >= self._min_leaf)
            if not np.any(allowed):
                continue

            valid_indices = np.flatnonzero(allowed)
            best = valid_indices[_best_index(ginis[valid_indices])]
            gini = ginis[best]
            if feature_best is not None and gini <= gini_best + 1e-14:
                continue

            threshold = thresholds[best]
            feature_best = feature
            gini_best = gini
            threshold_best = float(threshold)
            split_best = feature_vector < threshold
            if feature_type == "categorical":
                categories_best = set(categories[ranks < threshold])
                known_best = set(categories)

        if feature_best is None:
            node["type"] = "terminal"
            return

        node["type"] = "nonterminal"
        node["feature_split"] = feature_best
        if self.feature_types[feature_best] == "real":
            node["threshold"] = threshold_best
        else:
            node["categories_split"] = categories_best
            node["known_categories"] = known_best

        node["left_child"], node["right_child"] = {}, {}
        self._fit_node(sub_X[split_best], sub_y[split_best], node["left_child"], depth + 1)
        self._fit_node(sub_X[~split_best], sub_y[~split_best], node["right_child"], depth + 1)

    def _predict_node(self, x, node):
        while node["type"] != "terminal":
            feature = node["feature_split"]
            if self.feature_types[feature] == "real":
                go_left = float(x[feature]) < node["threshold"]
            else:
                category = x[feature]
                if category not in node["known_categories"]:
                    return node["class"]
                go_left = category in node["categories_split"]
            node = node["left_child"] if go_left else node["right_child"]
        return node["class"]

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(y) == 0:
            raise ValueError("Expected a non-empty 2-D X and 1-D y with matching lengths")
        if X.shape[1] != len(self.feature_types):
            raise ValueError("feature_types length must match the number of columns")
        if not all(t in ("real", "categorical") for t in self.feature_types):
            raise ValueError("There is unknown feature type")
        if self.max_depth is not None and (
            not isinstance(self.max_depth, numbers.Integral)
            or isinstance(self.max_depth, bool) or self.max_depth < 0
        ):
            raise ValueError("max_depth must be a non-negative integer or None")

        self.classes_, encoded_y = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError("Only binary classification is supported")
        self.n_features_in_ = X.shape[1]
        self._min_split = self._sample_limit(
            self.min_samples_split, len(y), 2, 2, "min_samples_split"
        )
        self._min_leaf = self._sample_limit(
            self.min_samples_leaf, len(y), 1, 1, "min_samples_leaf"
        )
        self._tree = {}
        self._fit_node(X, encoded_y, self._tree)
        return self

    def predict(self, X):
        check_is_fitted(self, "classes_")
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != self.n_features_in_:
            raise ValueError("Invalid input shape")
        return np.array([self._predict_node(x, self._tree) for x in X],
                        dtype=self.classes_.dtype)

    def get_depth(self):
        check_is_fitted(self, "classes_")
        def depth(node):
            if node["type"] == "terminal":
                return 0
            return 1 + max(depth(node["left_child"]), depth(node["right_child"]))
        return depth(self._tree)

    def get_n_leaves(self):
        check_is_fitted(self, "classes_")
        def leaves(node):
            if node["type"] == "terminal":
                return 1
            return leaves(node["left_child"]) + leaves(node["right_child"])
        return leaves(self._tree)
