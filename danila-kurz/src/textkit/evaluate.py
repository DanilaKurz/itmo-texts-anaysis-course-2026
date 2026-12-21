"""Оценка классификации: одна функция метрик для всех лаб.

Чтобы модели лаб 3 и 4 сравнивались в одной таблице без оговорок, accuracy,
macro-метрики и матрица ошибок считаются одним и тем же кодом на одних и тех
же порядках классов.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def score_model(y_true: np.ndarray, y_pred: np.ndarray, labels: list[str]) -> dict:
    """Accuracy, macro-метрики, метрики по классам и матрица ошибок.

    Macro-усреднение считает каждый класс равноправным: редкий «Бизнес» входит
    в среднее с тем же весом, что и «Экономика», которой в десять раз больше.
    """
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    return {
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "macro_precision": round(float(precision.mean()), 4),
        "macro_recall": round(float(recall.mean()), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "per_class": {
            label: {
                "precision": round(float(p), 4),
                "recall": round(float(r), 4),
                "f1": round(float(f), 4),
                "support": int(s),
            }
            for label, p, r, f, s in zip(labels, precision, recall, f1, support)
        },
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Только macro F1 — для перебора гиперпараметров и контроля по эпохам."""
    return float(
        precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)[2]
    )


def class_prior(code: np.ndarray, classes: int) -> np.ndarray:
    """Доли классов в выборке — априорные вероятности P(y)."""
    return np.bincount(code, minlength=classes) / len(code)


def logit_adjustment(
    logits: np.ndarray, target_prior: np.ndarray, sample_prior: np.ndarray | None = None,
    strength: float = 1.0,
) -> np.ndarray:
    """Приводит априорные вероятности классов модели к целевым без переобучения.

    Модель, обученная на сбалансированной выборке или с весами, обратными
    частоте класса, считает все темы равновероятными: взвешенные потери — это
    то же, что среднее по классам. В корпусе же «Бизнес» в десять раз реже
    «Экономики», и такая модель завышает частоту редкого класса. К логитам
    добавляется логарифм отношения целевой априорной вероятности к той, на
    которой модель училась (по умолчанию — равномерной), умноженный на
    ``strength``: 1.0 — точная коррекция, 0.0 — без коррекции.
    """
    if sample_prior is None:
        sample_prior = np.full(logits.shape[1], 1.0 / logits.shape[1])
    return logits + strength * (np.log(target_prior) - np.log(sample_prior))


# Сила коррекции: 0 — оставить выходы модели как есть, 1 — точная коррекция.
PRIOR_STRENGTHS = [0.0, 0.25, 0.5, 0.75, 1.0]


def select_prior_strength(
    val_logits: np.ndarray, y_val: np.ndarray, target_prior: np.ndarray,
    strengths: list[float] | None = None,
) -> dict:
    """Выбирает на validation силу коррекции априорных вероятностей.

    Точная коррекция (``strength = 1``) оптимальна для accuracy, но не для
    macro F1: она возвращает редкому классу его настоящую частоту, и полнота
    по нему падает. Метрика вознаграждает повышенную чувствительность к
    редкому классу, поэтому оптимум обычно между нулём и единицей. Решение
    принимается только на validation: test в нём не участвует.

    Returns:
        dict: ``strength`` — выбранное значение, ``val_grid`` — пары «сила,
        macro F1 на validation» для всей сетки.
    """
    strengths = PRIOR_STRENGTHS if strengths is None else strengths
    # Метки приходят именами, а столбцы логитов пронумерованы по порядку
    # отсортированных имён — приводим метки к тем же номерам.
    names = np.unique(y_val)
    code = np.searchsorted(names, y_val)
    grid = []
    for strength in strengths:
        prediction = logit_adjustment(val_logits, target_prior, strength=strength).argmax(axis=1)
        grid.append([strength, round(macro_f1(code, prediction), 4)])
    best = max(grid, key=lambda row: row[1])
    return {"strength": best[0], "val_macro_f1": best[1], "val_grid": grid}
