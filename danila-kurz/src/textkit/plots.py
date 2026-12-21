"""Функции отрисовки всех графиков курса в едином стиле.

Каждая функция принимает словарь метрик (как в ``artifacts/lab*/metrics.json``)
и путь для сохранения PNG. Это позволяет перерисовывать графики без повторного
запуска пайплайнов: сценарий ``scripts/make_figures.py`` делает ровно это.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

from src.textkit.style import (
    BLUE_RAMP,
    C_BLUE,
    C_CORAL,
    C_LAV,
    C_PEACH,
    C_SAND,
    C_TEAL,
    GRID,
    INK,
    MUTED,
    PALETTE,
    SOFT,
    caption,
    frame,
    grouped_hbars,
    hbars,
    new_figure,
    vbars,
)

# ---------------------------------------------------------------- лаба 1

def plot_eda(metrics: dict, df: pd.DataFrame | None, out: Path) -> None:
    """Три панели: классы, длины документов, топ-30 токенов."""
    fig = new_figure(11.5, 4.3)

    # Классы.
    ax1 = fig.add_subplot(1, 3, 1)
    topics = list(metrics["classes"].keys())
    values = list(metrics["classes"].values())
    ax1.set_title("Документы по темам", pad=12)
    hbars(ax1, topics, values, colors=PALETTE[: len(topics)])

    # Длины в словах.
    ax2 = fig.add_subplot(1, 3, 2)
    ax2.set_title("Длина документов, слов", pad=12)
    lengths = df["text"].str.split().str.len() if df is not None else []
    counts, edges = np.histogram(lengths, bins=60, range=(0, 600))
    width = edges[1] - edges[0]
    for edge, count in zip(edges[:-1], counts):
        if count <= 0:
            continue
        patch = FancyBboxPatch(
            (edge, 0), width * 0.92, count,
            boxstyle="round,pad=0,rounding_size=2.2",
            mutation_scale=1.0,
            facecolor=C_BLUE,
            edgecolor="none",
            alpha=0.9,
        )
        ax2.add_patch(patch)
    frame(ax2)
    ax2.set_yscale("log")
    ax2.set_ylim(0.9, None)
    ax2.set_xlim(0, 620)
    ax2.set_xlabel("слов в документе")
    ax2.set_ylabel("документов (лог)")
    median = float(lengths.median()) if len(lengths) else 0
    ax2.axvline(median, color=C_PEACH, linewidth=1.6, linestyle="--")
    ax2.text(median + 12, ax2.get_ylim()[1] * 0.75, f"медиана {median:.0f}",
             color=C_PEACH, fontsize=9, fontweight="bold")

    # Топ-30 токенов.
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.set_title("Топ-30 токенов", pad=12)
    rows = metrics["stopwords"]["top30"][:30]
    hbars(ax3, [w for w, _ in reversed(rows)], [c for _, c in reversed(rows)],
          color=C_PEACH)

    fig.tight_layout(rect=(0, 0.045, 1, 1))
    caption(fig, "Lenta.ru News Dataset, обучающая выборка (165 143 документа)")
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_noise(metrics: dict, out: Path) -> None:
    """Доля документов с каждым типом шума, лог-шкала."""
    systemic = {"number", "quote", "dash", "multi_space", "url",
                "invisible_space", "newline"}
    noise = metrics["noise"]
    rows = sorted(noise.items(), key=lambda kv: -kv[1]["share"])

    fig = new_figure(11.5, 4.3)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title("Шум в корпусе: доля документов с каждым типом", pad=12)
    labels = [name for name, _ in rows]
    values = [v["share"] * 100 for _, v in rows]
    colors = [C_BLUE if name in systemic else C_SAND for name in labels]
    hbars(ax, labels, values, colors=colors, log=True, value_fmt="{:.2f}%",
          value_offset_frac=0.12)
    ax.set_xlabel("% документов (лог-шкала)")
    from matplotlib.patches import Patch
    # Легенда — над графиком, в две колонки: внутри осей она наезжает на бары.
    ax.legend(
        handles=[Patch(color=C_BLUE, label="системный шум"),
                 Patch(color=C_SAND, label="редкие типы")],
        loc="upper left", bbox_to_anchor=(0.0, 1.14), ncol=2,
        frameon=False, fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.045, 1, 0.90))
    caption(fig, "Измерено на train теми же регулярками, которыми ведётся очистка")
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_vocab(metrics: dict, out: Path) -> None:
    """Размер словаря до и после нормализации."""
    vocab = metrics["vocab"]
    fig = new_figure(7.6, 4.0)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title("Словарь до и после нормализации", pad=12)
    vbars(
        ax,
        ["без нормализации", "стемминг", "лемматизация"],
        [vocab["raw"], vocab["stem"], vocab["lemma"]],
        colors=[C_BLUE, C_TEAL, C_PEACH],
    )
    ax.set_ylabel("уникальных токенов")
    # Проценты — внутри баров, чтобы не спорить с числами над ними.
    # Тёмный текст: белый на светлых пастельных барах теряет контраст.
    for i, key in enumerate(("stem", "lemma")):
        ax.text(
            i + 1, vocab[key] * 0.42,
            f"−{round((1 - vocab[f'{key}_ratio']) * 100)} %",
            ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=INK,
        )
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    caption(fig, "Один и тот же корпус train, порог частоты одинаковый")
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_ppl(metrics: dict, out: Path) -> None:
    """Перплексия на тесте: без сглаживания и с двумя методами."""
    lm = metrics["lm"]
    unseen = lm["unseen_bigram_share"]
    fig = new_figure(8.4, 4.0)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title("Перплексия биграммной модели на тесте", pad=12)

    bars = [("Kneser-Ney", lm["perplexity_kneser_ney"], C_BLUE),
            ("Add-k (k=0.01)", lm["perplexity_add_k"], C_PEACH)]
    for i, (name, value, color) in enumerate(bars):
        patch = FancyBboxPatch(
            (0, i - 0.3), value, 0.6,
            boxstyle="round,pad=0,rounding_size=0.3",
            mutation_scale=1.0, facecolor=color, edgecolor="none", alpha=0.95,
        )
        ax.add_patch(patch)
        ax.text(value + 22, i, f"{value:.0f}", va="center", ha="left",
                fontsize=9, color=INK, fontweight="bold")

    patch = FancyBboxPatch(
        (0, 2 - 0.3), lm["perplexity_add_k"] * 0.4, 0.6,
        boxstyle="round,pad=0,rounding_size=0.3",
        mutation_scale=1.0, facecolor="none", edgecolor=C_CORAL,
        linewidth=1.4, linestyle="--",
    )
    ax.add_patch(patch)
    ax.text(lm["perplexity_add_k"] * 0.4 + 22, 2, "∞", va="center", ha="left",
            fontsize=11, color=C_CORAL, fontweight="bold")
    ax.text(0, 2.62, f"без сглаживания: {unseen * 100:.1f} % тестовых биграмм "
                     f"имеют нулевую вероятность, поэтому перплексия не определена",
            va="bottom", fontsize=8.8, color=C_CORAL)

    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels([n for n, _, _ in bars] + ["без сглаживания"])
    frame(ax)
    ax.set_ylim(-0.75, 3.05)
    ax.set_xlim(0, lm["perplexity_add_k"] * 1.45)
    ax.set_xlabel("перплексия (меньше — лучше)")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- лаба 2

def plot_pos(metrics: dict, out: Path) -> None:
    """Доля частей речи в корпусе и по темам."""
    pos = metrics["pos"]
    order = [p for p, _ in sorted(pos["share"].items(), key=lambda kv: -kv[1])]
    order = order[:9]

    fig = new_figure(11.5, 4.6)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_title("Части речи в корпусе", pad=12)
    hbars(ax1, [p for p in reversed(order)],
          [pos["share"][p] * 100 for p in reversed(order)],
          color=C_BLUE, value_fmt="{:.1f}%")
    ax1.set_xlabel("% токенов")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_title("Доля частей речи по темам", pad=12)
    topics = sorted(pos["by_topic_share"])
    matrix = [[pos["by_topic_share"][t].get(p, 0) * 100 for p in order]
              for t in topics]
    image = ax2.imshow(matrix, aspect="auto", cmap=BLUE_RAMP)
    ax2.set_xticks(range(len(order)), order, rotation=40, ha="right", fontsize=8.5)
    ax2.set_yticks(range(len(topics)), topics, fontsize=9)
    for i in range(len(topics)):
        for j in range(len(order)):
            value = matrix[i][j]
            ax2.text(j, i, f"{value:.1f}", ha="center", va="center",
                     fontsize=7.6, color=INK if value < 14 else "white")
    for side in ("top", "right", "bottom", "left"):
        ax2.spines[side].set_visible(False)
    ax2.tick_params(length=0)
    fig.colorbar(image, ax=ax2, shrink=0.75, pad=0.02)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    caption(fig, "Подвыборка 50 000 документов, 9.1 млн токенов; доли в %")
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_pairs(metrics: dict, out: Path) -> None:
    """Топ-12 пар обоих типов."""
    pairs = metrics["pairs"]
    fig = new_figure(11.5, 4.6)

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_title("«Субъект + действие»", pad=12)
    rows = pairs["subject_verb_top20"][:12]
    hbars(ax1, [f"{a} — {b}" for a, b, _ in reversed(rows)],
          [c for _, _, c in reversed(rows)], color=C_TEAL)
    ax1.set_xlabel("частота в 20 тыс. документов")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_title("«Существительное + прилагательное»", pad=12)
    rows = pairs["noun_adj_top20"][:12]
    hbars(ax2, [f"{a} — {b}" for a, b, _ in reversed(rows)],
          [c for _, _, c in reversed(rows)], color=C_LAV)
    ax2.set_xlabel("частота в 20 тыс. документов")

    fig.tight_layout(rect=(0, 0.045, 1, 1))
    caption(fig, "Пары извлечены обходом дерева зависимостей (nsubj и amod)")
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- лаба 3

MODEL_NAMES = {"nb": "Наивный Байес", "lr": "Логистическая регрессия"}
MODEL_COLORS = {"nb": C_PEACH, "lr": C_BLUE}


def _wrap(label: str) -> str:
    """Переносит длинное название темы на две строки — для подписей осей."""
    if len(label) <= 9 or " " not in label:
        return label
    head, _, tail = label.rpartition(" ")
    return f"{head}\n{tail}"


def plot_vectorization(metrics: dict, out: Path) -> None:
    """Размерность признакового пространства и заполненность векторов."""
    vec = metrics["vectorization"]
    fig = new_figure(11.5, 4.6)

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_title("Сколько признаков даёт словарь", pad=12)
    rows = list(reversed(vec["configs"]))
    labels = []
    for row in rows:
        kind = "уни- и биграммы" if tuple(row["ngram"]) == (1, 2) else "униграммы"
        labels.append(f"{kind}, min_df = {row['min_df']}")
    chosen = [row["min_df"] == 5 and tuple(row["ngram"]) == (1, 1) for row in rows]
    hbars(ax1, labels, [row["features"] for row in rows],
          colors=[C_PEACH if pick else C_BLUE for pick in chosen], log=True)
    ax1.set_xlabel("признаков (лог-шкала)")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_title("Сколько признаков активно в документе", pad=12)
    hist, edges = vec["tfidf"]["nnz_hist"], vec["tfidf"]["nnz_hist_edges"]
    width = edges[1] - edges[0]
    for count, left in zip(hist, edges[:-1]):
        if count <= 0:
            continue
        patch = FancyBboxPatch(
            (left + width * 0.04, 0), width * 0.92, count,
            boxstyle="round,pad=0,rounding_size=2.0", mutation_scale=1.0,
            facecolor=C_TEAL, edgecolor="none", alpha=0.95,
        )
        ax2.add_patch(patch)
    frame(ax2)
    # Пределы осей задаются явно: бары нарисованы заплатками, а matplotlib
    # не подгоняет видимые пределы осей под заплатки.
    ax2.set_xlim(0, edges[-1])
    ax2.set_ylim(0, max(hist) * 1.06)
    ax2.set_xlabel("ненулевых признаков в документе train")
    ax2.set_ylabel("документов")

    fig.tight_layout(rect=(0, 0.045, 1, 1))
    caption(fig, "Словарь построен только на train; персиковым — конфигурация отчёта")
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_classification(metrics: dict, out: Path) -> None:
    """Macro-метрики моделей против эталона и F1 по темам."""
    models, names, colors = metrics["models"], MODEL_NAMES, MODEL_COLORS
    keys = [("macro_f1", "Macro F1"), ("macro_recall", "Macro Recall"), ("macro_precision", "Macro Precision")]
    base = metrics["baselines"]["most_frequent"]

    fig = new_figure(11.5, 5.0)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_title("Качество на тесте", pad=34)
    grouped_hbars(
        ax1, [title for _, title in keys],
        [("Самый частый класс", [base[key] for key, _ in keys], C_SAND)]
        + [(names[key], [models[key][metric] for metric, _ in keys], colors[key]) for key in ("nb", "lr")],
    )
    ax1.set_xlim(0, 1.0)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_title("F1 по темам", pad=34)
    labels = list(reversed(list(models["lr"]["per_class"])))
    grouped_hbars(
        ax2, [_wrap(label) for label in labels],
        [(names[key], [models[key]["per_class"][label]["f1"] for label in labels], colors[key])
         for key in ("nb", "lr")],
    )
    ax2.set_xlim(0, 1.08)

    fig.tight_layout(rect=(0, 0.045, 1, 0.88))
    caption(fig, "Тестовая выборка, 41 286 документов; метрики макро-усреднены по пяти темам")
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_confusion(metrics: dict, out: Path) -> None:
    """Матрицы ошибок: доля документов истинной темы, отнесённых к каждой теме."""
    models = metrics["models"]
    fig = new_figure(11.5, 5.0)
    for position, key in enumerate(("nb", "lr"), start=1):
        ax = fig.add_subplot(1, 2, position)
        labels = list(models[key]["per_class"])
        matrix = np.array(models[key]["confusion"], dtype=float)
        matrix = matrix / matrix.sum(axis=1, keepdims=True) * 100
        ax.set_title(MODEL_NAMES[key], pad=12)
        image = ax.imshow(matrix, cmap=BLUE_RAMP, vmin=0, vmax=100)
        ax.set_xticks(range(len(labels)), [_wrap(label) for label in labels], rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(labels)), labels, fontsize=8.5)
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, f"{matrix[i, j]:.1f}", ha="center", va="center",
                        fontsize=8.5, color=INK if matrix[i, j] < 55 else "white")
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        ax.set_xlabel("предсказанная тема")
        if position == 1:
            ax.set_ylabel("истинная тема")
        fig.colorbar(image, ax=ax, shrink=0.8, pad=0.02, label="% документов темы")

    fig.tight_layout(rect=(0, 0.045, 1, 1))
    caption(fig, "Каждая строка — доля документов одной истинной темы (сумма 100 %)")
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_coherence(metrics: dict, out: Path) -> None:
    """Когерентность C_v и перплексия на train в зависимости от числа тем."""
    lda = metrics["lda"]
    grid = lda["grid"]
    ks = [row["k"] for row in grid]
    best = max(range(len(grid)), key=lambda i: grid[i]["c_v"])

    fig = new_figure(11.5, 4.3)

    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_title("Когерентность тем C_v", pad=12)
    values = [row["c_v"] for row in grid]
    ax1.plot(ks, values, color=C_BLUE, linewidth=2, marker="o", markersize=6,
             markerfacecolor="white", markeredgewidth=2)
    ax1.scatter([ks[best]], [values[best]], s=120, color=C_PEACH, zorder=5)
    ax1.annotate(f"K = {ks[best]}: {values[best]:.3f}", (ks[best], values[best]),
                 xytext=(8, 12), textcoords="offset points", fontsize=9.5, fontweight="bold", color=INK)
    # Те же K на других зернах: видно, какой разброс у самой оценки C_v.
    main_seed = {k: value for k, value in zip(ks, values)}
    if lda.get("stability"):
        other = [(row["k"], row["c_v"]) for row in lda["stability"] if row["k"] in main_seed]
        ax1.scatter([k for k, _ in other], [v for _, v in other], s=26, color=SOFT, zorder=4,
                    label="другие зерна инициализации")
        ax1.scatter([k for k, _ in other], [main_seed[k] for k, _ in other], s=26, color=SOFT, zorder=4)
        ax1.legend(loc="lower right", frameon=False, fontsize=8.5)
    frame(ax1)
    ax1.set_xticks(ks)
    ax1.set_xlabel("число тем K")
    ax1.set_ylabel("C_v (больше — лучше)")

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.set_title("Перплексия на train", pad=12)
    perplexities = [row["perplexity_train"] for row in grid]
    ax2.plot(ks, perplexities, color=C_TEAL, linewidth=2, marker="o", markersize=6,
             markerfacecolor="white", markeredgewidth=2)
    frame(ax2)
    ax2.set_xticks(ks)
    ax2.set_yscale("log")
    ax2.set_xlabel("число тем K")
    ax2.set_ylabel("перплексия (меньше — лучше, лог-шкала)")

    fig.tight_layout(rect=(0, 0.045, 1, 1))
    caption(fig, f"C_v посчитан на подвыборке из {lda['coherence_docs']} документов train")
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_topics(metrics: dict, out: Path) -> None:
    """Топ-5 слов каждой темы LDA."""
    topics = metrics["lda"]["topics"]
    columns = 5
    rows = math.ceil(len(topics) / columns)
    fig = new_figure(2.85 * columns, 2.15 * rows + 0.7)

    for position, topic in enumerate(topics, start=1):
        ax = fig.add_subplot(rows, columns, position)
        # Сверху — самое вероятное слово, поэтому порядок обратный; вероятности
        # переведены в проценты, чтобы радиус скругления был мал и по оси X.
        top = topic["top"][:5]
        labels = [word for word, _ in reversed(top)]
        values = [weight * 100 for _, weight in reversed(top)]
        for i, value in enumerate(values):
            patch = FancyBboxPatch(
                (0, i - 0.28), value, 0.56,
                boxstyle=f"round,pad=0,rounding_size={min(0.28, value / 2)}",
                mutation_scale=1.0, facecolor=C_BLUE, edgecolor="none", alpha=0.95,
            )
            ax.add_patch(patch)
        ax.set_yticks(range(len(labels)))
        ax.set_yticklabels(labels, fontsize=8)
        ax.set_ylim(-0.55, len(labels) - 0.45)
        ax.set_xlim(0, max(values) * 1.18)
        ax.set_xticks([round(max(values), 1)])
        ax.tick_params(axis="x", labelsize=7)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="y", length=0)
        ax.set_title(
            f"Тема {topic['id'] + 1} · {topic['dominant_share'] * 100:.0f} % док. · C_v {topic['c_v']:.2f}",
            pad=6, fontsize=9.5,
        )

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    caption(fig, "Длина бара — вероятность слова в теме, %; в заголовке доля документов train, где тема доминирует")
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- лаба 4

def _spread(x: np.ndarray, y: np.ndarray, gap: float, rounds: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Раздвигает подписи точек, чтобы они не ложились друг на друга.

    Подписи стартуют в своих точках и отталкиваются от соседей ближе ``gap``;
    слабое притяжение к точке не даёт подписи уйти далеко. Простая замена
    библиотеке adjustText: внешние зависимости в курс не добавляются.
    """
    angle = np.arange(len(x))
    home_x = x + 1e-6 * np.cos(angle) * (x.max() - x.min())
    home_y = y + 1e-6 * np.sin(angle) * (y.max() - y.min())
    px, py = home_x.copy(), home_y.copy()
    for _ in range(rounds):
        dx, dy = px[:, None] - px[None, :], py[:, None] - py[None, :]
        dist = np.sqrt(dx * dx + dy * dy) + 1e-9
        push = np.where(dist < gap, (gap - dist) / dist, 0.0)
        px = px + (push * dx).sum(axis=1) * 0.2 + (home_x - px) * 0.05
        py = py + (push * dy).sum(axis=1) * 0.2 + (home_y - py) * 0.05
    return px, py


def _duration(seconds: float) -> str:
    """Время в человекочитаемом виде для подписей на графиках."""
    if seconds < 10:
        return f"{seconds:.1f} с"
    if seconds < 120:
        return f"{seconds:.0f} с"
    if seconds < 5400:
        return f"{seconds / 60:.1f} мин"
    return f"{seconds / 3600:.1f} ч"


def plot_tsne(metrics: dict, out: Path) -> None:
    """Двумерная карта частотных слов: t-SNE и кластеры K-means по векторам."""
    info = metrics["word2vec"]["tsne"]
    x, y = np.array(info["x"]), np.array(info["y"])
    clusters = np.array(info["cluster"])
    label_x, label_y = _spread(x, y, gap=(x.max() - x.min()) * 0.05)

    fig = new_figure(14.0, 9.4)
    ax = fig.add_subplot(1, 1, 1)
    ax.set_title(f"t-SNE на {len(x)} самых частых содержательных словах", pad=12)
    ax.plot(np.vstack([x, label_x]), np.vstack([y, label_y]), color=SOFT, linewidth=0.4, alpha=0.7, zorder=2)
    for cluster in range(clusters.max() + 1):
        members = clusters == cluster
        ax.scatter(x[members], y[members], s=24, color=PALETTE[cluster % len(PALETTE)],
                   edgecolor="white", linewidth=0.6, zorder=3)
    for i, word in enumerate(info["words"]):
        ax.text(label_x[i], label_y[i], word, fontsize=6.4, color=INK, ha="center", va="center", zorder=4)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(False)
    ax.set_xticks([])
    ax.set_yticks([])
    pad_x, pad_y = (x.max() - x.min()) * 0.08, (y.max() - y.min()) * 0.08
    ax.set_xlim(min(x.min(), label_x.min()) - pad_x, max(x.max(), label_x.max()) + pad_x)
    ax.set_ylim(min(y.min(), label_y.min()) - pad_y, max(y.max(), label_y.max()) + pad_y)

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    caption(fig, "Цвет — кластер K-means по исходным 300-мерным векторам; линии ведут от точки к отодвинутой подписи")
    fig.savefig(out, dpi=140)
    plt.close(fig)


def plot_history(entries: list[tuple[str, dict]], out: Path) -> None:
    """Потери и macro F1 на train и validation по эпохам — по строке на модель."""
    fig = new_figure(11.5, 2.75 * len(entries) + 0.7)
    for row, (title, entry) in enumerate(entries):
        history = entry["history"]
        epochs = [point["epoch"] for point in history]
        panels = [
            ("потери", "train_loss", "val_loss", "log-loss"),
            ("macro F1", "train_f1", "val_f1", "macro F1"),
        ]
        for column, (metric, train_key, val_key, ylabel) in enumerate(panels):
            ax = fig.add_subplot(len(entries), 2, 2 * row + column + 1)
            ax.set_title(f"{title}: {metric}", pad=10, fontsize=11)
            ax.plot(epochs, [point[train_key] for point in history], color=C_BLUE, marker="o", markersize=5, label="train")
            ax.plot(epochs, [point[val_key] for point in history], color=C_PEACH, marker="o", markersize=5, label="validation")
            ax.axvline(entry["best_epoch"], color=C_CORAL, linestyle="--", linewidth=1.2)
            frame(ax)
            ax.set_xticks(epochs)
            ax.set_xlabel("эпоха")
            ax.set_ylabel(ylabel)
            if row == 0 and column == 0:
                ax.legend(loc="upper right", frameon=False, fontsize=8.5)

    fig.tight_layout(rect=(0, 0.04, 1, 1))
    caption(fig, "Метрики train посчитаны в режиме оценки; пунктир — лучшая эпоха по validation (взята для теста)")
    fig.savefig(out, dpi=140)
    plt.close(fig)


RNN_TITLES = {"static": "BiLSTM, статический эмбеддинг", "dynamic": "BiLSTM, обучаемый эмбеддинг"}
BERT_TITLES = {
    "rubert-tiny2": "ruBERT-tiny2, сбалансированная подвыборка",
    "rubert-tiny2-full": "ruBERT-tiny2, весь train",
    "rubert-base": "ruBERT-base-cased, сбалансированная подвыборка",
}


def plot_rnn_training(metrics: dict, out: Path) -> None:
    """Кривые обучения BiLSTM в двух режимах слоя Embedding."""
    modes = metrics["rnn"]["modes"]
    plot_history([(RNN_TITLES[mode], modes[mode]) for mode in ("static", "dynamic")], out)


def plot_bert_training(metrics: dict, out: Path) -> None:
    """Кривые fine-tuning трансформеров."""
    plot_history(
        [(BERT_TITLES.get(key, key), entry) for key, entry in metrics["bert"]["models"].items()], out
    )


def plot_benchmark(metrics: dict, out: Path) -> None:
    """Качество и цена: macro F1 и время обучения всех моделей курса."""
    rows = list(reversed(metrics["benchmark"]["rows"]))
    labels = [f"{row['model']} · {row['features']}" for row in rows]

    fig = new_figure(15.0, 5.4)
    ax1 = fig.add_subplot(1, 2, 1)
    ax1.set_title("Качество на тесте", pad=12)
    hbars(ax1, labels, [row["macro_f1"] for row in rows], color=C_BLUE, value_fmt="{:.3f}")
    ax1.set_xlim(0, 1.0)
    ax1.set_yticklabels(labels, fontsize=8)
    ax1.set_xlabel("macro F1")

    ax2 = fig.add_subplot(1, 2, 2, sharey=ax1)
    ax2.set_title("Цена: время обучения", pad=12)
    seconds = [row["fit_seconds"] for row in rows]
    hbars(ax2, labels, seconds, color=C_PEACH, log=True, value_fmt=" ")
    for i, (row, value) in enumerate(zip(rows, seconds)):
        # Оценка (время посчитано по эпохам без простоя) помечается знаком «≈».
        sign = "≈" if row.get("time_kind") == "estimate" else ""
        ax2.text(value * 1.15, i, sign + _duration(value), va="center", ha="left", fontsize=8.5, color=INK)
    ax2.tick_params(labelleft=False)
    ax2.set_xlabel("секунд (лог-шкала)")

    fig.tight_layout(rect=(0, 0.045, 1, 1))
    caption(fig, "Тестовая выборка, 41 286 документов; у нейросетей — время до ранней остановки")
    fig.savefig(out, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------- все сразу
ALL = {
    "lab1": [("fig_eda", plot_eda), ("fig_noise", plot_noise),
             ("fig_vocab", plot_vocab), ("fig_ppl", plot_ppl)],
    "lab2": [("fig_pos", plot_pos), ("fig_pairs", plot_pairs)],
    "lab3": [("fig_vectorization", plot_vectorization), ("fig_classification", plot_classification),
             ("fig_confusion", plot_confusion), ("fig_coherence", plot_coherence),
             ("fig_topics", plot_topics)],
    "lab4": [("fig_tsne", plot_tsne), ("fig_rnn_training", plot_rnn_training),
             ("fig_bert_training", plot_bert_training), ("fig_benchmark", plot_benchmark)],
}
