"""Лабораторная 3: векторизация, классификация, поиск BM25, темы LDA.

Запуск из каталога ``text-analysis``::

    .venv/bin/python lab3/run.py

Вход — очищенный и лемматизированный корпус лабы 1 (``artifacts/shared/``):
сквозная задача курса требует переиспользовать результат, а не чистить заново.
Классификация, поиск и темы кешируются в ``artifacts/lab3`` каждый по отдельности,
поэтому повторный запуск не переобучает модели.
"""

from __future__ import annotations

import functools
import json
import sys
import time
from collections.abc import Sequence
from itertools import chain
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.textkit import plots  # noqa: E402
from src.textkit.corpus import ensure_content_tokens, ensure_lemma_tokens, iter_lemma_tokens  # noqa: E402
from src.textkit.evaluate import score_model  # noqa: E402
from src.textkit.search import InvertedIndex, analyze_query, bm25_scores_naive  # noqa: E402
from src.textkit.topics import (  # noqa: E402
    BoWCorpus,
    build_dictionary,
    coherence_cv,
    dominant_topics,
    load_lda,
    train_lda,
)

ART = ROOT / "artifacts" / "lab3"
ART.mkdir(parents=True, exist_ok=True)

MIN_DF = 5            # порог словаря: слово не менее чем в 5 документах train
VAL_SHARE = 0.15      # доля train под подбор гиперпараметров
NB_ALPHAS = [0.01, 0.03, 0.1, 0.3, 1.0]
LR_C = [1, 4, 16, 64, 256]   # 256 добавлено, чтобы оптимум был внутри сетки: за ним качество падает
K_GRID = [5, 10, 15, 20, 25, 30, 40, 50, 75, 100]   # 40–100 добавлены: на 30 C_v ещё росла
STABILITY_K = [20, 30, 40]   # соседние K с претензией на оптимум — перепроверяются другими зернами
STABILITY_SEEDS = [7, 2024]
LDA_PASSES = 5
COHERENCE_DOCS = 20_000   # подвыборка для C_v: метрика дорогая, устойчива раньше полного корпуса
PROBE_DOCS = 30_000       # подвыборка для сопоставления тем LDA с метками тем
QUERIES = [
    "нефтяные компании подняли цены на бензин",
    "сборная по футболу вышла в финал чемпионата мира",
    "открылась выставка картин в музее",
]


def log(step: str, start: float, **extra) -> None:
    elapsed = time.time() - start
    suffix = " ".join(f"{k}={v}" for k, v in extra.items())
    print(f"[{step}] {elapsed:6.1f} c  {suffix}", flush=True)


def read_lines(path: Path) -> list[str]:
    with open(path, encoding="utf-8") as handle:
        return handle.read().splitlines()


def load_split(split: str) -> tuple[list[str], np.ndarray, pd.DataFrame]:
    """Содержательные леммы, темы и заголовки выборки — в порядке строк корпуса."""
    texts = read_lines(ensure_content_tokens(split))
    frame = pd.read_parquet(ROOT / "artifacts" / "lab1" / f"clean_{split}.parquet", columns=["topic", "title", "clean"])
    if len(texts) != len(frame):
        raise SystemExit(f"{split}: {len(texts)} строк токенов и {len(frame)} документов")
    return texts, frame["topic"].to_numpy(), frame


def csr_mb(matrix) -> float:
    """Память под разреженную матрицу в МиБ."""
    return round((matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes) / 2**20, 1)


# ------------------------------------------------------------ векторизация
def step_vectorization(train: tuple, test: tuple, metrics: dict):
    """Раздел 1 отчёта: мешок слов и TF-IDF, fit только на train."""
    start = time.time()
    train_texts, y_train, _ = train
    test_texts, _, _ = test
    tokens_test = sum(len(text.split()) for text in test_texts)
    tokens_train = sum(len(text.split()) for text in train_texts)

    # Размерность задаёт словарь, а не способ взвешивания: при одинаковых
    # параметрах у мешка слов и TF-IDF он совпадает, поэтому таблицу
    # конфигураций достаточно посчитать на CountVectorizer.
    configs = []
    for min_df, ngram in [(1, (1, 1)), (2, (1, 1)), (5, (1, 1)), (10, (1, 1)), (20, (1, 1)), (5, (1, 2))]:
        counter = CountVectorizer(min_df=min_df, ngram_range=ngram, dtype=np.uint32)
        counts = counter.fit_transform(train_texts)
        kept = counter.transform(test_texts).sum()
        configs.append(
            {
                "min_df": min_df,
                "ngram": list(ngram),
                "features": int(counts.shape[1]),
                "tokens_kept_test": round(float(kept / tokens_test), 4),
                "nnz_train": int(counts.nnz),
                "mb_train": csr_mb(counts),
            }
        )
        del counts, counter

    bag = CountVectorizer(min_df=MIN_DF, dtype=np.float32)
    X_bag_train = bag.fit_transform(train_texts)
    X_bag_test = bag.transform(test_texts)

    tfidf = TfidfVectorizer(min_df=MIN_DF, sublinear_tf=True)
    X_train = tfidf.fit_transform(train_texts)
    X_test = tfidf.transform(test_texts)
    if bag.vocabulary_ != tfidf.vocabulary_:
        raise SystemExit("словари мешка слов и TF-IDF разошлись — сравнение размерности некорректно")

    names = tfidf.get_feature_names_out()
    idf = tfidf.idf_
    doc_freq = np.bincount(X_bag_train.indices, minlength=len(names))

    def describe(matrix) -> dict:
        hist, edges = np.histogram(np.diff(matrix.indptr), bins=24)
        return {
            "features": int(matrix.shape[1]),
            "nnz": int(matrix.nnz),
            "mb": csr_mb(matrix),
            "nnz_per_doc": round(float(matrix.nnz / matrix.shape[0]), 1),
            "density": float(matrix.nnz / (matrix.shape[0] * matrix.shape[1])),
            "nnz_hist": [int(v) for v in hist],
            "nnz_hist_edges": [float(v) for v in edges],
        }

    # Самые частые слова корпуса и самые редкие среди «настоящих» (не реже
    # чем в 100 документах): так видны оба конца шкалы IDF без скрейперского мусора.
    common = np.argsort(idf)[:10]
    specific = np.flatnonzero(doc_freq >= 100)[np.argsort(-idf[doc_freq >= 100])[:10]]

    # Один тестовый документ: что дают сырые частоты и что даёт TF-IDF.
    example_id = int(np.flatnonzero(test[1] == "Спорт")[3])
    row_bag = X_bag_test[example_id].toarray().ravel()
    row_tfidf = X_test[example_id].toarray().ravel()
    example = {
        "doc_id": example_id,
        "title": str(test[2]["title"].iloc[example_id]),
        "tokens": len(test_texts[example_id].split()),
        "top_bag": [[str(names[i]), float(row_bag[i])] for i in np.argsort(-row_bag)[:10]],
        "top_tfidf": [[str(names[i]), round(float(row_tfidf[i]), 4)] for i in np.argsort(-row_tfidf)[:10]],
    }

    metrics["vectorization"] = {
        "docs_train": len(train_texts),
        "docs_test": len(test_texts),
        "tokens_train": tokens_train,
        "tokens_test": tokens_test,
        "configs": configs,
        # Словарь у мешка слов и TF-IDF общий, поэтому доля отброшенных токенов одна.
        "tokens_dropped_train": round(1.0 - float(X_bag_train.sum()) / tokens_train, 4),
        "tokens_dropped_test": round(1.0 - float(X_bag_test.sum()) / tokens_test, 4),
        "bag": describe(X_bag_train),
        "tfidf": describe(X_train),
        "bag_test": {"nnz": int(X_bag_test.nnz), "mb": csr_mb(X_bag_test)},
        "tfidf_test": {"nnz": int(X_test.nnz), "mb": csr_mb(X_test)},
        "most_common": [
            [str(names[i]), round(float(idf[i]), 3), round(float(doc_freq[i] / len(train_texts)), 4)]
            for i in common
        ],
        "most_specific": [
            [str(names[i]), round(float(idf[i]), 3), int(doc_freq[i])] for i in specific
        ],
        "example": example,
        "class_counts": {str(k): int(v) for k, v in zip(*np.unique(y_train, return_counts=True))},
    }
    plots.plot_vectorization(metrics, ART / "fig_vectorization.png")
    log(
        "1. Векторизация",
        start,
        признаков=X_train.shape[1],
        nnz=X_train.nnz,
        МБ=metrics["vectorization"]["tfidf"]["mb"],
    )
    return X_train, X_test, tfidf


# --------------------------------------------------------- классификация
def validation_scores(model, X_val, y_val: np.ndarray, labels: list[str]) -> dict:
    """Качество на validation: macro F1, F1 по классам и доли ответов.

    Одного macro F1 мало, чтобы объяснить, почему конфигурация хуже: F1 по
    классам показывает, где именно теряется качество.
    """
    predicted = model.predict(X_val)
    f1 = precision_recall_fscore_support(y_val, predicted, labels=labels, average=None, zero_division=0)[2]
    share = np.bincount(np.searchsorted(labels, predicted), minlength=len(labels)) / len(predicted)
    return {
        "val_macro_f1": round(float(f1.mean()), 4),
        "val_per_class_f1": {label: round(float(value), 4) for label, value in zip(labels, f1)},
        "val_predicted_share": {label: round(float(value), 4) for label, value in zip(labels, share)},
    }


def contributions(model, names: np.ndarray, row, class_index: int, top: int = 8) -> list[list]:
    """Слова документа с наибольшим вкладом в оценку класса: вес × значение."""
    values = row.toarray().ravel()
    filled = np.flatnonzero(values)
    scores = model.coef_[class_index, filled] * values[filled]
    best = filled[np.argsort(-scores)[:top]]
    return [
        [str(names[i]), round(float(values[i]), 3), round(float(model.coef_[class_index, i]), 3)]
        for i in best
    ]


def collect_errors(model, X_test, y_test, labels: list[str], frame: pd.DataFrame, names: np.ndarray) -> list[dict]:
    """По одной ошибке на каждый истинный класс.

    Берётся самая частая пара «истинный → предсказанный» класс этого
    класса, а внутри неё — самый уверенный ошибочный ответ: именно такие
    ошибки показывают систематическую границу тем, а не случайные промахи.
    """
    proba = model.predict_proba(X_test)
    predicted = model.predict(X_test)
    wrong = np.flatnonzero(predicted != y_test)
    class_index = {label: i for i, label in enumerate(model.classes_)}

    errors = []
    for label in labels:
        mask = y_test[wrong] == label
        if not mask.any():
            continue
        targets, counts = np.unique(predicted[wrong[mask]], return_counts=True)
        target = targets[np.argmax(counts)]
        pair = wrong[mask & (predicted[wrong] == target)]
        pick = pair[np.argmax(proba[pair].max(axis=1))]
        errors.append(
            {
                "doc_id": int(pick),
                "title": str(frame["title"].iloc[pick]),
                "text": str(frame["clean"].iloc[pick])[:600],
                "true": str(label),
                "predicted": str(target),
                "proba": {
                    str(c): round(float(p), 3) for c, p in zip(model.classes_, proba[pick])
                },
                "for_predicted": contributions(model, names, X_test[pick], class_index[target]),
                "for_true": contributions(model, names, X_test[pick], class_index[label]),
            }
        )
    return errors


def step_classification(train: tuple, test: tuple, X_train, X_test, vectorizer, metrics: dict) -> None:
    """Разделы 2–3 отчёта: балансировка, macro-метрики, матрица ошибок, разбор ошибок."""
    start = time.time()
    cache = ART / "classification.json"
    if cache.exists():
        metrics.update(json.loads(cache.read_text(encoding="utf-8")))
        best = max(metrics["models"], key=lambda name: metrics["models"][name]["macro_f1"])
        log("2. Классификация (из кэша)", start, лучшая=best, макро_f1=metrics["models"][best]["macro_f1"])
        return

    _, y_train, _ = train
    _, y_test, test_frame = test
    labels = sorted(set(y_train))
    result: dict = {"val_share": VAL_SHARE, "baselines": {}, "tuning": {}, "models": {}, "errors": []}

    # Эталон «без модели»: accuracy самой частой темы и есть та цифра, которая
    # выглядит прилично, пока не посмотри на macro-метрики.
    for strategy in ("most_frequent", "stratified"):
        dummy = DummyClassifier(strategy=strategy, random_state=42).fit(X_train, y_train)
        result["baselines"][strategy] = score_model(y_test, dummy.predict(X_test), labels)

    fit_idx, val_idx = train_test_split(
        np.arange(len(y_train)), test_size=VAL_SHARE, stratify=y_train, random_state=42
    )
    uniform = [1.0 / len(labels)] * len(labels)
    nb_grid = []
    for alpha in NB_ALPHAS:
        for prior in ("learned", "uniform"):
            model = MultinomialNB(alpha=alpha, class_prior=None if prior == "learned" else uniform)
            model.fit(X_train[fit_idx], y_train[fit_idx])
            nb_grid.append({"alpha": alpha, "prior": prior, **validation_scores(model, X_train[val_idx], y_train[val_idx], labels)})

    lr_grid = []
    for C in LR_C:
        for weights in (None, "balanced"):
            model = LogisticRegression(C=C, class_weight=weights, max_iter=1000, random_state=42)
            model.fit(X_train[fit_idx], y_train[fit_idx])
            lr_grid.append(
                {
                    "C": C,
                    "class_weight": weights or "none",
                    **validation_scores(model, X_train[val_idx], y_train[val_idx], labels),
                    "iterations": int(model.n_iter_.max()),
                }
            )
    result["tuning"] = {"nb": nb_grid, "lr": lr_grid}
    best_nb = max(nb_grid, key=lambda row: row["val_macro_f1"])
    best_lr = max(lr_grid, key=lambda row: row["val_macro_f1"])
    log("   подбор гиперпараметров", start, nb=best_nb, lr=best_lr)

    # Финальные модели переобучаются на всём train с найденными параметрами.
    models = {}
    for name, make, params in [
        (
            "nb",
            lambda: MultinomialNB(alpha=best_nb["alpha"], class_prior=None if best_nb["prior"] == "learned" else uniform),
            best_nb,
        ),
        (
            "lr",
            lambda: LogisticRegression(C=best_lr["C"], class_weight=None if best_lr["class_weight"] == "none" else "balanced", max_iter=1000, random_state=42),
            best_lr,
        ),
    ]:
        tick = time.time()
        model = make().fit(X_train, y_train)
        entry = {"params": params, "fit_seconds": round(time.time() - tick, 1), "train_docs": int(len(y_train))}
        entry.update(score_model(y_test, model.predict(X_test), labels))
        result["models"][name] = entry
        models[name] = model

    result["errors"] = collect_errors(
        models["lr"], X_test, y_test, labels, test_frame, vectorizer.get_feature_names_out()
    )
    result["seconds"] = round(time.time() - start, 1)
    cache.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics.update(result)

    plots.plot_classification(metrics, ART / "fig_classification.png")
    plots.plot_confusion(metrics, ART / "fig_confusion.png")
    log(
        "2. Классификация",
        start,
        nb=metrics["models"]["nb"]["macro_f1"],
        lr=metrics["models"]["lr"]["macro_f1"],
        большинства=metrics["baselines"]["most_frequent"]["accuracy"],
    )


# -------------------------------------------------------- поиск по индексу
class FileDocs(Sequence):
    """Документы корпуса по номеру, читаемые из файла, — для самопроверки индекса.

    Наивная реализация BM25 не должна пользоваться индексом, поэтому токены
    она берёт прямо из файла лемм, а не из постингов.
    """

    def __init__(self, paths: list[Path]) -> None:
        self.starts: list[tuple[int, int]] = []
        for number, path in enumerate(paths):
            with open(path, "rb") as handle:
                position = 0
                for line in handle:
                    self.starts.append((number, position))
                    position += len(line)
        self.handles = [open(path, "rb") for path in paths]

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> list[str]:
        number, position = self.starts[index]
        handle = self.handles[number]
        handle.seek(position)
        return handle.readline().decode("utf-8").split()

    def close(self) -> None:
        for handle in self.handles:
            handle.close()


def step_search(metrics: dict) -> None:
    """Разделы 4–5 отчёта: инвертированный индекс по всему корпусу и BM25."""
    start = time.time()
    cache = ART / "search.json"
    if cache.exists():
        metrics["search"] = json.loads(cache.read_text(encoding="utf-8"))
        log("3. Индекс и BM25 (из кэша)", start, постингов=metrics["search"]["index"]["postings"])
        return

    lemma_paths = [ensure_lemma_tokens("train"), ensure_lemma_tokens("test")]
    index_path = ART / "index.npz"
    build_note = ART / "index_build.json"  # время сборки переживает перезапуски: сам индекс кешируется
    if index_path.exists():
        index = InvertedIndex.load(index_path)
        build_seconds = json.loads(build_note.read_text(encoding="utf-8"))["seconds"] if build_note.exists() else None
    else:
        tick = time.time()
        index = InvertedIndex.build(chain.from_iterable(iter_lemma_tokens(p) for p in lemma_paths))
        build_seconds = round(time.time() - tick, 1)
        index.save(index_path)
        build_note.write_text(json.dumps({"seconds": build_seconds}), encoding="utf-8")

    docs = pd.concat(
        [pd.read_parquet(ROOT / "artifacts" / "lab1" / f"clean_{s}.parquet", columns=["topic", "title"]) for s in ("train", "test")],
        ignore_index=True,
    )
    if len(docs) != index.n_docs:
        raise SystemExit(f"индекс на {index.n_docs} документах, а в корпусе {len(docs)}")
    with open(lemma_paths[0], encoding="utf-8") as handle:
        n_train = sum(1 for _ in handle)
    splits = np.array(["train"] * n_train + ["test"] * (index.n_docs - n_train), dtype=object)

    doc_freq = np.diff(index.offsets)
    frequent = np.argsort(-doc_freq)[:10]
    result = {
        "index": {
            "docs": index.n_docs,
            "terms": index.n_terms,
            "postings": index.n_postings,
            "mb": round(index.nbytes / 2**20, 1),
            "avg_doc_len": round(index.avgdl, 1),
            "postings_per_doc": round(index.n_postings / index.n_docs, 1),
            "hapax_terms": int((doc_freq == 1).sum()),
            "hapax_share": round(float((doc_freq == 1).mean()), 4),
            "top_df": [[index.terms[i], int(doc_freq[i])] for i in frequent],
            "build_seconds": build_seconds,
            "k1": index.k1,
            "b": index.b,
        },
        "queries": [],
        "sensitivity": [],
    }

    reference = FileDocs(lemma_paths)
    try:
        for query in QUERIES:
            terms = analyze_query(query)
            scores = index.score_all(terms)
            naive = bm25_scores_naive(reference, terms)
            hits = int((naive > 0).sum())
            take = min(10, hits)
            top_index = [doc for doc, _ in index.search(terms, top_k=take)]
            top_naive = list(np.argsort(-naive, kind="stable")[:take])
            with_all = int(functools.reduce(np.intersect1d, [index.postings(term)[0] for term in sorted(set(terms))]).size)
            # Сколько слов запроса есть в каждом документе топ-5: видно, что
            # наверх выходят полные совпадения, хотя формула их не требует.
            posting_sets = {term: set(index.postings(term)[0].tolist()) for term in set(terms) if index.postings(term) is not None}
            result["queries"].append(
                {
                    "query": query,
                    "terms": terms,
                    # Частота и IDF каждого слова запроса: ими объясняется,
                    # что делает с выдачей выключенное насыщение частоты.
                    "term_stats": [
                        [term, int(doc_freq[index.vocab[term]]), round(float(index.idf[index.vocab[term]]), 3)]
                        for term in terms
                    ],
                    "hits": int((scores > 0).sum()),
                    "docs_with_all_terms": int(with_all),
                    "top5": [
                        {
                            "doc": int(doc),
                            "split": str(splits[doc]),
                            "topic": str(docs["topic"].iloc[doc]),
                            "title": str(docs["title"].iloc[doc]),
                            "score": round(float(value), 4),
                            "found": sum(1 for term, posting in posting_sets.items() if doc in posting),
                        }
                        for doc, value in index.search(terms, top_k=5)
                    ],
                    "check": {
                        "top10_equal": top_index == top_naive,
                        "max_abs_diff": float(np.abs(scores - naive).max()),
                    },
                }
            )
            log(f"   запрос «{query}»", start, совпадений=int((scores > 0).sum()), все_слова=int(with_all))

            # Зачем в формуле k1 и b: сравнение топ-5 с вариантом, где один
            # из параметров выключен. Пересечение показывает, насколько
            # параметр меняет выдачу, а средняя длина документов — в чью
            # сторону сдвигается ранжирование.
            base_top = [doc for doc, _ in index.search(terms, top_k=5)]
            variants = [("Okapi BM25 (k1 = 1.5, b = 0.75)", None, None),
                        ("без насыщения частоты (k1 = 0)", 0.0, None),
                        ("без нормировки длины (b = 0)", None, 0.0)]
            for label, k1, b in variants:
                top = base_top if k1 is None and b is None else [doc for doc, _ in index.search(terms, top_k=5, k1=k1, b=b)]
                result["sensitivity"].append(
                    {
                        "query": query,
                        "variant": label,
                        "overlap_top5": len(set(top) & set(base_top)),
                        "mean_len_top5": round(float(index.doc_len[top].mean()), 1),
                        "top1": str(docs["title"].iloc[top[0]]),
                    }
                )
    finally:
        reference.close()

    result["seconds"] = round(time.time() - start, 1)
    cache.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics["search"] = result
    log("3. Индекс и BM25", start, документов=index.n_docs, терминов=index.n_terms, постингов=index.n_postings)


# -------------------------------------------------------------------- LDA
def step_lda(train_texts: list[str], y_train: np.ndarray, metrics: dict) -> None:
    """Разделы 6–7 отчёта: выбор числа тем по когерентности и их интерпретация."""
    start = time.time()
    cache = ART / "lda.json"
    if cache.exists():
        metrics["lda"] = json.loads(cache.read_text(encoding="utf-8"))
        log("4. LDA (из кэша)", start, тем=metrics["lda"]["best_k"])
        return
    # Проверяется до запуска, а не после получаса обучения: значения K для
    # проверки устойчивости обязаны входить в основную сетку, иначе их не с чем
    # сравнивать — с базовым зерном.
    outside = [k for k in STABILITY_K if k not in K_GRID]
    if outside:
        raise SystemExit(f"STABILITY_K содержит значения вне K_GRID: {outside}")

    path = ensure_content_tokens("train")
    dictionary = build_dictionary(path)
    bow = BoWCorpus(path, dictionary)
    label_names, label_index = np.unique(y_train, return_inverse=True)

    rng = np.random.default_rng(42)
    filled = np.flatnonzero(np.array([bool(text) for text in train_texts]))
    coherence_texts = [train_texts[i].split() for i in sorted(rng.choice(filled, size=min(COHERENCE_DOCS, len(filled)), replace=False))]
    log("   словарь LDA", start, слов=len(dictionary), документов=len(bow), когерентность_на=len(coherence_texts))

    grid = []
    for k in K_GRID:
        per_k = ART / f"lda_k{k}.json"
        if per_k.exists():
            grid.append(json.loads(per_k.read_text(encoding="utf-8")))
            log(f"   LDA K={k} (из кэша)", start, c_v=grid[-1]["c_v"])
            continue
        tick = time.time()
        model = train_lda(bow, k, passes=LDA_PASSES)
        c_v, per_topic = coherence_cv(model, coherence_texts, dictionary)
        model.save(str(ART / f"lda_k{k}.model"))
        # log_perplexity у gensim — нижняя оценка правдоподобия на слово
        # (отрицательное число); перплексия — экспонента от неё с обратным знаком.
        entry = {
            "k": k,
            "c_v": round(c_v, 4),
            "c_v_per_topic": [round(v, 4) for v in per_topic],
            # На train перплексия падает с ростом K всегда — поэтому по ней
            # число тем не выбирают; хранится как иллюстрация.
            "perplexity_train": round(float(np.exp(-model.log_perplexity(bow))), 2),
            "seconds": round(time.time() - tick, 1),
        }
        per_k.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        grid.append(entry)
        log(f"   LDA K={k}", start, c_v=entry["c_v"], перплексия=entry["perplexity_train"], секунд=entry["seconds"])

    # Устойчивость выбора: C_v зависит от начальной инициализации, и разница
    # между соседними K может быть того же порядка, что этот разброс. Для трёх
    # K с претензией на оптимум когерентность пересчитывается на других зернах
    # (модели не сохраняются — нужна только сама оценка).
    stability_cache = ART / "lda_stability.json"
    if stability_cache.exists():
        stability = json.loads(stability_cache.read_text(encoding="utf-8"))
    else:
        stability = []
        for k in STABILITY_K:
            for seed in STABILITY_SEEDS:
                c_v, _ = coherence_cv(train_lda(bow, k, passes=LDA_PASSES, seed=seed), coherence_texts, dictionary)
                stability.append({"k": k, "seed": seed, "c_v": round(c_v, 4)})
                log(f"   устойчивость K={k}, зерно {seed}", start, c_v=stability[-1]["c_v"])
        stability_cache.write_text(json.dumps(stability, ensure_ascii=False, indent=2), encoding="utf-8")

    best_k = max(grid, key=lambda entry: entry["c_v"])["k"]
    best = next(entry for entry in grid if entry["k"] == best_k)
    model = load_lda(ART / f"lda_k{best_k}.model")

    # Тема против размеченной темы: у доминирующих документов темы смотрим,
    # какие метки у них стоят. Так видно, какие темы LDA нашла сам.
    probe_ids = rng.choice(np.arange(len(train_texts)), size=min(PROBE_DOCS, len(train_texts)), replace=False)
    probes = [dictionary.doc2bow(train_texts[i].split()) for i in probe_ids]
    keep = np.array([bool(b) for b in probes])
    dominant = dominant_topics(model, [b for b in probes if b])
    crosstab = np.zeros((best_k, len(label_names)), dtype=np.int64)
    for topic, i in zip(dominant, probe_ids[keep]):
        crosstab[topic, label_index[i]] += 1

    topics = []
    for topic_id in range(best_k):
        row = crosstab[topic_id]
        total = int(row.sum())
        top = [[word, round(float(weight), 4)] for word, weight in model.show_topic(topic_id, topn=10)]
        topics.append(
            {
                "id": topic_id,
                "top": top,
                "words": [word for word, _ in top],
                "c_v": best["c_v_per_topic"][topic_id],
                "dominant_docs": total,
                "dominant_share": round(total / len(dominant), 4),
                "labels": {str(name): round(float(row[j] / total), 3) if total else 0.0 for j, name in enumerate(label_names)},
            }
        )

    metrics["lda"] = {
        "vocab_size": len(dictionary),
        "docs": len(bow),
        "no_below": 20,
        "no_above": 0.3,
        "passes": LDA_PASSES,
        "coherence_docs": len(coherence_texts),
        "grid": grid,
        "best_k": best_k,
        "stability": stability,
        "topics": topics,
        "labels": [str(name) for name in label_names],
        "label_crosstab": crosstab.tolist(),
        "probe_docs": int(keep.sum()),
        "seconds": round(time.time() - start, 1),
    }
    cache.write_text(json.dumps(metrics["lda"], ensure_ascii=False, indent=2), encoding="utf-8")

    plots.plot_coherence(metrics, ART / "fig_coherence.png")
    plots.plot_topics(metrics, ART / "fig_topics.png")
    log("4. LDA", start, лучшая_K=best_k, c_v=best["c_v"])


def main() -> None:
    metrics: dict = {"dataset": "lenta-ru compact, лемматизированный корпус лаб 1"}
    train = load_split("train")
    test = load_split("test")
    X_train, X_test, vectorizer = step_vectorization(train, test, metrics)
    step_classification(train, test, X_train, X_test, vectorizer, metrics)
    del X_train, X_test
    step_search(metrics)
    step_lda(train[0], train[1], metrics)

    (ART / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\nГотово. Артефакты в {ART}")


if __name__ == "__main__":
    main()
