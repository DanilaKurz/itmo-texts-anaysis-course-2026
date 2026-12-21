"""Лабораторная 4: Word2Vec, mean pooling, BiLSTM, fine-tuning BERT, бенчмарк.

Запуск из каталога ``text-analysis``::

    .venv/bin/python lab4/run.py

Дообучение трансформеров — самый долгий шаг, его можно запускать отдельно и
по одной модели (остальные шаги не повторяются)::

    .venv/bin/python lab4/run.py --step bert --models rubert-tiny2

Вход — лемматизированный корпус и очищенные тексты лаб 1. Каждая модель
кешируется в ``artifacts/lab4`` по отдельности, поэтому повторный запуск не
переобучает сети. Для сводного бенчмарка нужен прогон ``lab3/run.py``: модели
с TF-IDF берутся из его ``metrics.json``.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.textkit import bert, plots, training  # noqa: E402
from src.textkit.corpus import ensure_content_tokens, ensure_lemma_tokens, iter_lemma_tokens  # noqa: E402
from src.textkit.embeddings import frequent_content_words, mean_pooling, train_word2vec  # noqa: E402
from src.textkit.evaluate import (  # noqa: E402
    class_prior,
    logit_adjustment,
    macro_f1,
    score_model,
    select_prior_strength,
)
from src.textkit.rnn import (  # noqa: E402
    UNK,
    BiLstmClassifier,
    build_vocab,
    count_parameters,
    embedding_matrix,
    encode,
    measure_step_seconds,
)

ART = ROOT / "artifacts" / "lab4"
ART.mkdir(parents=True, exist_ok=True)

EMBEDDING_DIM, MIN_COUNT = 300, 5
KEYWORDS = ["футбол", "компания", "фильм", "космос", "банк"]
TSNE_WORDS, TSNE_CLUSTERS, PERPLEXITY = 220, 7, 25

# Документы длиннее 128 токенов усекаются — заголовок в начале сохраняется.
# Длина 128, а не 192, — компромисс по времени: на процессоре время шага LSTM
# пропорционально длине последовательности.
MAX_LEN, HIDDEN, LAYERS, DROPOUT = 128, 128, 2, 0.3
# Батч зависит от устройства и задаётся в ``batch_for``.
MPS_BATCH, CPU_BATCH = 128, 256
RNN_LR, RNN_EPOCHS, PATIENCE = 1e-3, 10, 3
VAL_SHARE = 0.10          # доля train под валидацию нейросетей
LAB3_VAL_SHARE = 0.15     # то же выделение, что и в лабе 3, — для подбора C mean pooling
POOLING_C = [1, 10, 100]

# Устройство обучения. Если MPS не хватает памяти и после перезапусков, сценарий
# повторяет обучение BiLSTM на CPU; на CPU он не зависит от свободной памяти GPU.
FORCE_DEVICE: str | None = None

# Сбалансированная подвыборка разрешена заданием для экономии ресурсов.
# По 4 000 документов на тему: «Бизнес» в обучающей части train — 4 270,
# больше взять не получится без нарушения баланса.
#
# Модели закреплены на конкретных ревизиях (``revision``): без этого берётся
# последний коммит ветки, и обновление репозитория на Hugging Face посреди
# работы уводит загрузку в сеть за новыми весами. Один такой запуск завис на
# оборванном соединении на сутки.
# Порядок — от обязательного к дополнительному; каждый шаг кешируется, поэтому
# после первой модели полный бенчмарк уже можно собрать, а остальные строки
# добавляются отдельными запусками. Замер на этой машине (MPS): шаг tiny2 —
# 0.36 с на батче 32, шаг base — 3.4 с на батче 16 при длине 256; поэтому
# base обучается на укороченных до 128 токенов текстах и две эпохи — иначе
# только обучение заняло бы 4–5 часов.
BERT_SETUPS = [
    {"key": "rubert-tiny2", "name": "cointegrated/rubert-tiny2",
     "revision": "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae", "per_class": 4000,
     "epochs": 3, "batch_size": 32, "lr": 2e-5, "max_length": 256, "patience": 2,
     "features": "fine-tuning, сбалансированная подвыборка"},
    {"key": "rubert-tiny2-full", "name": "cointegrated/rubert-tiny2",
     "revision": "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae", "per_class": 0,
     "epochs": 2, "batch_size": 32, "lr": 2e-5, "max_length": 256, "patience": 2,
     "features": "fine-tuning, весь train с весами классов"},
    {"key": "rubert-base", "name": "DeepPavlov/rubert-base-cased",
     "revision": "4036cab694767a299f2b9e6492909664d9414229", "per_class": 4000,
     "epochs": 2, "batch_size": 16, "lr": 2e-5, "max_length": 128, "patience": 2,
     "features": "fine-tuning, сбалансированная подвыборка, 128 токенов"},
]


def log(step: str, start: float, **extra) -> None:
    elapsed = training.clock() - start
    suffix = " ".join(f"{k}={v}" for k, v in extra.items())
    print(f"[{step}] {elapsed:6.1f} c  {suffix}", flush=True)


def progress(text: str) -> None:
    print(f"      {text}", flush=True)


def batch_for(device: torch.device) -> int:
    """Батч обучения BiLSTM для устройства.

    У MPS память общая с системой, и большой батч там не помещается (с батчем
    256 обучение на этой машине падало по памяти). На CPU последовательному
    LSTM нужен большой батч, чтобы загрузить ядра.
    """
    return MPS_BATCH if device.type == "mps" else CPU_BATCH


def pick_device() -> torch.device:
    """MPS, если доступен: для BiLSTM он быстрее CPU (замер — в ``metrics.json``)."""
    if FORCE_DEVICE:
        return torch.device(FORCE_DEVICE)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_split(split: str) -> tuple[list[str], np.ndarray]:
    """Очищенные тексты и темы выборки лаб 1 — в порядке строк корпуса."""
    frame = pd.read_parquet(ROOT / "artifacts" / "lab1" / f"clean_{split}.parquet", columns=["topic", "clean"])
    return frame["clean"].tolist(), frame["topic"].to_numpy()


def validation_split(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Обучающая и валидационная части train — общие для всех нейросетей."""
    fit_idx, val_idx = train_test_split(np.arange(len(y)), test_size=VAL_SHARE, stratify=y, random_state=42)
    return np.sort(fit_idx), np.sort(val_idx)


# ---------------------------------------------------------------- Word2Vec
def step_word2vec(metrics: dict) -> None:
    """Раздел 1 отчёта: Word2Vec, соседи ключевых слов, t-SNE с кластерами."""
    start = training.clock()
    cache = ART / "word2vec.json"
    if cache.exists():
        metrics["word2vec"] = json.loads(cache.read_text(encoding="utf-8"))
        log("1. Word2Vec (из кэша)", start, словарь=metrics["word2vec"]["vocab_size"])
        return

    lemma_train = ensure_lemma_tokens("train")
    model_path = ART / "word2vec.model"
    if model_path.exists():
        model, seconds = Word2Vec.load(str(model_path)), None
    else:
        tick = training.clock()
        model = train_word2vec(lemma_train, EMBEDDING_DIM, min_count=MIN_COUNT)
        seconds = round(training.clock() - tick, 1)
        model.save(str(model_path))
    vectors = model.wv

    neighbors = {
        word: [[str(w), round(float(similarity), 3)] for w, similarity in vectors.most_similar(word, topn=5)]
        for word in KEYWORDS
    }

    words = [
        word for word in frequent_content_words(ensure_content_tokens("train"), TSNE_WORDS * 2)
        if word in vectors.key_to_index
    ][:TSNE_WORDS]
    matrix = vectors[words]
    clusters = KMeans(n_clusters=TSNE_CLUSTERS, n_init=10, random_state=42).fit_predict(matrix)
    coords = TSNE(n_components=2, perplexity=PERPLEXITY, init="pca", random_state=42).fit_transform(matrix)

    metrics["word2vec"] = {
        "vocab_size": len(vectors),
        "dim": EMBEDDING_DIM,
        "window": 5,
        "sg": 1,
        "epochs": 5,
        "min_count": MIN_COUNT,
        "docs": int(model.corpus_count),
        "tokens": int(model.corpus_total_words),
        "train_seconds": seconds,
        "neighbors": neighbors,
        "tsne": {
            "words": words,
            "x": [round(float(v), 3) for v in coords[:, 0]],
            "y": [round(float(v), 3) for v in coords[:, 1]],
            "cluster": [int(c) for c in clusters],
            "perplexity": PERPLEXITY,
            # Самые частые слова каждого кластера — короткое «оглавление» к рисунку.
            "examples": [
                [w for w, c in zip(words, clusters) if c == cluster][:8]
                for cluster in range(TSNE_CLUSTERS)
            ],
        },
        "seconds": round(training.clock() - start, 1),
    }
    cache.write_text(json.dumps(metrics["word2vec"], ensure_ascii=False, indent=2), encoding="utf-8")
    plots.plot_tsne(metrics, ART / "fig_tsne.png")
    log("1. Word2Vec", start, словарь=len(vectors), токенов=model.corpus_total_words, секунд=seconds)


# ------------------------------------------------------------ mean pooling
def step_pooling(y_train: np.ndarray, y_test: np.ndarray, classes: list[str], metrics: dict) -> None:
    """Раздел 2 отчёта: усреднение векторов Word2Vec и логистическая регрессия."""
    start = training.clock()
    cache = ART / "pooling.json"
    if cache.exists():
        metrics["pooling"] = json.loads(cache.read_text(encoding="utf-8"))
        log("2. Mean pooling (из кэша)", start, макро_f1=metrics["pooling"]["macro_f1"])
        return

    model = Word2Vec.load(str(ART / "word2vec.model"))
    X_train = mean_pooling(model, iter_lemma_tokens(ensure_lemma_tokens("train")))
    X_test = mean_pooling(model, iter_lemma_tokens(ensure_lemma_tokens("test")))

    fit_idx, val_idx = train_test_split(
        np.arange(len(y_train)), test_size=LAB3_VAL_SHARE, stratify=y_train, random_state=42
    )
    grid = []
    for C in POOLING_C:
        model_lr = LogisticRegression(C=C, class_weight="balanced", max_iter=2000).fit(X_train[fit_idx], y_train[fit_idx])
        grid.append({"C": C, "val_macro_f1": round(macro_f1(y_train[val_idx], model_lr.predict(X_train[val_idx])), 4)})
    best = max(grid, key=lambda row: row["val_macro_f1"])

    tick = training.clock()
    model_lr = LogisticRegression(C=best["C"], class_weight="balanced", max_iter=2000).fit(X_train, y_train)
    entry = {
        "C": best["C"],
        "grid": grid,
        "fit_seconds": round(training.clock() - tick, 1),
        "train_docs": int(len(y_train)),
        "trainable_params": EMBEDDING_DIM * len(classes) + len(classes),
    }
    entry.update(score_model(y_test, model_lr.predict(X_test), classes))
    metrics["pooling"] = entry
    cache.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
    log("2. Mean pooling", start, макро_f1=entry["macro_f1"], C=best["C"])


def finalize_logits(
    key: str, val_logits: np.ndarray, y_val: np.ndarray, raw_test_logits: np.ndarray,
    y_test: np.ndarray, classes: list[str], target_prior: np.ndarray,
) -> dict:
    """Оценивает модель на тесте с подобранной на validation силой коррекции.

    Все нейросети лабы обучаются с выравниванием классов (веса в потере или
    сбалансированная выборка), поэтому их выходы сдвинуты в сторону редкого
    класса. Насколько сдвигать их обратно, решается на validation.
    Возвращаются метрики выбранного варианта, а внутри ``prior`` — вся сетка
    на validation и три варианта на тесте (без коррекции, с точной
    коррекцией, выбранный), чтобы решение было видно целиком. Логиты
    сохраняются, чтобы его можно было воспроизвести без переобучения.
    """
    choice = select_prior_strength(val_logits, y_val, target_prior)
    np.savez_compressed(ART / f"logits_{key}.npz", val=val_logits, test=raw_test_logits)
    names = np.asarray(classes)

    def predict(strength: float) -> np.ndarray:
        return names[logit_adjustment(raw_test_logits, target_prior, strength=strength).argmax(axis=1)]

    strength = choice["strength"]
    entry = score_model(y_test, predict(strength), classes)
    # Все три варианта оценки сохраняются целиком: отчёт сравнивает их, и
    # числа «до коррекции» должны быть проверяемы по артефакту.
    entry["prior"] = {
        "strength": strength,
        "val_grid": choice["val_grid"],
        "test_raw": score_model(y_test, predict(0.0), classes),
        "test_adjusted": score_model(y_test, predict(1.0), classes),
    }
    return entry


def out_of_memory(error: RuntimeError) -> bool:
    return "out of memory" in str(error).lower()


def train_with_retry(build, fit, label: str, attempts: int = 3, wait: int = 90):
    """Обучает модель, начиная заново при нехватке памяти на MPS.

    Память у процессора и GPU на Apple Silicon общая, и её могут занять
    посторонние процессы: обучение падает с ``MPS backend out of memory``,
    хотя сама модель помещается. Потерянное обучение начинается заново с тем
    же зерном, поэтому результат от числа перезапусков не зависит.
    """
    for attempt in range(1, attempts + 1):
        model = None
        try:
            # Зерно задаётся до создания модели: случайно инициализируется
            # только голова классификатора, и при перезапуске она должна быть той же.
            torch.manual_seed(42)
            model = build()
            return model, fit(model)
        except RuntimeError as error:
            if not out_of_memory(error) or attempt == attempts:
                raise
            log(f"   {label}: не хватило памяти (попытка {attempt} из {attempts}), жду {wait} с", training.clock())
            del model
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            time.sleep(wait)


def retry_memory(function, label: str, attempts: int = 5, wait: int = 120):
    """Повторяет действие, если оно упало на MPS из-за нехватки памяти."""
    for attempt in range(1, attempts + 1):
        try:
            return function()
        except RuntimeError as error:
            if not out_of_memory(error) or attempt == attempts:
                raise
            log(f"   {label}: не хватило памяти (попытка {attempt} из {attempts}), жду {wait} с", training.clock())
            gc.collect()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            time.sleep(wait)


def trained(build, fit, key: str, label: str, device: torch.device):
    """Возвращает обученную модель в весах лучшей эпохи и историю обучения.

    Состояние лучшей эпохи сохраняется сразу после обучения. На перегруженной
    машине нехватка памяти может оборвать следующий шаг — оценку на тесте, —
    и час обучения не должен пропадать из-за этого: повторный запуск читает
    сохранённое состояние и дообучение не повторяет.
    """
    state, history = ART / f"{key}.pt", ART / f"{key}.history.json"
    if state.exists() and history.exists():
        log(f"   {label}: веса лучшей эпохи из {state.name}", training.clock())
        model = build()
        model.load_state_dict(torch.load(state, map_location=device, weights_only=True))
        return model, json.loads(history.read_text(encoding="utf-8"))

    model, run = train_with_retry(build, fit, label)
    torch.save(run["best_state"], state)
    history.write_text(
        json.dumps({name: value for name, value in run.items() if name != "best_state"}, ensure_ascii=False),
        encoding="utf-8",
    )
    return model, run


# ------------------------------------------------------------------ BiLSTM
def step_rnn(y_train: np.ndarray, y_test: np.ndarray, classes: list[str], metrics: dict) -> None:
    """Разделы 3–4 отчёта: BiLSTM со статическим и обучаемым слоем Embedding."""
    start = training.clock()
    cache = ART / "rnn.json"
    if cache.exists():
        metrics["rnn"] = json.loads(cache.read_text(encoding="utf-8"))
        log("3. BiLSTM (из кэша)", start)
        return

    device = pick_device()
    lemma_train, lemma_test = ensure_lemma_tokens("train"), ensure_lemma_tokens("test")
    vocab = build_vocab(lemma_train, MIN_COUNT)
    X_all = encode(lemma_train, vocab, MAX_LEN)
    X_test = encode(lemma_test, vocab, MAX_LEN)
    word2vec = Word2Vec.load(str(ART / "word2vec.model"))
    pretrained, missing = embedding_matrix(vocab, word2vec, EMBEDDING_DIM)

    code_train = np.searchsorted(classes, y_train)
    code_test = np.searchsorted(classes, y_test)
    fit_idx, val_idx = validation_split(y_train)
    # Целевые априорные вероятности — доли классов в train (тест стратифицирован
    # так же): к ним приводятся выходы моделей, обученных с выравниванием классов.
    target_prior = class_prior(code_train, len(classes))

    def tensors(X: np.ndarray, code: np.ndarray, idx: np.ndarray | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        x = X if idx is None else X[idx]
        c = code if idx is None else code[idx]
        return torch.from_numpy(x).to(device), torch.from_numpy(c).to(device)

    sets = {
        "train": tensors(X_all, code_train, fit_idx),
        "val": tensors(X_all, code_train, val_idx),
        "test": tensors(X_test, code_test),
    }
    total_docs = long_docs = 0
    with open(lemma_train, encoding="utf-8") as handle:
        for line in handle:
            total_docs += 1
            long_docs += len(line.split()) > MAX_LEN

    batch_size = batch_for(device)
    # Замер сравнивает устройства на одинаковом батче и длине — иначе это
    # сравнение батчей, а не устройств. Если на MPS не хватило памяти даже на
    # замер, он пропускается: это само по себе результат.
    speed = {}
    for name in ("cpu", "mps"):
        if name == "mps" and not torch.backends.mps.is_available():
            continue
        try:
            speed[name] = round(measure_step_seconds(torch.device(name), CPU_BATCH, MAX_LEN, LAYERS), 3)
        except RuntimeError as error:
            if not out_of_memory(error):
                raise
            speed[name] = None
    # После замеров на устройстве остаётся кеш аллокатора — он не нужен обучению.
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    result = {
        "max_len": MAX_LEN,
        "hidden": HIDDEN,
        "layers": LAYERS,
        "dropout": DROPOUT,
        "lr": RNN_LR,
        "vocab_size": len(vocab),
        "missing_vectors": missing,
        "unk_tokens_test": round(float((X_test == vocab[UNK]).sum() / max(int((X_test != 0).sum()), 1)), 4),
        "truncated_share_train": round(long_docs / total_docs, 4),
        "step_seconds": speed,
        "step_batch": CPU_BATCH,
        "train_docs": int(len(fit_idx)),
        "val_docs": int(len(val_idx)),
        "modes": {},
    }

    for mode, matrix in (("static", pretrained), ("dynamic", None)):
        per_mode = ART / f"rnn_{mode}.json"
        if per_mode.exists():
            entry = json.loads(per_mode.read_text(encoding="utf-8"))
            saved = ART / f"logits_rnn_{mode}.npz"
            if saved.exists():
                # Оценка пересчитывается из сохранённых логитов — без переобучения.
                with np.load(saved) as logits:
                    entry.update(
                        finalize_logits(
                            f"rnn_{mode}", logits["val"], np.asarray(classes)[code_train[val_idx]],
                            logits["test"], y_test, classes, target_prior,
                        )
                    )
                per_mode.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
            result["modes"][mode] = entry
            log(f"   BiLSTM {mode} (из кэша)", start, макро_f1=entry["macro_f1"])
            continue
        score = lambda model, x: model(x)

        def build(pretrained_matrix=matrix) -> BiLstmClassifier:
            return BiLstmClassifier(
                len(vocab), EMBEDDING_DIM, HIDDEN, len(classes),
                pretrained=pretrained_matrix, num_layers=LAYERS, dropout=DROPOUT,
            ).to(device)

        net, run = trained(
            build,
            lambda model: training.fit(
                model, sets["train"], sets["val"], score,
                epochs=RNN_EPOCHS, batch_size=batch_size, lr=RNN_LR, patience=PATIENCE,
                report=lambda text: progress(f"{mode}: {text}"),
            ),
            f"rnn_{mode}", f"BiLSTM {mode}", device,
        )
        trainable, total = count_parameters(net)
        entry = {
            # Устройство и батч — свойства обучения. Их пишет обучение, а не
            # повторная оценка из кэша: та может идти на другом устройстве.
            "training": {"device": device.type, "batch_size": batch_size, "max_len": MAX_LEN},
            "history": run["history"],
            "best_epoch": run["best_epoch"],
            "best_val_f1": run["best_val_f1"],
            "seconds": run["seconds"],
            "train_docs": int(len(fit_idx)),
            "trainable_params": trainable,
            "params": total,
        }
        entry.update(
            finalize_logits(
                f"rnn_{mode}",
                retry_memory(lambda: training.predict(net, sets["val"], score, 1024), f"BiLSTM {mode}: validation"),
                sets["val"][1].cpu().numpy(),
                retry_memory(lambda: training.predict(net, sets["test"], score, 1024), f"BiLSTM {mode}: тест"),
                y_test, classes, target_prior,
            )
        )
        per_mode.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        result["modes"][mode] = entry
        log(f"   BiLSTM {mode}", start, макро_f1=entry["macro_f1"], лучшая_эпоха=run["best_epoch"], секунд=run["seconds"])
        del net
        gc.collect()

    result["seconds"] = round(training.clock() - start, 1)
    cache.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics["rnn"] = result
    plots.plot_rnn_training(metrics, ART / "fig_rnn_training.png")
    log("3. BiLSTM", start, шаг_секунд=speed)


# ------------------------------------------------------------------- BERT
BERT_TITLES = {"rubert-tiny2": "ruBERT-tiny2", "rubert-tiny2-full": "ruBERT-tiny2", "rubert-base": "ruBERT-base-cased"}


def step_bert(
    texts_train: list[str], y_train: np.ndarray, texts_test: list[str], y_test: np.ndarray,
    classes: list[str], metrics: dict,
) -> None:
    """Разделы 5–6 отчёта: fine-tuning трансформеров.

    ``per_class = 0`` означает всю обучающую часть train: дисбаланс тогда
    компенсируют веса классов в потере, а не выравниванием выборки.
    """
    start = training.clock()
    cache = ART / "bert.json"
    result = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else None

    # Какая доля train не помещается во вход модели и усекается. Считается для
    # уже обученных моделей тоже: без этой цифры нельзя объяснить их результат.
    result = result or {"val_docs": 0, "models": {}}
    result.pop("device", None)  # устаревшее поле ранних версий: устройство теперь у каждой модели
    result.setdefault("truncation", {})
    changed = False

    def note_truncation(key: str, entry: dict) -> None:
        """Считает долю усекаемых документов train для модели, если её ещё нет."""
        nonlocal changed
        if key not in result["truncation"]:
            tokenizer = bert.tokenizer(entry["name"], entry.get("revision"))
            result["truncation"][key] = truncation_share(texts_train, tokenizer, entry["max_length"])
            changed = True
            log(f"   усечение {key}", start, доля=result["truncation"][key])

    for key, entry in result["models"].items():
        note_truncation(key, entry)

    if result.get("val_docs") and all(setup["key"] in result["models"] for setup in BERT_SETUPS):
        if changed:
            cache.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        metrics["bert"] = result
        log("4. BERT (из кэша)", start)
        return

    device = pick_device()
    fit_idx, val_idx = validation_split(y_train)
    code_train = np.searchsorted(classes, y_train)
    code_test = np.searchsorted(classes, y_test)
    target_prior = class_prior(code_train, len(classes))
    val_texts = [texts_train[i] for i in val_idx]
    result["val_docs"] = int(len(val_idx))

    for setup in BERT_SETUPS:
        key = setup["key"]
        per_model = ART / f"bert_{key}.json"
        if per_model.exists():
            entry = json.loads(per_model.read_text(encoding="utf-8"))
            saved = ART / f"logits_{key}.npz"
            if saved.exists():
                # Оценка пересчитывается из сохранённых логитов — без переобучения.
                with np.load(saved) as logits:
                    entry.update(
                        finalize_logits(
                            key, logits["val"], np.asarray(classes)[code_train[val_idx]],
                            logits["test"], y_test, classes, target_prior,
                        )
                    )
                per_model.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
            result["models"][key] = entry
            note_truncation(key, entry)
            log(f"   {key} (из кэша)", start, макро_f1=entry["macro_f1"])
            continue

        tokenizer = bert.tokenizer(setup["name"], setup.get("revision"))

        # Поровну документов каждой темы из обучающей части train — или все.
        if setup["per_class"]:
            rng = np.random.default_rng(42)
            parts = []
            for index in range(len(classes)):
                pool = fit_idx[code_train[fit_idx] == index]
                parts.append(rng.choice(pool, size=min(setup["per_class"], len(pool)), replace=False))
            sample = np.sort(np.concatenate(parts))
        else:
            sample = fit_idx

        def encode_set(texts: list[str], code: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            ids, mask = bert.encode(texts, tokenizer, setup["max_length"])
            return ids.to(device), mask.to(device), torch.from_numpy(code).to(device)

        train_set = encode_set([texts_train[i] for i in sample], code_train[sample])
        val_set = encode_set(val_texts, code_train[val_idx])
        test_set = encode_set(texts_test, code_test)

        model, run = trained(
            lambda: bert.load(setup["name"], len(classes), setup.get("revision"))[0].to(device),
            lambda net: training.fit(
                net, train_set, val_set, bert.logits,
                epochs=setup["epochs"], batch_size=setup["batch_size"], lr=setup["lr"],
                patience=setup["patience"], weight_decay=0.01, warmup=0.1,
                report=lambda text: progress(f"{key}: {text}"),
            ),
            key, key, device,
        )
        batch = setup["batch_size"] * 2
        val_logits = retry_memory(lambda: training.predict(model, val_set, bert.logits, batch), f"{key}: validation")
        test_logits = retry_memory(lambda: training.predict(model, test_set, bert.logits, batch), f"{key}: тест")
        trainable, total = count_parameters(model)
        entry = {
            "name": setup["name"],
            "revision": setup.get("revision"),
            "device": device.type,
            "features": setup["features"],
            "params": total,
            "trainable_params": trainable,
            "train_docs": int(len(sample)),
            "max_length": setup["max_length"],
            "batch_size": setup["batch_size"],
            "lr": setup["lr"],
            "history": run["history"],
            "best_epoch": run["best_epoch"],
            "best_val_f1": run["best_val_f1"],
            "seconds": run["seconds"],
        }
        entry.update(
            finalize_logits(key, val_logits, val_set[2].cpu().numpy(), test_logits, y_test, classes, target_prior)
        )
        per_model.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
        result["models"][key] = entry
        note_truncation(key, entry)
        log(f"   {key}", start, макро_f1=entry["macro_f1"], лучшая_эпоха=run["best_epoch"], секунд=run["seconds"])

        del model, train_set, val_set, test_set
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()

    result["seconds"] = round(training.clock() - start, 1)
    cache.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics["bert"] = result
    plots.plot_bert_training(metrics, ART / "fig_bert_training.png")
    log("4. BERT", start)


def truncation_share(texts: list[str], tokenizer, max_length: int, step: int = 2000) -> float:
    """Доля документов, которые длиннее ``max_length`` токенов модели и усекаются."""
    longer = total = 0
    for start in range(0, len(texts), step):
        lengths = tokenizer(texts[start:start + step], truncation=True, max_length=max_length,
                            padding=False, return_length=True)["length"]
        total += len(lengths)
        longer += sum(1 for length in lengths if length >= max_length)
    return round(longer / total, 4)


# --------------------------------------------------------------- бенчмарк
def step_benchmark(classes: list[str], metrics: dict) -> None:
    """Раздел 7 отчёта: сводная таблица всех классификаторов курса."""
    start = training.clock()
    lab3 = json.loads((ROOT / "artifacts" / "lab3" / "metrics.json").read_text(encoding="utf-8"))
    features = lab3["vectorization"]["tfidf"]["features"]
    linear_params = (features + 1) * len(classes)

    def row(model: str, kind: str, source: dict, seconds: float, docs: int, params: int,
            time_kind: str = "measured") -> dict:
        return {
            "model": model,
            "features": kind,
            "fit_seconds": seconds,
            # ``estimate`` — время посчитано по эпохам без простоя, а не
            # измерено целиком; так помечаются только BiLSTM.
            "time_kind": time_kind,
            "train_docs": docs,
            "params": params,
            "accuracy": source["accuracy"],
            "macro_precision": source["macro_precision"],
            "macro_recall": source["macro_recall"],
            "macro_f1": source["macro_f1"],
            "per_class_f1": {label: source["per_class"][label]["f1"] for label in classes},
        }

    nb, lr = lab3["models"]["nb"], lab3["models"]["lr"]
    pooling, rnn, transformer = metrics["pooling"], metrics["rnn"]["modes"], metrics["bert"]["models"]
    rows = [
        row("Наивный Байес", "TF-IDF", nb, nb["fit_seconds"], nb["train_docs"], linear_params),
        row("Логистическая регрессия", "TF-IDF", lr, lr["fit_seconds"], lr["train_docs"], linear_params),
        row("Логистическая регрессия", "mean pooling Word2Vec", pooling, pooling["fit_seconds"], pooling["train_docs"], pooling["trainable_params"]),
        row("BiLSTM", "эмбеддинг из Word2Vec, заморожен", rnn["static"],
            round(training.estimate_minutes(rnn["static"]) * 60, 1), rnn["static"]["train_docs"],
            rnn["static"]["trainable_params"], "estimate"),
        row("BiLSTM", "эмбеддинг учится с нуля", rnn["dynamic"],
            round(training.estimate_minutes(rnn["dynamic"]) * 60, 1), rnn["dynamic"]["train_docs"],
            rnn["dynamic"]["trainable_params"], "estimate"),
    ] + [
        row(BERT_TITLES[key], entry["features"], entry, entry["seconds"], entry["train_docs"], entry["trainable_params"])
        for key, entry in transformer.items()
    ]
    metrics["benchmark"] = {"labels": classes, "rows": rows}
    plots.plot_benchmark(metrics, ART / "fig_benchmark.png")
    log("5. Бенчмарк", start, моделей=len(rows))


def main(only: str = "all", models: list[str] | None = None, device: str | None = None) -> None:
    global FORCE_DEVICE
    FORCE_DEVICE = device
    metrics: dict = {"dataset": "lenta-ru compact, лемматизированный корпус лаб 1"}
    texts_train, y_train = load_split("train")
    texts_test, y_test = load_split("test")
    classes = sorted(set(y_train))

    if only == "all":
        step_word2vec(metrics)
        step_pooling(y_train, y_test, classes, metrics)

        # MPS быстрее, но память у него общая с системой. Если её не хватило и
        # после перезапусков, BiLSTM дообучается на CPU: готовые режимы берутся
        # из кеша, повторяется только оборванный.
        if FORCE_DEVICE:
            devices = [FORCE_DEVICE]
        else:
            devices = ["mps", "cpu"] if torch.backends.mps.is_available() else ["cpu"]
        for number, name in enumerate(devices):
            FORCE_DEVICE = name
            try:
                step_rnn(y_train, y_test, classes, metrics)
                break
            except RuntimeError as error:
                if number == len(devices) - 1 or not out_of_memory(error):
                    raise
                log("   MPS не хватило памяти после перезапусков — BiLSTM дообучается на CPU", training.clock())

    if models is not None:
        BERT_SETUPS[:] = [setup for setup in BERT_SETUPS if setup["key"] in models]
    try:
        step_bert(texts_train, y_train, texts_test, y_test, classes, metrics)
    except RuntimeError as error:
        # Трансформер на CPU обучается непрактично долго, поэтому при нехватке
        # памяти шаг оставляется на отдельный запуск (--step bert), а бенчмарк
        # собирается из уже обученных моделей.
        if not out_of_memory(error):
            raise
        log("4. BERT: не хватило памяти на MPS; шаг можно повторить отдельно (--step bert)", training.clock())
        cache = ART / "bert.json"
        metrics["bert"] = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {"models": {}}
    if only == "all":
        step_benchmark(classes, metrics)
        (ART / "metrics.json").write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(f"\nГотово. Артефакты в {ART}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Лабораторная 4: эмбеддинги, BiLSTM, BERT, бенчмарк.")
    parser.add_argument("--step", choices=("all", "bert"), default="all",
                        help="bert — дообучить только трансформеры (самый долгий шаг, его удобно запускать отдельно)")
    parser.add_argument("--models", default=None,
                        help="какие трансформеры обучать, через запятую: rubert-tiny2, rubert-tiny2-full, rubert-base")
    parser.add_argument("--device", choices=("mps", "cpu"), default=None,
                        help="устройство обучения; по умолчанию MPS с запасным переходом на CPU")
    args = parser.parse_args()
    main(args.step, args.models.split(",") if args.models else None, args.device)
