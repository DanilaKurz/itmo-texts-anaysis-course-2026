"""Дистрибутивная семантика: Word2Vec на корпусе и векторы документов.

Word2Vec обучается на тех же леммах, что и лаба 3, но со стоп-словами и
служебными метками: эмбеддингу нужен естественный контекст, а частотные слова
— хорошие «центры» синтаксических соседств.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec

from src.textkit.corpus import iter_lemma_tokens

DIMENSION = 300
MIN_COUNT = 5


class _Sentences:
    """Ленивый обход корпуса: Word2Vec проходит по нему несколько эпох."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def __iter__(self) -> Iterator[list[str]]:
        yield from iter_lemma_tokens(self.path)


def train_word2vec(
    path: Path,
    vector_size: int = DIMENSION,
    window: int = 5,
    min_count: int = MIN_COUNT,
    epochs: int = 5,
    workers: int = 8,
    seed: int = 42,
) -> Word2Vec:
    """Обучает skip-gram Word2Vec с negative sampling на токенах корпуса.

    Skip-gram (``sg=1``) выбран вместо CBOW: он дольше, зато предсказывает
    контекст слова из самого слова и потому лучше различает близкие по смыслу,
    но не синонимичные леммы.
    """
    return Word2Vec(
        sentences=_Sentences(path),
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        sg=1,
        epochs=epochs,
        workers=workers,
        seed=seed,
    )


def mean_pooling(model: Word2Vec, docs: Iterable[Sequence[str]]) -> np.ndarray:
    """Вектор документа — среднее арифметическое векторов его известных слов.

    Слова вне словаря модели пропускаются; документ без единого известного
    слова получает нулевой вектор.
    """
    vectors = model.wv.vectors
    index = model.wv.key_to_index
    rows = []
    for tokens in docs:
        known = [index[token] for token in tokens if token in index]
        rows.append(vectors[known].mean(axis=0) if known else np.zeros(vectors.shape[1]))
    return np.asarray(rows, dtype=np.float32)


def frequent_content_words(path: Path, limit: int, min_length: int = 3) -> list[str]:
    """Самые частые содержательные леммы корпуса — по файлу ``content_*.txt``."""
    counts: Counter[str] = Counter()
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            counts.update(line.split())
    return [word for word, _ in counts.most_common() if len(word) >= min_length][:limit]
