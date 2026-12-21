"""Тематическое моделирование: LDA и когерентность C_v.

Корпус для LDA подаётся лениво: ``LdaMulticore`` нужны только длина и
итерируемый объект, поэтому 165 тыс. мешков слов не обязаны жить в памяти все
пять проходов обучения.

Когерентность считается в отдельном процессе с ``__main__``-защитой: gensim
распараллеливает C_v через multiprocessing, а на macOS тот стартует воркеры
через spawn и падает, если скрипт запущен из stdin или без защиты.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
from gensim import corpora
from gensim.models import CoherenceModel, LdaMulticore


class BoWCorpus:
    """Корпус мешков слов, перечитываемый из файла при каждом проходе.

    Пустые документы (без слов словаря) пропускаются: LDA на них не делает
    ничего, а длина корпуса должна совпадать с тем, что реально обходится.
    """

    def __init__(self, path: Path, dictionary: corpora.Dictionary) -> None:
        self.path = path
        self.dictionary = dictionary
        self.n_docs = sum(1 for _ in self)

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                bow = self.dictionary.doc2bow(line.split())
                if bow:
                    yield bow

    def __len__(self) -> int:
        return self.n_docs


def build_dictionary(path: Path, no_below: int = 20, no_above: float = 0.3) -> corpora.Dictionary:
    """Словарь LDA: только слова, которые достаточно частые, но не вездесущие.

    ``no_below`` отсекает редкие слова (у них нет статистики для тем),
    ``no_above`` — слова из большинства документов: они не различают темы,
    потому что стоят во всех сразу.
    """
    dictionary = corpora.Dictionary(line.split() for line in open(path, encoding="utf-8"))
    dictionary.filter_extremes(no_below=no_below, no_above=no_above, keep_n=None)
    return dictionary


def train_lda(
    bow: BoWCorpus, k: int, passes: int = 5, seed: int = 42, workers: int = 8
) -> LdaMulticore:
    """Обучает LdaMulticore на ``k`` тем."""
    return LdaMulticore(
        corpus=bow,
        id2word=bow.dictionary,
        num_topics=k,
        passes=passes,
        random_state=seed,
        workers=workers,
    )


def load_lda(path: Path) -> LdaMulticore:
    """Загружает сохранённую модель LDA."""
    return LdaMulticore.load(str(path))


def coherence_cv(
    model: LdaMulticore, texts: list[list[str]], dictionary: corpora.Dictionary, processes: int = 6
) -> tuple[float, list[float]]:
    """Когерентность C_v: средняя по темам и по каждой теме отдельно."""
    coherence = CoherenceModel(
        model=model, texts=texts, dictionary=dictionary, coherence="c_v", processes=processes
    )
    return float(coherence.get_coherence()), [float(v) for v in coherence.get_coherence_per_topic()]


def dominant_topics(model: LdaMulticore, bows: Iterable[list[tuple[int, int]]]) -> np.ndarray:
    """Номер самой вероятной темы для каждого документа."""
    result = []
    for bow in bows:
        topic, _ = max(model.get_document_topics(bow, minimum_probability=0.0), key=lambda kv: kv[1])
        result.append(topic)
    return np.array(result, dtype=np.int64)
