"""Инвертированный индекс и ранжирование Okapi BM25.

Индекс хранится в трёх плоских массивах — та же схема, что у CSR-матрицы.
Постинги отсортированы по термину, поэтому все документы одного термина
занимают непрерывный отрезок ``doc_ids[offsets[t]:offsets[t + 1]]``, и поиск
по термину — это срез без копирования. На 27 млн постингов выходит около
300 МБ; словарь списков весил бы несколько гигабайт.

Формула Okapi BM25:

    score(q, d) = Σ_t IDF(t) · tf(t, d) · (k1 + 1) / (tf(t, d) + k1 · norm(d))
    norm(d)     = 1 - b + b · |d| / avgdl
    IDF(t)      = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
"""

from __future__ import annotations

import json
from array import array
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

from src.textkit.cleaning import clean_text, tokenize
from src.textkit.corpus import content_tokens, token_lemma

K1 = 1.5
B = 0.75


class InvertedIndex:
    """Инвертированный индекс: термин → документы и частоты в них.

    Parameters:
        terms (list[str]): термин по его номеру.
        offsets (np.ndarray): границы отрезка постингов каждого термина,
            длина ``len(terms) + 1``.
        doc_ids (np.ndarray): номера документов, отсортированные по термину.
        tf (np.ndarray): частота термина в документе, в том же порядке.
        doc_len (np.ndarray): длина каждого документа в токенах.
        k1 (float): насыщение частоты термина.
        b (float): влияние длины документа (0 — не учитывать, 1 — полностью).
    """

    def __init__(
        self,
        terms: list[str],
        offsets: np.ndarray,
        doc_ids: np.ndarray,
        tf: np.ndarray,
        doc_len: np.ndarray,
        k1: float = K1,
        b: float = B,
    ) -> None:
        self.terms = terms
        self.vocab = {term: i for i, term in enumerate(terms)}
        self.offsets = offsets
        self.doc_ids = doc_ids
        self.tf = tf
        self.doc_len = doc_len
        self.k1 = k1
        self.b = b

        self.avgdl = float(doc_len.mean()) if len(doc_len) else 0.0
        df = np.diff(offsets)
        n = len(doc_len)
        self.idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))

    # --------------------------------------------------------------- сборка
    @classmethod
    def build(
        cls, docs: Iterable[Sequence[str]], k1: float = K1, b: float = B
    ) -> "InvertedIndex":
        """Строит индекс по корпусу токенизированных документов.

        Один проход: для каждого документа считаются частоты его уникальных
        терминов, и тройка «термин, документ, частота» дописывается в плоские
        массивы. Сортировка выполняется один раз в конце — numpy делает это
        на порядок быстрее, чем вставка в словарь списков.
        """
        vocab: dict[str, int] = {}
        term_buf: array = array("i")
        doc_buf: array = array("i")
        tf_buf: array = array("i")
        lengths: array = array("i")

        for doc_id, tokens in enumerate(docs):
            lengths.append(len(tokens))
            for term, freq in Counter(tokens).items():
                tid = vocab.setdefault(term, len(vocab))
                term_buf.append(tid)
                doc_buf.append(doc_id)
                tf_buf.append(freq)

        terms = sorted(vocab, key=vocab.get)
        term_ids = np.frombuffer(term_buf, dtype=np.int32)
        # Устойчивая сортировка сохраняет порядок документов внутри термина.
        order = np.argsort(term_ids, kind="stable")
        doc_ids = np.frombuffer(doc_buf, dtype=np.int32)[order]
        tf = np.frombuffer(tf_buf, dtype=np.int32)[order].astype(np.float32)

        offsets = np.zeros(len(terms) + 1, dtype=np.int64)
        np.cumsum(np.bincount(term_ids, minlength=len(terms)), out=offsets[1:])
        return cls(terms, offsets, doc_ids, tf, np.frombuffer(lengths, dtype=np.int32), k1, b)

    @property
    def n_docs(self) -> int:
        return len(self.doc_len)

    @property
    def n_terms(self) -> int:
        return len(self.terms)

    @property
    def n_postings(self) -> int:
        return len(self.doc_ids)

    @property
    def nbytes(self) -> int:
        """Память под массивы индекса в байтах."""
        return self.offsets.nbytes + self.doc_ids.nbytes + self.tf.nbytes + self.doc_len.nbytes

    # --------------------------------------------------------------- доступ
    def postings(self, term: str) -> tuple[np.ndarray, np.ndarray] | None:
        """Документы с термином и его частоты в них; ``None``, если термина нет."""
        tid = self.vocab.get(term)
        if tid is None:
            return None
        lo, hi = self.offsets[tid], self.offsets[tid + 1]
        return self.doc_ids[lo:hi], self.tf[lo:hi]

    # ---------------------------------------------------------------- поиск
    def score_all(self, query_terms: Iterable[str], k1: float | None = None, b: float | None = None) -> np.ndarray:
        """Считает BM25 всех документов запроса; у нерелевантных остаётся 0.

        Оцениваются только документы из постингов терминов запроса — остальные
        и так имеют нулевую сумму. Повторы термина в запросе учитываются.
        """
        k1 = self.k1 if k1 is None else k1
        b = self.b if b is None else b
        scores = np.zeros(self.n_docs, dtype=np.float64)
        for term, query_tf in Counter(query_terms).items():
            found = self.postings(term)
            if found is None:
                continue
            docs, tf = found
            tid = self.vocab[term]
            norm = k1 * (1.0 - b + b * self.doc_len[docs] / self.avgdl)
            scores[docs] += query_tf * self.idf[tid] * tf * (k1 + 1.0) / (tf + norm)
        return scores

    def search(
        self, query_terms: Iterable[str], top_k: int = 5, k1: float | None = None, b: float | None = None
    ) -> list[tuple[int, float]]:
        """Возвращает ``top_k`` документов запроса: пары «номер, оценка»."""
        scores = self.score_all(query_terms, k1=k1, b=b)
        hits = int((scores > 0).sum())
        if not hits:
            return []
        take = min(top_k, hits)
        best = np.argpartition(-scores, take - 1)[:take]
        best = best[np.argsort(-scores[best], kind="stable")]
        return [(int(doc), float(scores[doc])) for doc in best]

    # ------------------------------------------------------- сохранение
    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            offsets=self.offsets,
            doc_ids=self.doc_ids,
            tf=self.tf,
            doc_len=self.doc_len,
            k1=self.k1,
            b=self.b,
        )
        path.with_suffix(".vocab.json").write_text(
            json.dumps(self.terms, ensure_ascii=False), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> "InvertedIndex":
        path = Path(path)
        if not path.name.endswith(".npz"):
            path = path.with_suffix(".npz")
        with np.load(path) as data:
            terms = json.loads(path.with_suffix(".vocab.json").read_text(encoding="utf-8"))
            return cls(terms, data["offsets"], data["doc_ids"], data["tf"], data["doc_len"],
                       float(data["k1"]), float(data["b"]))


def analyze_query(text: str) -> list[str]:
    """Приводит запрос пользователя к термину индекса.

    Тот же конвейер, что прошёл корпус: очистка лабы 1 → токены → лемма.
    Иначе «нефтяные» в запросе не найдёт «нефтяная» в документе.
    """
    return content_tokens(token_lemma(token) for token in tokenize(clean_text(text)))


def bm25_scores_naive(
    docs: Sequence[Sequence[str]], query_terms: Iterable[str], k1: float = K1, b: float = B
) -> np.ndarray:
    """Эталон: BM25 напрямую по токенам, без индекса — для самопроверки.

    Формула та же, но частоты и df пересчитываются на месте по каждому
    документу. Медленно, зато не зависит от устройства индекса.
    """
    n = len(docs)
    doc_len = np.array([len(d) for d in docs], dtype=np.float64)
    avgdl = doc_len.mean() if n else 1.0
    scores = np.zeros(n, dtype=np.float64)
    for term, query_tf in Counter(query_terms).items():
        df = sum(1 for d in docs if term in d)
        if not df:
            continue
        idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5))
        for i, doc in enumerate(docs):
            tf = doc.count(term)
            if not tf:
                continue
            norm = k1 * (1.0 - b + b * doc_len[i] / avgdl)
            scores[i] += query_tf * idf * tf * (k1 + 1.0) / (tf + norm)
    return scores
