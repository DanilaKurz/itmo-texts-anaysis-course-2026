"""Лемматизированный корпус — общие токены для лаб 3 и 4.

Лаба 1 сохранила сырые словоформы (``artifacts/lab1/tokens_*.txt``). Для
векторизации, поиска, тем и эмбеддингов нужны леммы: «матча», «матчу» и
«матчем» должны быть одной единицей словаря, иначе TF-IDF и Word2Vec делят
частоту одного слова между его формами.

Формат тот же, что в лабе 1: один документ на строку, токены через пробел.
Маркеры ``<s>``/``</s>`` не ставятся — они нужны только языковой модели.
Стоп-слова и метки ``[NUM]`` сохраняются: какие токены отбрасывать, каждая
лаба решает сама, и для рекуррентной сети служебные слова полезны.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.textkit.cleaning import tokenize  # noqa: E402
from src.textkit.normalize import lemmatize  # noqa: E402
from src.textkit.stopwords import STOPWORDS  # noqa: E402

ART = ROOT / "artifacts"
WORKERS = 8


def _lemmatize_shard(texts: list[str]) -> list[str]:
    """Лемматизирует порцию документов; возвращает строки токенов."""
    return [" ".join(token_lemma(token) for token in tokenize(text)) for text in texts]


def token_lemma(token: str) -> str:
    """Лемма одного токена; служебные метки («[NUM]») пропускает как есть.

    pymorphy3 разбирает незнакомую строку «[NUM]» и возвращает нормальную
    форму «[num]» — метка теряет регистр и перестаёт совпадать с образцом.
    """
    return token if token.startswith("[") else lemmatize(token)


# Английские служебные слова: латиница есть в 69 % документов (бренды,
# агентства, названия), и без этого фильтра «the» и «of» встают в топ тем LDA.
LATIN_STOPWORDS = frozenset(
    """the of to in and a on with for at by from as is was be an this that it are or
    his its not have has had will""".split()
)


def content_tokens(tokens: Iterable[str]) -> list[str]:
    """Содержательные токены: без стоп-слов, слов жанра и меток «[NUM]», «[URL]».

    Именно этот набор идёт в мешок слов, TF-IDF и LDA: служебные слова есть
    почти в каждом документе и не различают темы, а «[NUM]» стоит в 96 %
    документов и в темах занимал бы первое место в каждой теме сразу.
    """
    return [
        t for t in tokens
        if t not in STOPWORDS
        and t not in LATIN_STOPWORDS
        and not t.startswith("[")
        and t not in genre_stopwords()
    ]


# Жанровые стоп-слова: лемма не реже чем в 6 % документов train и различает
# темы менее чем в 2,5 раза (отношение максимальной и минимальной доли
# документов темы, где она встречается).
GENRE_MIN_SHARE = 0.06
GENRE_MAX_RATIO = 2.5


def genre_stopwords_path() -> Path:
    return ART / "shared" / "genre_stopwords.json"


def ensure_genre_stopwords(
    min_share: float = GENRE_MIN_SHARE, max_ratio: float = GENRE_MAX_RATIO
) -> Path:
    """Находит корпусно-зависимые стоп-слова новостного жанра и кеширует их.

    Короткого общего списка мало: «заявить», «сообщать» и «год» не стоп-слова
    по словарю, но в новостях стоят почти в каждом тексте любой темы и только
    засоряют темы LDA. Отбор по данным: слово должно быть частым (доля
    документов не ниже ``min_share``) и при этом равномерно встречаться по
    темам. Порог ``max_ratio`` защищает тематические слова: «матч» тоже стоит
    в каждом седьмом документе, но в теме «Спорт» он в сотни раз чаще.

    Используются метки и тексты только train — test в отборе не участвует.
    """
    out = genre_stopwords_path()
    if out.exists():
        return out

    labels = pd.read_parquet(ART / "lab1" / "clean_train.parquet", columns=["topic"])["topic"].to_numpy()
    names, code = np.unique(labels, return_inverse=True)
    class_size = np.bincount(code, minlength=len(names))

    docs_with: Counter[str] = Counter()
    by_topic: dict[str, np.ndarray] = {}
    with open(ensure_lemma_tokens("train"), encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            words = {t for t in line.split() if t not in STOPWORDS and not t.startswith("[")}
            docs_with.update(words)
            for word in words:
                counts = by_topic.get(word)
                if counts is None:
                    counts = by_topic[word] = np.zeros(len(names), dtype=np.int64)
                counts[code[i]] += 1

    rows, kept = [], []
    for word, count in docs_with.items():
        share = count / len(labels)
        if share < min_share:
            continue
        per_topic = by_topic[word] / class_size
        ratio = per_topic.max() / max(per_topic.min(), 1e-12)
        record = {"word": word, "share": round(float(share), 4), "ratio": round(float(ratio), 2)}
        # Частые слова делятся на «клей жанра» и тематические: вторые
        # сохраняются как контраст к первым — для отчёта и защиты.
        (rows if ratio < max_ratio else kept).append(record)
    rows.sort(key=lambda row: -row["share"])
    kept.sort(key=lambda row: -row["ratio"])

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "min_share": min_share,
                "max_ratio": max_ratio,
                "count": len(rows),
                "words": [row["word"] for row in rows],
                "stats": rows,
                "frequent_thematic": kept[:12],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


_GENRE: frozenset[str] | None = None


def genre_stopwords() -> frozenset[str]:
    """Множество жанровых стоп-слов; пустое, пока список не построен."""
    global _GENRE
    if _GENRE is None:
        path = genre_stopwords_path()
        if path.exists():
            _GENRE = frozenset(json.loads(path.read_text(encoding="utf-8"))["words"])
        else:
            _GENRE = frozenset()
    return _GENRE


def ensure_content_tokens(split: str) -> Path:
    """Возвращает путь к ``artifacts/shared/content_{split}.txt``.

    Производный файл из лемматизированного: только содержательные токены.
    Он нужен, чтобы векторизация и LDA работали на готовых токенах через
    быстрый встроенный анализатор sklearn и gensim, а не на Python-функции.
    Номер строки совпадает с номером документа; документы без содержательных
    токенов остаются пустыми строками.
    """
    out = ART / "shared" / f"content_{split}.txt"
    if out.exists():
        return out

    ensure_genre_stopwords()
    source = ensure_lemma_tokens(split)
    with open(source, encoding="utf-8") as handle, open(out, "w", encoding="utf-8") as target:
        for line in handle:
            target.write(" ".join(content_tokens(line.split())) + "\n")
    return out


def iter_lemma_tokens(path: Path) -> Iterator[list[str]]:
    """Читает лемматизированный корпус: один документ — одна строка токенов.

    Пустые документы тоже выдаются (пустым списком): номер выдачи обязан
    совпадать с номером документа, иначе инвертированный индекс будет ссылаться
    не на те тексты.
    """
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            yield line.split()


def ensure_lemma_tokens(split: str, workers: int = WORKERS) -> Path:
    """Возвращает путь к ``artifacts/shared/lemma_{split}.txt``.

    Файл создаётся при первом обращении: очищенный корпус лабы 1 режется на
    токены тем же ``tokenize`` и лемматизируется pymorphy3 на ``workers``
    процессах. Повторные запуски читают готовый файл.

    Parameters:
        split (str): ``train`` или ``test``.
        workers (int): число процессов.

    Returns:
        Path: путь к текстовому файлу лемм.
    """
    out = ART / "shared" / f"lemma_{split}.txt"
    if out.exists():
        return out

    clean = ART / "lab1" / f"clean_{split}.parquet"
    if not clean.exists():
        raise SystemExit(f"нет {clean}: сначала запустите lab1/run.py")

    texts = pd.read_parquet(clean, columns=["clean"])["clean"].tolist()
    shards = [texts[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(_lemmatize_shard, shards))

    # Порции перемешаны шахматно — восстанавливаем исходный порядок документов.
    lines: list[str] = [""] * len(texts)
    for offset, part in enumerate(parts):
        lines[offset::workers] = part

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    return out
