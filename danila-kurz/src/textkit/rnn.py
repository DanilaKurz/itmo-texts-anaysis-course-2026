"""BiLSTM-классификатор: словарь последовательностей, кодирование и модель.

Сеть сравнивается в двух режимах слоя Embedding: статическом (веса взяты из
Word2Vec и заморожены) и динамическом (веса учатся с нуля). Словарь, длина
последовательности и процедура обучения в обоих режимах одни и те же —
различие только в начальных весах и в том, обучаются ли они.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn

from src.textkit.corpus import iter_lemma_tokens

PAD, UNK = "<pad>", "<unk>"


def build_vocab(path: Path, min_count: int) -> dict[str, int]:
    """Словарь частотных лемм train: 0 — паддинг, 1 — неизвестное слово.

    Порог частоты тот же, что у Word2Vec, поэтому у каждого слова словаря
    находится готовый вектор, а всё, что реже, становится ``<unk>``.
    """
    counts: Counter[str] = Counter()
    for tokens in iter_lemma_tokens(path):
        counts.update(tokens)
    words = [word for word, count in counts.most_common() if count >= min_count]
    vocab = {word: index + 2 for index, word in enumerate(words)}
    vocab[PAD], vocab[UNK] = 0, 1
    return vocab


def encode(path: Path, vocab: dict[str, int], max_len: int) -> np.ndarray:
    """Матрица «документы × max_len»: номера слов, хвост дополнен паддингом.

    Берутся первые ``max_len`` токенов: документ начинается с заголовка, так
    что при усечении теряется конец текста, а не его суть.
    """
    with open(path, encoding="utf-8") as handle:
        rows = np.zeros((sum(1 for _ in handle), max_len), dtype=np.int32)
    with open(path, encoding="utf-8") as handle:
        for i, line in enumerate(handle):
            ids = [vocab.get(token, vocab[UNK]) for token in line.split()[:max_len]]
            rows[i, : len(ids)] = ids
    return rows


def embedding_matrix(vocab: dict[str, int], word2vec, dimension: int) -> tuple[np.ndarray, list[str]]:
    """Матрица весов слоя Embedding: строка — вектор Word2Vec слова словаря.

    Возвращает матрицу и слова словаря, у которых вектора не нашлось. Таких
    быть не должно (порог частоты общий), но проверка обязательна: молчаливые
    нули вместо векторов испортили бы статический режим незаметно.
    """
    matrix = np.random.default_rng(42).normal(0, 0.1, (len(vocab), dimension)).astype(np.float32)
    missing = []
    for word, index in vocab.items():
        if word in word2vec.wv.key_to_index:
            matrix[index] = word2vec.wv[word]
        else:
            missing.append(word)
    matrix[vocab[PAD]] = 0.0
    return matrix, missing


class BiLstmClassifier(nn.Module):
    """Embedding → BiLSTM → pooling → линейный классификатор.

    Выход LSTM усредняется и берётся максимум по реальным токенам: так
    представление не зависит от того, где стоит паддинг, и соединяет «общий
    тон» текста (среднее) с его самыми яркими словами (максимум).
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden: int,
        classes: int,
        pretrained: np.ndarray | None = None,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.pad = 0
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=self.pad)
        if pretrained is None:
            # Стандартная нормальная инициализация (σ = 1) даёт векторы с нормой
            # около 17 — в десять раз больше, чем у Word2Vec, и сеть стартует
            # с насыщенными воротами LSTM.
            nn.init.normal_(self.embedding.weight, std=0.1)
        else:
            with torch.no_grad():
                self.embedding.weight.copy_(torch.from_numpy(pretrained))
            self.embedding.weight.requires_grad = False
        with torch.no_grad():
            self.embedding.weight[self.pad].zero_()
        self.rnn = nn.LSTM(
            embedding_dim, hidden,
            num_layers=num_layers, batch_first=True, bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        # Выход двунаправленной LSTM — это уже 2 × hidden (обе стороны), а
        # pooling склеивает среднее с максимумом: вместе 4 × hidden.
        self.out = nn.Linear(4 * hidden, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mask = (x != self.pad).unsqueeze(-1)
        output, _ = self.rnn(self.embedding(x))
        lengths = mask.sum(dim=1).clamp(min=1)
        mean = (output * mask).sum(dim=1) / lengths
        top = (output * mask + (~mask) * -1e4).max(dim=1).values
        return self.out(self.dropout(torch.cat([mean, top], dim=1)))


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Число обучаемых и всех параметров модели."""
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return trainable, sum(parameter.numel() for parameter in model.parameters())


def measure_step_seconds(device: torch.device, batch: int, seq_len: int, layers: int, repeats: int = 4) -> float:
    """Время шага обучения BiLSTM на синтетическом батче — для выбора устройства."""
    torch.manual_seed(0)
    model = BiLstmClassifier(50_000, 300, 128, 5, num_layers=layers).to(device)
    x = torch.randint(1, 50_000, (batch, seq_len), device=device)
    y = torch.randint(0, 5, (batch,), device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    times = []
    for step in range(repeats + 2):
        if step == 2 and device.type == "mps":
            torch.mps.synchronize()
        started = time.time() if step >= 2 else 0.0
        optimizer.zero_grad()
        loss_fn(model(x), y).backward()
        optimizer.step()
        if device.type == "mps":
            torch.mps.synchronize()
        if step >= 2:
            times.append(time.time() - started)
    return sum(times) / len(times)
