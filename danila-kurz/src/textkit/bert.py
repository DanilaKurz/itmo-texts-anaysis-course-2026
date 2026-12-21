"""Дообучение трансформера своим циклом на PyTorch.

``Trainer`` из transformers не используется: своим циклом проще держать под
контролем устройство (MPS), историю по эпохам и взвешенные потери, и для него
не нужны ``accelerate`` и ``datasets``. Внутри — то же, что делает ``Trainer``:
AdamW, линейный разогрев и затухание скорости обучения, лучшая эпоха по
macro F1 на валидации.
"""

from __future__ import annotations

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def tokenizer(name: str, revision: str | None = None):
    """Токенизатор предобученной модели — без загрузки весов."""
    return AutoTokenizer.from_pretrained(name, revision=revision)


def load(name: str, classes: int, revision: str | None = None):
    """Загружает предобученную модель с головой классификации и её токенизатор.

    ``revision`` — коммит на Hugging Face. Без него берется последний
    коммит ветки: репозиторий может обновиться посреди работы, и тогда
    загрузка пойдёт в сеть за новыми весами.
    """
    model = AutoModelForSequenceClassification.from_pretrained(
        name, num_labels=classes, revision=revision
    )
    return model, AutoTokenizer.from_pretrained(name, revision=revision)


def encode(texts: list[str], tokenizer, max_length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Токенизует весь набор: ``input_ids`` и ``attention_mask`` фиксированной длины."""
    ids = np.zeros((len(texts), max_length), dtype=np.int32)
    mask = np.zeros((len(texts), max_length), dtype=np.int32)
    step = 2000
    for start in range(0, len(texts), step):
        batch = tokenizer(
            texts[start:start + step], truncation=True, max_length=max_length,
            padding="max_length", return_tensors="np",
        )
        ids[start:start + len(batch["input_ids"])] = batch["input_ids"]
        mask[start:start + len(batch["attention_mask"])] = batch["attention_mask"]
    return torch.from_numpy(ids), torch.from_numpy(mask)


def logits(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Логиты классов на выходе трансформера."""
    return model(input_ids=input_ids, attention_mask=attention_mask).logits
