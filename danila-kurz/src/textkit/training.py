"""Цикл обучения классификатора с ранней остановкой — общий для BiLSTM и BERT.

Одной и той же процедурой обучаются обе сети лабы 4, чтобы сравнение в
бенчмарке было честным: одни веса классов, одна ранняя остановка по macro F1
на валидации, одинаковая история по эпохам. Метрики train считаются в режиме
оценки (без dropout) и на подвыборке — только так разрыв train/validation
видно честно и без лишнего времени.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import torch
from torch import nn
from torch.nn.utils import clip_grad_norm_

from src.textkit.evaluate import macro_f1

Data = tuple[torch.Tensor, ...]  # (входы…, метки)


def clock() -> float:
    """Монотонные часы для замеров длительности — их использует и сценарий.

    В отличие от ``time.time()`` они не идут, пока машина спит: на macOS
    ``time.monotonic()`` читает ``CLOCK_UPTIME_RAW``, который по man-странице
    «не увеличивается, пока система спит» (проверено: показания совпадают).
    Обычные часы однажды приписали эпохе обучения 18 724 секунды вместо трёх
    минут — процесс был исправен, но компьютер засыпал.
    """
    return time.monotonic()

TRAIN_EVAL_DOCS = 20_000         # сколько документов train хватает для кривых обучения


# Эпоха длиннее — в неё попал сон машины: обычная эпоха занимает от секунд
# до минут. Часы обучения теперь монотонные и сон не считают, но прогоны до
# этого исправления хранят системное время, и оценка нужна им.
AWAKE_LIMIT = 1000


def estimate_minutes(entry: dict) -> float:
    """Оценка времени обучения: все эпохи × средняя длительность эпох без простоя.

    ``entry`` — запись модели с историей по эпохам (ключ ``history``). Оценка
    завышена, если часть эпох шла при загрузке машины, но не зависит от того,
    сколько часов процесс простаивал во время сна.
    """
    awake = [point["seconds"] for point in entry["history"] if point["seconds"] < AWAKE_LIMIT]
    return sum(awake) / len(awake) * len(entry["history"]) / 60


def balanced_weights(labels: torch.Tensor) -> torch.Tensor:
    """Веса классов обратно пропорционально их частоте, в среднем равные единице.

    То же, что ``class_weight='balanced'`` у sklearn: редкий «Бизнес» получает
    примерно в десять раз больший вес, чем «Экономика».
    """
    classes, counts = torch.unique(labels, return_counts=True)
    # float32, а не float64: MPS не поддерживает двойную точность.
    weights = len(labels) / (len(classes) * counts.to(torch.float32))
    return (weights / weights.mean()).to(torch.float32)


def predict(model, data: Data, score: Callable, batch_size: int) -> np.ndarray:
    """Логиты модели на данных без градиентов."""
    model.eval()
    inputs, labels = data[:-1], data[-1]
    outputs = []
    with torch.no_grad():
        for start in range(0, len(labels), batch_size):
            logits = score(model, *[part[start:start + batch_size] for part in inputs])
            outputs.append(logits.float().cpu().numpy())
    return np.concatenate(outputs)


def _assess(model, data: Data, score, batch_size: int, loss_fn) -> tuple[float, float]:
    """Потери и macro F1 на данных в режиме оценки.

    Логиты уже собраны на CPU, поэтому и веса классов берутся с CPU: смешивать
    устройства в одной операции нельзя (MPS это прямо запрещает).
    """
    logits = predict(model, data, score, batch_size)
    labels = data[-1].cpu()
    loss = float(nn.functional.cross_entropy(torch.from_numpy(logits), labels, weight=loss_fn.weight.cpu()))
    return loss, macro_f1(labels.numpy(), logits.argmax(axis=1))


def fit(
    model,
    train: Data,
    val: Data,
    score: Callable,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    patience: int,
    clip: float = 1.0,
    weight_decay: float = 0.0,
    warmup: float = 0.0,
    seed: int = 42,
    report: Callable[[str], None] | None = None,
) -> dict:
    """Обучает модель с ранней остановкой и возвращает историю и лучшие веса.

    Parameters:
        model: сеть; обучаются только параметры с ``requires_grad=True``.
        train, val: кортежи тензоров «входы…, метки», уже лежащие на устройстве.
        score: функция ``score(model, *входы)`` → логиты.
        epochs: максимум эпох.
        batch_size: размер батча.
        lr: скорость обучения AdamW.
        patience: сколько эпох без роста macro F1 на валидации выдержать.
        clip: ограничение нормы градиента.
        weight_decay: затухание весов AdamW.
        warmup: доля шагов линейного разогрева; после него скорость линейно
            падает до нуля. При нуле скорость постоянная.
        seed: зерно инициализации и перемешивания.
        report: функция, которой после каждой эпохи передаётся строка с итогами
            (для длинных обучений нужен видимый прогресс).

    Returns:
        dict: ``history`` по эпохам, ``best_state`` (веса лучшей эпохи, на CPU),
        ``best_epoch``, ``best_val_f1``, ``seconds`` чистого обучения.
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    labels = train[-1]
    n = len(labels)
    # Метрики train для кривых считаются на равномерной подвыборке, а не на
    # всей выборке: полный проход в режиме оценки стоил бы трети эпохи, а для
    # картины переобучения двадцати тысяч документов достаточно.
    stride = max(1, n // TRAIN_EVAL_DOCS)
    train_eval = tuple(part[::stride] for part in train)
    loss_fn = nn.CrossEntropyLoss(weight=balanced_weights(labels).to(labels.device))
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=weight_decay)

    total_steps = -(-n // batch_size) * epochs
    warm_steps = int(total_steps * warmup)

    def multiplier(step: int) -> float:
        if not warm_steps:
            return 1.0
        if step < warm_steps:
            return (step + 1) / warm_steps
        return max((total_steps - step) / (total_steps - warm_steps), 1e-6)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)
    started = time.monotonic()
    history: list[dict] = []
    best_f1, best_state, best_epoch, stale = -1.0, None, 0, 0

    for epoch in range(1, epochs + 1):
        tick = time.monotonic()
        epoch_lr = float(scheduler.get_last_lr()[0])
        model.train()
        order = torch.randperm(n, generator=generator).to(labels.device)
        # Сумма потерь копится на устройстве: ``float()`` на каждом шаге
        # заставлял бы MPS синхронизироваться сотни раз за эпоху.
        running = torch.zeros((), device=labels.device)
        for start in range(0, n, batch_size):
            batch = order[start:start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(score(model, *[part[batch] for part in train[:-1]]), labels[batch])
            loss.backward()
            clip_grad_norm_(trainable, clip)
            optimizer.step()
            scheduler.step()
            running += loss.detach() * len(batch)

        train_loss, train_f1 = _assess(model, train_eval, score, batch_size, loss_fn)
        val_loss, val_f1 = _assess(model, val, score, batch_size, loss_fn)
        history.append(
            {
                "epoch": epoch,
                "train_loss_running": round(float(running) / n, 4),
                "train_loss": round(train_loss, 4),
                "train_f1": round(train_f1, 4),
                "val_loss": round(val_loss, 4),
                "val_f1": round(val_f1, 4),
                "lr": epoch_lr,
                "seconds": round(time.monotonic() - tick, 1),
            }
        )
        if report is not None:
            last = history[-1]
            report(
                f"эпоха {epoch}/{epochs}: loss train {last['train_loss']:.4f} / val {last['val_loss']:.4f}, "
                f"F1 train {last['train_f1']:.4f} / val {last['val_f1']:.4f}, {last['seconds']} c"
            )
        if val_f1 > best_f1:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            # Лучшая эпоха копируется на CPU: на устройстве она держала бы
            # второй экземпляр всех весов всё оставшееся обучение.
            best_state = {
                key: value.detach().to("cpu", copy=True) for key, value in model.state_dict().items()
            }
        else:
            stale += 1
            if stale >= patience:
                break

    return {
        "history": history,
        "best_state": best_state,
        "best_epoch": best_epoch,
        "best_val_f1": round(best_f1, 4),
        "seconds": round(time.monotonic() - started, 1),
    }
