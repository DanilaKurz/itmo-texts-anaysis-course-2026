"""Перерисовывает все графики курса из готовых metrics.json.

Запуск из каталога ``text-analysis``::

    .venv/bin/python scripts/make_figures.py

Пайплайны лаб не перезапускаются: рисунки собираются из уже посчитанных метрик,
поэтому перерисовка занимает секунды.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.textkit.dataset import load_lenta, stratified_split  # noqa: E402
from src.textkit.plots import ALL  # noqa: E402

ARTIFACTS = ROOT / "artifacts"


def main() -> None:
    # Для гистограммы длин нужен train — восстанавливаем его тем же сплитом.
    df = load_lenta("compact")
    train, _ = stratified_split(df, test_size=0.2, seed=42)

    # Лаба 1: fig_eda дополнительно получает train.
    art1 = ARTIFACTS / "lab1"
    m1 = json.loads((art1 / "metrics.json").read_text(encoding="utf-8"))
    for name, fn in ALL["lab1"]:
        target = art1 / f"{name}.png"
        fn(m1, train, target) if name == "fig_eda" else fn(m1, target)
        print(f"lab1/{target.name}")

    # Остальные лабы: только metrics.json.
    for lab in ("lab2", "lab3", "lab4"):
        folder = ARTIFACTS / lab
        source = folder / "metrics.json"
        if not source.exists():
            continue
        metrics = json.loads(source.read_text(encoding="utf-8"))
        for name, fn in ALL.get(lab, []):
            fn(metrics, folder / f"{name}.png")
            print(f"{lab}/{name}.png")


if __name__ == "__main__":
    main()
