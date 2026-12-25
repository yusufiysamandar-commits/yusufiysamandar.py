"""Лабораторная работа 7. Движение кора магнитного вихря.

Запуск: python lab7.py
Нужны numpy и matplotlib. Все физические параметры задаются в СИ.
Графики и таблица сохраняются в папку lab7_results рядом со скриптом.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


MU0 = 4 * np.pi * 1e-7


@dataclass(frozen=True)
class Disk:
    ms: float = 8.6e5           # А/м
    exchange: float = 1.3e-11  # Дж/м
    gamma: float = 1.76e11     # рад/(с·Тл)
    radius: float = 100e-9     # м
    thickness: float = 10e-9   # м
    alpha: float = 0.05
    q: int = 1
    p: int = 1


def parameters(disk: Disk) -> dict[str, float]:
    """Параметры модели из методических указаний, в СИ."""
    if disk.q not in (-1, 1) or disk.p not in (-1, 1):
        raise ValueError("q и p должны быть равны +1 или -1")
    if min(disk.ms, disk.exchange, disk.gamma, disk.radius, disk.thickness) <= 0 or disk.alpha < 0:
        raise ValueError("Некорректные параметры диска")
    le = np.sqrt(2 * disk.exchange / (MU0 * disk.ms**2))
    rc = 0.68 * le * (disk.thickness / le)**(1 / 3)
    if disk.radius <= rc:
        raise ValueError("Радиус диска должен превышать радиус кора")
    g = 2 * np.pi * disk.q * disk.p * disk.thickness * disk.ms / disk.gamma
    diss = -np.pi * disk.alpha * disk.ms * disk.thickness / disk.gamma * (2 + np.log(disk.radius / rc))
    stiffness = (10 / 9) * MU0 * disk.ms**2 * disk.thickness**2 / disk.radius
    den = g*g + diss*diss
    omega0 = stiffness / np.sqrt(den)
    decay = -stiffness * diss / den
    rotation = stiffness * g / den  # положительное значение означает вращение по часовой стрелке
    return dict(le=le, rc=rc, g=g, diss=diss, k=stiffness,
                omega0=omega0, decay=decay, rotation=rotation,
                d_reduced=-diss * disk.gamma / (disk.ms * disk.thickness))


def matrix(par: dict[str, float]) -> np.ndarray:
    """Матрица движения в единицах 1/нс; координаты в нм."""
    a = -par["decay"] * 1e-9
    b = par["rotation"] * 1e-9
    return np.array([[a, b], [-b, a]])


def integrate(par: dict[str, float], end_ns: float = 20, step_ns: float = 0.002) -> tuple[np.ndarray, np.ndarray]:
    """Метод Рунге–Кутты 4-го порядка для начального положения (5, 0) нм."""
    count = int(np.ceil(end_ns / step_ns))
    t = np.linspace(0, end_ns, count + 1)
    h = t[1] - t[0]
    positions = np.empty((len(t), 2))
    positions[0] = [5.0, 0.0]
    m = matrix(par)
    for i in range(count):
        pos = positions[i]
        k1 = m @ pos
        k2 = m @ (pos + h * k1 / 2)
        k3 = m @ (pos + h * k2 / 2)
        k4 = m @ (pos + h * k3)
        positions[i + 1] = pos + h * (k1 + 2*k2 + 2*k3 + k4) / 6
    return t, positions


def analytic(t: np.ndarray, par: dict[str, float]) -> np.ndarray:
    """Точное решение для x(0)=5 нм, y(0)=0."""
    envelope = 5 * np.exp(-par["decay"] * t * 1e-9)
    angle = par["rotation"] * t * 1e-9
    return np.column_stack((envelope * np.cos(angle), -envelope * np.sin(angle)))


def save_fig(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "lab7_results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.28})

    base = parameters(Disk())
    t, pos = integrate(base)
    exact = analytic(t, base)
    error = float(np.max(np.abs(pos - exact)))
    if error > 1e-5:
        raise RuntimeError(f"Слишком большая ошибка интегрирования: {error:g} нм")
    print(f"Le = {base['le']*1e9:.4f} нм; Rc = {base['rc']*1e9:.4f} нм")
    print(f"G = {base['g']:.6e}; D = {base['diss']:.6e}; k = {base['k']:.6e}")
    print(f"f0 = {base['omega0']/(2*np.pi)*1e-6:.3f} МГц; tau = {1e9/base['decay']:.4f} нс")
    print(f"Максимальное отклонение от точного решения = {error:.3e} нм")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    axes[0].plot(pos[:, 0], pos[:, 1], color="#225b91", lw=1.2)
    axes[0].scatter([5], [0], color="#bc4b32", s=24, label="Начало", zorder=3)
    axes[0].set(xlabel="x, нм", ylabel="y, нм", title="Траектория кора", aspect="equal")
    axes[0].legend()
    mask = t <= 6
    axes[1].plot(t[mask], pos[mask, 0], label="Рунге–Кутта", color="#225b91", lw=2)
    axes[1].plot(t[mask][::12], exact[mask, 0][::12], ".", label="Точное решение", color="#bc4b32", ms=3)
    axes[1].set(xlabel="t, нс", ylabel="x, нм", title="Координата кора во времени")
    axes[1].legend()
    save_fig(fig, args.out / "trajectory.png")

    fig, ax = plt.subplots(figsize=(7, 5.2))
    for alpha, color in [(0, "#333333"), (0.01, "#27836b"), (0.05, "#225b91")]:
        _, xy = integrate(parameters(Disk(alpha=alpha)))
        ax.plot(xy[:, 0], xy[:, 1], label=f"α = {alpha:g}", color=color, lw=1.35)
    ax.set(xlabel="x, нм", ylabel="y, нм", title="Влияние затухания", aspect="equal")
    ax.legend(loc="upper right")
    save_fig(fig, args.out / "damping.png")

    fig, ax = plt.subplots(figsize=(6, 4.8))
    for polarity, color in [(1, "#225b91"), (-1, "#bc4b32")]:
        t_short, xy = integrate(parameters(Disk(p=polarity)), end_ns=0.8)
        ax.plot(xy[:, 0], xy[:, 1], color=color, label=f"p = {polarity:+d}")
    ax.scatter([5], [0], color="black", s=20, zorder=3)
    ax.set(xlabel="x, нм", ylabel="y, нм", title="Смена поляризации за первые 0,8 нс", aspect="equal")
    ax.legend()
    save_fig(fig, args.out / "polarity.png")

    rows = []
    for diameter_nm in np.linspace(100, 1000, 181):
        par = parameters(Disk(radius=diameter_nm * 0.5e-9))
        rows.append((diameter_nm, par["d_reduced"], par["omega0"]/(2*np.pi)*1e-6,
                     abs(par["rotation"])/(2*np.pi)*1e-6))
    with (args.out / "diameter.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["diameter_nm", "d", "f0_MHz", "f_rotation_MHz"])
        writer.writerows(rows)
    values = np.array(rows)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
    axes[0].plot(values[:, 0], values[:, 1], color="#27836b")
    axes[0].set(xlabel="Диаметр 2R, нм", ylabel="d", title="Приведённая диссипация")
    axes[1].plot(values[:, 0], values[:, 2], label="f₀", color="#225b91")
    axes[1].plot(values[:, 0], values[:, 3], "--", label="Частота вращения", color="#bc4b32")
    axes[1].set(xlabel="Диаметр 2R, нм", ylabel="Частота, МГц", title="Зависимость частоты от диаметра")
    axes[1].legend()
    save_fig(fig, args.out / "diameter.png")

    # Проверка смены направления и отсутствия потерь при α=0.
    _, undamped = integrate(parameters(Disk(alpha=0)))
    assert np.max(np.abs(np.linalg.norm(undamped, axis=1) - 5)) < 1e-5
    _, reversed_xy = integrate(parameters(Disk(p=-1)))
    assert np.allclose(pos[:, 0], reversed_xy[:, 0])
    assert np.allclose(pos[:, 1], -reversed_xy[:, 1])


if __name__ == "__main__":
    main()
