"""Воспроизводит серии, таблицы и графики ЛР 1."""
from pathlib import Path
from time import perf_counter

import numpy as np

from algorithm import run_ga, run_random
from experiment_io import arguments, chart_style, statistics, write_csv, write_json

COLORS = {"ga_small": "#168879", "ga_large": "#6356a5", "random": "#a55721"}


def export_plot(out, histories, settings):
    chart_style()
    import matplotlib.pyplot as plt

    labels = {"random": "Случайная выборка"}
    for method, key in (("ga_small", "sigma_start_small"), ("ga_large", "sigma_start_large")):
        scale = f"{settings[key]:g}".replace(".", ",")
        labels[method] = f"ГА: σ₀ = {scale}"

    figure, axes = plt.subplots(1, 2, figsize=(10.0, 3.75), sharey=True, layout="constrained")
    for axis, pair in zip(axes, (("ga_small", "random"), ("ga_large", "random"))):
        for method in pair:
            values = np.array(histories[method])
            steps = np.arange(values.shape[1])
            color = COLORS[method]
            axis.plot(steps, values.mean(axis=0), color=color, label=labels[method])
            axis.fill_between(steps, values.min(axis=0), values.max(axis=0),
                              color=color, alpha=0.18, linewidth=0)
        axis.set_yscale("log")
        axis.set_xlabel("Поколение / блок случайной выборки")
        axis.grid(True)
        axis.legend(loc="upper right", fontsize=8)
    axes[0].set_ylabel("Лучшее найденное f(x)")
    figure.savefig(out / "convergence.png")
    plt.close(figure)


def main():
    out, settings = arguments(Path(__file__).resolve().parent, __doc__)
    methods = {
        "ga_small": lambda seed: run_ga(settings, settings["sigma_start_small"], seed),
        "ga_large": lambda seed: run_ga(settings, settings["sigma_start_large"], seed),
        "random": lambda seed: run_random(settings, seed),
    }
    runs, traces, best = [], [], {}
    histories = {method: [] for method in methods}
    for method, run in methods.items():
        for seed in settings["seeds"]:
            start = perf_counter()
            evaluations, history, vector = run(seed)
            elapsed = perf_counter() - start
            row = {"method": method, "seed": seed, "best_f": history[-1],
                   "evaluations": evaluations, "seconds": elapsed}
            runs.append(row)
            histories[method].append(history)
            if method not in best or row["best_f"] < best[method]["best_f"]:
                best[method] = {**row, "x": vector}
            count = settings["population"] - settings["elite"]
            traces.extend({"method": method, "seed": seed, "generation": step,
                           "evaluations": settings["population"] + step * count, "best_f": value}
                          for step, value in enumerate(history))

    write_csv(out / "runs.csv", runs)
    write_csv(out / "convergence.csv", traces)
    write_json(out / "best_solutions.json", best)
    write_csv(out / "summary.csv", (
        {"method": method, "n": len(values), **statistics(row[-1] for row in values),
         "mean_seconds": statistics(r["seconds"] for r in runs if r["method"] == method)["mean"]}
        for method, values in histories.items()
    ))
    export_plot(out, histories, settings)


if __name__ == "__main__":
    main()
