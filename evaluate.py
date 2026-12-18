import sys
from collections import defaultdict
from pathlib import Path
from time import perf_counter_ns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def features(a, row, kind):
    r, c, n = int(row.root_r), int(row.root_c), int(row.n)
    wind = [row.wind_strength * np.cos(row.wind_angle),
            row.wind_strength * np.sin(row.wind_angle)]

    def stats(g):
        built = (g == 1) | (g == 2)
        return [built.sum() / max(1, int((g != 0).sum())),
                (g == 1).sum() / max(1, int(built.sum()))]

    x = list(wind)
    if kind in ("global", "hybrid"):
        x += stats(a)
    if kind in ("local", "hybrid"):
        radius = 5
        window = a[max(0, r-radius):r+radius+1,
                   max(0, c-radius):c+radius+1]
        x += stats(window)
        x += [float(a[r, c] == 1), min(r, c, n-1-r, n-1-c) / n]
    return np.asarray(x, dtype=float).reshape(1, -1)


def demo(path, a):
    arrival = np.loadtxt(path / "arrival.txt", dtype=int)
    end = int(arrival.max()) + 3
    cmap = ListedColormap(["#dedede", "#c8a471", "#7c98ae",
                           "#f3eee5", "#fa6d2d", "#383838"])
    fig, ax = plt.subplots(figsize=(6, 6))
    im = ax.imshow(a, cmap=cmap, vmin=0, vmax=5, interpolation="nearest")
    ax.set_axis_off()

    def update(t):
        grid = a.copy()
        lit = (arrival >= 0) & (arrival <= t)
        grid[lit & (t - arrival < 3)] = 4
        grid[lit & (t - arrival >= 3)] = 5
        im.set_data(grid)
        ax.set_title(f"GraphFire simulation · step {t} · {lit.sum()} ignited")
        return (im,)

    animation = FuncAnimation(fig, update, frames=range(end + 1))
    animation.save(path / "demo.gif", writer=PillowWriter(fps=4))
    plt.close(fig)


def evaluate(path):
    df = pd.read_csv(path / "dataset.csv")
    rows = list(df.itertuples(index=False))
    layouts = {i: np.loadtxt(path / f"layout_{i}.txt", dtype=int)
               for i in sorted(df.layout_id.unique())}
    groups = df.layout_id.to_numpy()
    y = df.mean_ignited_fraction.to_numpy()
    train, test = next(GroupShuffleSplit(
        n_splits=1, test_size=0.25, random_state=42
    ).split(df, y, groups=groups))
    assert not set(groups[train]) & set(groups[test])

    splits = df[["layout_id", "scenario_id"]].copy()
    splits["split"] = "train"
    splits.loc[test, "split"] = "test"
    splits.to_csv(path / "split.csv", index=False)

    def forest():
        return RandomForestRegressor(n_estimators=100, random_state=42,
                                     n_jobs=1)

    configs = [
        ("Mean predictor", "global", DummyRegressor()),
        ("Ridge", "hybrid", make_pipeline(StandardScaler(), Ridge())),
        ("Random Forest", "global", forest()),
        ("Random Forest", "local", forest()),
        ("Random Forest", "hybrid", forest()),
    ]
    matrices, results = {}, []
    for name, kind, model in configs:
        if kind not in matrices:
            matrices[kind] = np.vstack(
                [features(layouts[r.layout_id], r, kind) for r in rows])
        x = matrices[kind]
        t0 = perf_counter_ns()
        model.fit(x[train], y[train])
        fit_ms = (perf_counter_ns() - t0) / 1e6
        err = model.predict(x[test]) - y[test]

        # Warm up, then time feature extraction plus one prediction.
        # Both pipelines start from an already loaded layout.
        model.predict(x[test[:1]])
        query_ms = []
        for i in test:
            row = rows[i]
            a = layouts[row.layout_id]
            repeats = []
            for _ in range(3):
                t0 = perf_counter_ns()
                model.predict(features(a, row, kind))
                repeats.append((perf_counter_ns() - t0) / 1e6)
            query_ms.append(np.median(repeats))

        simulator_ms = df.iloc[test].simulation_ms.to_numpy()
        sim_median = float(np.median(simulator_ms))
        ml_median = float(np.median(query_ms))
        results.append({
            "model": name, "features": kind,
            "test_layouts": len(set(groups[test])), "test_scenarios": len(test),
            "MAE_percentage_points": 100 * np.mean(np.abs(err)),
            "RMSE_percentage_points": 100 * np.sqrt(np.mean(err**2)),
            "fit_ms": fit_ms, "simulator_median_ms": sim_median,
            "surrogate_median_ms": ml_median,
            "speedup": sim_median / ml_median,
        })

    report = pd.DataFrame(results)
    report.to_csv(path / "evaluation.csv", index=False)
    print(f"\n{path}\n{report.to_string(index=False, float_format='%.4f')}")
    widths = df.approx_half_width
    print(f"Production rows with estimated half-width <= 0.03: "
          f"{(widths <= 0.03).sum()}/{len(df)}")
    print(f"Production rows with zero observed SD: "
          f"{(df.sd_ignited_fraction == 0).sum()}/{len(df)}")
    demo(path, layouts[0])
    main = report.iloc[-1]
    return int(df.n.iloc[0]), main.simulator_median_ms, main.surrogate_median_ms


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python evaluate.py RESULTS_DIR [RESULTS_DIR ...]")
    by_q = defaultdict(list)
    for arg in sys.argv[1:]:
        path = Path(arg)
        cfg = dict(line.split("=", 1) for line in
                   (path / "config.txt").read_text().splitlines())
        by_q[cfg["q"]].append(evaluate(path))
    for q, points in by_q.items():
        if len({p[0] for p in points}) < 2:
            continue
        n, sim, ml = zip(*sorted(points))
        fig, ax = plt.subplots()
        ax.plot(n, sim, "o-", label="C++ simulator: all runs")
        ax.plot(n, ml, "o-", label="Python Random Forest: hybrid inputs")
        ax.set(xlabel="Grid side (cells)", ylabel="Median query time (ms)",
               title=f"GraphFire · q={q}")
        ax.legend()
        fig.tight_layout()
        fig.savefig(f"timing_q{q}.png", dpi=160)
        plt.close(fig)
