from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch
from .statistics import confidence_interval
from .illustration import explanatory_case

COLORS = ("#387ada", "#dc8a43", "#34a289", "#aa6bb1", "#748597", "#c85a70", "#777777")


def save_figure(figure, folder, name):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf", "svg"):
        figure.savefig(folder / f"{name}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(figure)


def schematics(folder):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    left, right = axes
    for x in range(5):
        left.plot([x, x], [0, 3], color="#ccd5d9")
    for y in range(4):
        left.plot([0, 4], [y, y], color="#ccd5d9")
    left.add_patch(Circle((1, 1), .65, color="#83d7c2", alpha=.4))
    left.scatter([1], [1], s=150, color=COLORS[0], label="Agent")
    left.scatter([4], [3], s=180, marker="*", color=COLORS[2], label="Target")
    for dx, dy in ((0, 1), (1, 0), (-1, 0)):
        left.annotate("", (1 + .7 * dx, 1 + .7 * dy), (1, 1), arrowprops={"arrowstyle": "->", "color": COLORS[0]})
    left.text(2.2, .6, "Remote traffic\nis unobserved", color="#60717c")
    left.set(xlim=(-.4, 4.4), ylim=(-.5, 3.8), aspect="equal", title="(a) Local observation, global destination")
    left.legend(loc="upper left", frameon=False)
    left.axis("off")
    labels = ["Observation (12)", "Encoder: 12 -> N", "Action matrices: M[a]", "Latent rollout + reward", "Exhaustive horizon search", "Execute first action"]
    for i, label in enumerate(labels):
        y = 5 - i
        right.add_patch(FancyBboxPatch((.1, y - .23), 3.8, .5, boxstyle="round,pad=0.08",
                                       facecolor="#edf3fb", edgecolor=COLORS[0]))
        right.text(2, y, label, ha="center", va="center", fontsize=10)
        if i < len(labels) - 1:
            right.annotate("", (2, y - .68), (2, y - .33), arrowprops={"arrowstyle": "->"})
    right.set(xlim=(0, 4), ylim=(-.5, 5.7), title="(b) Reconstructed AGRP architecture")
    right.axis("off")
    fig.tight_layout()
    save_figure(fig, folder, "figure_1")


def illustrative_figure(folder):
    summary, recordings = explanatory_case(Path(folder).parent / "illustrative_case")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, name, color in zip(axes, ("short", "detour"), COLORS):
        data = recordings[name]
        path = np.array(data["frames"][-1]["path"])
        for x in range(3):
            ax.plot([x, x], [0, 2], color="#ced7da", lw=4)
        for y in range(3):
            ax.plot([0, 2], [y, y], color="#ced7da", lw=4)
        ax.plot(path[:, 0], path[:, 1], "o-", color=color, lw=3)
        ax.scatter([2], [1], marker="*", s=250, color=COLORS[2], zorder=4)
        item = summary["routes"][name]
        ax.set_title(f"{name.title()}: {item['distance']} edges, {item['steps']} steps ({item['waits']} waiting)")
        ax.set(xlim=(-.4, 2.4), ylim=(2.3, -.4), aspect="equal")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
    fig.suptitle("Selected explanatory case: signal seed 20, period 12; no background traffic", fontsize=11)
    fig.tight_layout()
    save_figure(fig, folder, "figure_2")


def draw_snapshot(ax, frame):
    try:
        from ..rendering.renderer import TrafficRenderer
        renderer = TrafficRenderer()
        try:
            image = renderer.render(frame, mode="Evaluation")
            ax.imshow(image[88:726, 20:930])
        finally:
            renderer.close()
    except ImportError:
        for a, b in frame["edges"]:
            ax.plot([a[0], b[0]], [a[1], b[1]], color="#9eaeb9", lw=4)
        ax.scatter(*frame["position"], color=COLORS[0], s=90)
        ax.scatter(*frame["target"], color=COLORS[2], s=130, marker="*")
        ax.invert_yaxis()
    ax.axis("off")


def comparison_figures(root, entries, final, folder):
    entries = [entry for entry in entries if entry["stage"] == "comparison"]
    if not entries:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.1))
    first = entries[0]
    first_row = final[(final.stage == "comparison") & (final.label == first["label"]) &
                      (final.training_seed == first["training_seed"])].iloc[0]
    frame = json.loads((root / first["path"] / first_row.evaluation_dir / "trajectory_000.json").read_text(encoding="utf-8"))["frames"][0]
    draw_snapshot(axes[0], frame)
    axes[0].set_title("Traffic environment (review view)", fontsize=12)
    labels = list(dict.fromkeys(entry["label"] for entry in entries))
    count_labels = []
    rng = np.random.default_rng(0)
    for i, label in enumerate(labels):
        steps = []
        total, successes = 0, 0
        for _, row in final[(final.stage == "comparison") & (final.label == label)].iterrows():
            episodes = pd.read_csv(root / row["path"] / row.evaluation_dir / "episodes.csv")
            total += len(episodes)
            successes += int((episodes.success.astype(str).str.lower() == "true").sum())
            steps.extend(np.minimum(episodes.steps.to_numpy(), 140).tolist())
        count_labels.append(f"{label}\n{successes}/{total} successful")
        if steps:
            axes[1].scatter(i + rng.uniform(-.16, .16, len(steps)), steps, s=12,
                            color=COLORS[i % len(COLORS)], alpha=.4, zorder=2)
            axes[1].boxplot([steps], positions=[i], widths=.45, showfliers=False,
                            medianprops={"color": "black", "linewidth": 1.6},
                            boxprops={"linewidth": 1.3}, manage_ticks=False, zorder=3)
        else:
            axes[1].text(i, .5, "No data", rotation=90, va="center", ha="center", transform=axes[1].get_xaxis_transform())
    axes[1].axhline(140, color="#66717b", linestyle="--", linewidth=.8, alpha=.65, zorder=1)
    axes[1].set_xticks(range(len(labels)), count_labels, rotation=15)
    axes[1].set_yticks(np.arange(0, 141, 20))
    axes[1].set(xlim=(-.6, len(labels) - .4), ylim=(-5, 150), ylabel="Steps (display capped at 140)")
    axes[1].set_title("All test episodes", fontsize=12)
    axes[1].grid(axis="y", alpha=.2)
    fig.subplots_adjust(left=.025, right=.985, top=.9, bottom=.26, wspace=.25)
    fig.text(.56, .035, "Episodes exceeding the truncation threshold\nare counted as 140 steps.",
             ha="left", va="bottom", fontsize=10, color="#333333",
             bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f5f7f9", "edgecolor": "#cbd2d8"})
    save_figure(fig, folder, "figure_3")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, metric, title in zip(axes, ("success_rate", "mean_capped_steps"), ("Success rate", "Mean capped steps")):
        for i, label in enumerate(labels):
            values = final[(final.stage == "comparison") & (final.label == label)][metric]
            stats = confidence_interval(values)
            mean = stats["mean"]
            error = (stats["ci_high"] - mean) if stats["ci_high"] is not None else 0
            ax.errorbar(i, mean, yerr=error, fmt="o", capsize=5, color=COLORS[i % len(COLORS)])
        ax.set_xticks(range(len(labels)), labels, rotation=15)
        ax.set_title(title + " (seed means, 95% t CI)")
        ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    save_figure(fig, folder, "success_and_capped_steps")


def curve_with_ci(ax, frame, x, y, label, color):
    if y not in frame:
        return False
    points = []
    for coordinate, group in frame.groupby(x):
        stats = confidence_interval(group[y])
        if stats["mean"] is not None:
            points.append((coordinate, stats["mean"], stats["ci_low"], stats["ci_high"]))
    if not points:
        return False
    xx, means, low, high = zip(*points)
    ax.plot(xx, means, label=label, color=color, lw=1.5, marker="o" if len(points) < 15 else None, ms=3)
    ax.fill_between(xx, [m if l is None else l for m, l in zip(means, low)],
                    [m if h is None else h for m, h in zip(means, high)], alpha=.12, color=color)
    return True


def sensitivity_figures(root, entries, curves, folder):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    dimensions = [e for e in entries if e["stage"] == "dimensions"]
    for index, dim in enumerate(sorted({e["latent_dim"] for e in dimensions})):
        loss_frames = []
        for entry in dimensions:
            if entry["latent_dim"] == dim:
                file = root / entry["path"] / "training_losses.csv"
                if file.stat().st_size:
                    data = pd.read_csv(file)
                    data["training_seed"] = entry["training_seed"]
                    loss_frames.append(data)
        if loss_frames:
            losses = pd.concat(loss_frames, ignore_index=True)
            for ax, metric in zip(axes[0], ("dynamics_loss", "reward_loss")):
                curve_with_ci(ax, losses, "updates", metric, f"N={dim}", COLORS[index % len(COLORS)])
        selected = curves[(curves.stage == "dimensions") & (curves.latent_dim == dim)] if not curves.empty else pd.DataFrame()
        if not selected.empty:
            curve_with_ci(axes[1, 0], selected, "updates", "mean_success_steps", f"N={dim}", COLORS[index % len(COLORS)])
    horizons = curves[curves.stage == "horizon_frozen"] if not curves.empty else pd.DataFrame()
    if not horizons.empty:
        for index, horizon in enumerate(sorted(horizons.horizon.dropna().unique())):
            curve_with_ci(axes[1, 1], horizons[horizons.horizon == horizon], "updates", "mean_success_steps",
                          f"k={int(horizon)}", COLORS[index % len(COLORS)])
    titles = ("(a) Dimension-normalized latent L1 loss", "(b) Reward Huber loss",
              "(c) Success steps by latent dimension", "(d) Success steps: same model, different horizons")
    for ax, title in zip(axes.flat, titles):
        ax.set(title=title, xlabel="Training updates")
        ax.grid(alpha=.2)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8)
        else:
            ax.text(.5, .5, "No successful evaluations / no data", ha="center", va="center", transform=ax.transAxes)
            ax.set_yticks([])
    for ax, stage in zip(axes[1], ("dimensions", "horizon_frozen")):
        subset = curves[curves.stage == stage]
        if not subset.empty:
            minimum, maximum = subset.updates.min(), subset.updates.max()
            margin = max(1, (maximum - minimum) * .05)
            ax.set_xlim(minimum - margin, maximum + margin)
    fig.suptitle("Raw means across independent training seeds; shaded 95% t intervals", fontsize=11)
    fig.tight_layout()
    save_figure(fig, folder, "figure_4")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, stage in zip(axes, ("dimensions", "horizon_frozen")):
        subset = curves[curves.stage == stage]
        for i, (label, group) in enumerate(subset.groupby("label", sort=True)):
            curve_with_ci(ax, group, "updates", "success_rate", label, COLORS[i % len(COLORS)])
        ax.set(title=stage.replace("_", " "), xlabel="Training updates", ylabel="Success rate")
        ax.grid(alpha=.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend()
    fig.tight_layout()
    save_figure(fig, folder, "sensitivity_success_rates")


def training_progress_figure(root, entries, folder):
    """Current AGRP curve with its checkpoint history; one line per training seed."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    metrics = ("success_rate", "mean_capped_steps", "latent_variance", "rollout_reward_mae")
    titles = ("Evaluation success rate", "Mean capped steps", "Latent variance", "Rollout reward MAE")
    for index, entry in enumerate(e for e in entries if e["stage"] == "comparison" and e["method"] == "agrp"):
        directory = root / entry["path"]
        frames = []
        visited = set()
        while directory not in visited:
            visited.add(directory)
            curve = pd.read_csv(directory / "evaluation_curve.csv")
            frames.append(curve[curve.horizon == entry["horizon"]])
            metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
            continuation = metadata.get("continuation")
            if not continuation:
                break
            directory = Path(continuation["checkpoint"]).parent
            if not (directory / "evaluation_curve.csv").exists():
                break
        curve = pd.concat(frames).sort_values("training_steps").drop_duplicates("training_steps", keep="first")
        for ax, metric, title in zip(axes.flat, metrics, titles):
            if metric in curve:
                ax.plot(curve.training_steps, curve[metric], "o-", color=COLORS[index % len(COLORS)],
                        label=f"AGRP seed {entry['training_seed']}", ms=4)
            ax.set(title=title, xlabel="Cumulative training interactions")
            ax.grid(alpha=.2)
            ax.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))
    axes[0, 0].set_ylim(-.025, 1.025)
    axes[1, 0].set_yscale("symlog", linthresh=1e-6)
    for ax in axes.flat:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=9)
    fig.tight_layout()
    save_figure(fig, folder, "agrp_training")
