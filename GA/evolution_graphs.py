"""Save diagnostic PNGs from a trusted GA run pickle.

From the repository root::

    python -m GA.evolution_graphs recent_run.pkl

Outputs go to GA/plots/.
The population-based helpers remain available for custom on_generation callbacks.
"""

import argparse
import pickle
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from GA.gait_constants import NUM_FRAMES
from GA.kinematics import LEG_LABELS, NUM_LEG_SEGS, NUM_LEGS

PLOTS_DIRECTORY = Path(__file__).resolve().parent / "plots"

JOINT_NAMES = ("hip", "thigh", "knee")

FitnessFunction = Callable[[NDArray[np.float64]], NDArray[np.float64]]


def collect_generation_summary(
    generations: NDArray[np.float64], evaluate_fitness: FitnessFunction
) -> dict:
    """Turn saved populations into the arrays the graph helpers need.

    Args:
        generations: shape
            (num_generations+1, population_size, NUM_FRAMES, NUM_LEGS, NUM_LEG_SEGS)
            — one population snapshot per generation, including generation 0.
        evaluate_fitness: population fitness function (higher is better).
    """
    fitness_per_gen = np.array([evaluate_fitness(pop) for pop in generations])
    best_index_per_gen = fitness_per_gen.argmax(axis=1)
    best_gait_per_gen = generations[np.arange(len(generations)), best_index_per_gen]
    return {
        "best_fitness_hist": fitness_per_gen.max(axis=1),
        "mean_fitness_hist": fitness_per_gen.mean(axis=1),
        "best_gait_per_gen": best_gait_per_gen,
        "population_per_gen": generations,
        "best_ever_gait": best_gait_per_gen[-1],
    }


def plot_fitness_evolution(summary: dict, out: Path) -> Path:
    """Graph 1: best and mean fitness against generation."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(summary["best_fitness_hist"], label="Best fitness in generation")
    ax.plot(summary["mean_fitness_hist"], label="Mean fitness in generation")
    ax.set(
        xlabel="Generation",
        ylabel="Fitness (higher is better)",
        title="Fitness evolution of the GA",
    )
    ax.legend()
    fig.tight_layout()
    path = out / "graph1_fitness_evolution.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def plot_initial_vs_evolved(summary: dict, out: Path) -> Path:
    """Graph 2: 300-frame trajectories — generation-0 best vs best-ever evolved gait."""
    import matplotlib.pyplot as plt

    initial = summary["best_gait_per_gen"][0]
    evolved = summary["best_ever_gait"]

    fig, axes = plt.subplots(NUM_LEGS, NUM_LEG_SEGS, figsize=(14, 16), sharex=True)
    for leg in range(NUM_LEGS):
        for joint in range(NUM_LEG_SEGS):
            ax = axes[leg, joint]
            ax.plot(
                initial[:, leg, joint], color="grey", lw=1, label="generation 0 best"
            )
            ax.plot(evolved[:, leg, joint], color="tab:blue", lw=1, label="best ever")
            if leg == 0:
                ax.set_title(JOINT_NAMES[joint])
            if joint == 0:
                ax.set_ylabel(LEG_LABELS[leg])
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(
        "Initial vs evolved gait: joint-angle trajectories (rad) over 300 frames"
    )
    fig.tight_layout()
    path = out / "graph2_initial_vs_evolved.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def main(argv: Sequence[str] | None = None) -> None:
    """Plot saved fitness and, when available, initial versus evolved joint angles."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="trusted GA run summary .pkl")
    args = parser.parse_args(argv)
    try:
        with args.path.open("rb") as file:
            data = pickle.load(file)
        history = np.asarray(data["fitness_history"], dtype=np.float64)
        if history.ndim != 2 or history.shape[1] != 3 or len(history) == 0:
            raise ValueError(
                "expected nonempty fitness_history with mean/min/max columns"
            )
        if not np.isfinite(history).all():
            raise ValueError("fitness_history must contain finite scores")
        summary = {
            "best_fitness_hist": history[:, 2],
            "mean_fitness_hist": history[:, 0],
        }
        if "initial_best_gait" in data:
            gait_shape = (NUM_FRAMES, NUM_LEGS, NUM_LEG_SEGS)
            initial = np.asarray(data["initial_best_gait"], dtype=np.float64)
            evolved = np.asarray(data["best_gait"], dtype=np.float64)
            if initial.shape != gait_shape:
                raise ValueError(f"expected initial_best_gait with shape {gait_shape}")
            if (
                evolved.ndim != 4
                or evolved.shape[1:] != gait_shape
                or len(evolved) == 0
            ):
                raise ValueError(
                    f"expected nonempty best_gait with shape (N, {gait_shape})"
                )
            if not np.isfinite(initial).all() or not np.isfinite(evolved).all():
                raise ValueError("gaits must contain finite angles")
            summary["best_gait_per_gen"] = initial[None]
            summary["best_ever_gait"] = evolved[0]
    except (
        OSError,
        pickle.UnpicklingError,
        EOFError,
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        parser.error(f"{args.path}: {error}")

    # Save without opening a window, including on machines without a display.
    import matplotlib

    matplotlib.use("Agg")
    PLOTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    print(plot_fitness_evolution(summary, PLOTS_DIRECTORY))
    if "initial_best_gait" in data:
        print(plot_initial_vs_evolved(summary, PLOTS_DIRECTORY))
    else:
        print(
            "Skipping initial vs evolved plot: this run has no initial best gait. "
            "Run python -m GA.GA again to save it."
        )


if __name__ == "__main__":
    main()
