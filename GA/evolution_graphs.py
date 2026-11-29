"""Diagnostic graphs for a GA run collected via ``run_GA``'s ``on_generation``.

Usage (from the repository root)::

    from pathlib import Path
    import numpy as np
    from GA.GA import run_GA, evaluate_fitness, tournament_selection
    from GA.evolution_graphs import (
        collect_generation_summary,
        plot_fitness_evolution,
        plot_initial_vs_evolved,
    )

    populations = []

    def on_generation(generation, fitness, population):
        populations.append(population.copy())

    run_GA(
        population_size=60,
        num_generations=150,
        crossover_rate=0.6,
        mutation_rate=0.002,
        mutation_std=0.01,
        selection_method=tournament_selection,
        on_generation=on_generation,
    )
    generations = np.asarray(populations)
    summary = collect_generation_summary(generations, evaluate_fitness)
    out_dir = Path(".")
    plot_fitness_evolution(summary, out_dir)
    plot_initial_vs_evolved(summary, out_dir)

Graphs produced:
    graph1_fitness_evolution.png   best and mean fitness per generation
    graph2_initial_vs_evolved.png  generation-0 best vs best-ever trajectories

``collect_generation_summary`` assumes the single-elite policy in ``run_GA``
(the previous generation's best individual is carried into the next one
unchanged), so best fitness per generation is monotonically non-decreasing.
The best individual of the final generation is therefore also the best-ever
and is used as "evolved" in graph 2.
"""

from pathlib import Path
from typing import Callable

import numpy as np
from numpy.typing import NDArray

from GA.kinematics import LEG_LABELS, NUM_LEGS, NUM_LEG_SEGS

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
            ax.plot(initial[:, leg, joint], color="grey", lw=1, label="generation 0 best")
            ax.plot(evolved[:, leg, joint], color="tab:blue", lw=1, label="best ever")
            if leg == 0:
                ax.set_title(JOINT_NAMES[joint])
            if joint == 0:
                ax.set_ylabel(LEG_LABELS[leg])
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Initial vs evolved gait: joint-angle trajectories (rad) over 300 frames")
    fig.tight_layout()
    path = out / "graph2_initial_vs_evolved.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
