"""Compare the phase network's predictions with its actual GA training targets."""

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from GA.gait_constants import NUM_FRAMES
from GA.kinematics import LEG_LABELS, NUM_LEGS, NUM_LEG_SEGS

JOINT_NAMES = ("coxa", "femur", "tibia")


def save_prediction_comparison(
    prediction: NDArray[np.float64],
    targets: NDArray[np.float64],
    output_directory: Path,
) -> tuple[Path, Path]:
    """Save a 24-joint comparison PNG and training reconstruction metrics as JSON.

    ``prediction`` is one (300, 8, 3) gait; ``targets`` contains N training gaits
    with shape (N, 300, 8, 3). All angles and reported errors are in radians.
    Each subplot overlays the prediction with the mean GA target and its min-max
    range. That range describes variation in the training targets, not uncertainty.

    RMSE and MAE use every original target, not only the plotted mean. Per-joint
    errors pool gaits and frames while preserving all 24 physical joints.
    These are training reconstruction scores, not held-out generalisation scores.
    Raise ValueError for empty, incorrectly shaped, or nonfinite inputs.
    """
    prediction = np.asarray(prediction, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    gait_shape = (NUM_FRAMES, NUM_LEGS, NUM_LEG_SEGS)
    if prediction.shape != gait_shape:
        raise ValueError(f"Expected prediction shape {gait_shape}, got {prediction.shape}")
    if targets.ndim != 4 or targets.shape[1:] != gait_shape or len(targets) == 0:
        raise ValueError(f"Expected nonempty targets with shape (N, {gait_shape})")
    if not np.isfinite(prediction).all() or not np.isfinite(targets).all():
        raise ValueError("Predictions and targets must contain finite angles")

    # Accumulate one gait at a time to avoid another dataset-sized residual array.
    squared_error = np.zeros((NUM_LEGS, NUM_LEG_SEGS))
    absolute_error = np.zeros_like(squared_error)
    for target in targets:
        error = prediction - target
        squared_error += np.sum(error**2, axis=0)
        absolute_error += np.sum(np.abs(error), axis=0)
    frame_examples = len(targets) * NUM_FRAMES
    joint_rmse = np.sqrt(squared_error / frame_examples)
    joint_mae = absolute_error / frame_examples
    rmse = float(np.sqrt(squared_error.sum() / targets.size))
    mae = float(absolute_error.sum() / targets.size)
    metrics = {
        "evaluation": "training_reconstruction",
        "angle_unit": "radians",
        "target_gaits": len(targets),
        "frames_per_gait": NUM_FRAMES,
        "frame_examples": frame_examples,
        "angle_values": int(targets.size),
        "rmse": rmse,
        "mae": mae,
        "per_joint": {
            leg_label: {
                joint_name: {
                    "rmse": float(joint_rmse[leg, joint]),
                    "mae": float(joint_mae[leg, joint]),
                }
                for joint, joint_name in enumerate(JOINT_NAMES)
            }
            for leg, leg_label in enumerate(LEG_LABELS)
        },
    }

    import matplotlib.pyplot as plt

    frames = np.arange(NUM_FRAMES)
    target_mean = targets.mean(axis=0)
    target_min = targets.min(axis=0)
    target_max = targets.max(axis=0)
    figure, axes = plt.subplots(NUM_LEGS, NUM_LEG_SEGS, figsize=(14, 17), sharex=True)
    for leg, leg_label in enumerate(LEG_LABELS):
        for joint, joint_name in enumerate(JOINT_NAMES):
            axis = axes[leg, joint]
            axis.fill_between(
                frames, target_min[:, leg, joint], target_max[:, leg, joint],
                color="0.8", alpha=0.5, label="GA training min-max",
            )
            axis.plot(
                frames, target_mean[:, leg, joint], color="0.3", linestyle="--",
                linewidth=1.2, label="Mean GA training target",
            )
            axis.plot(
                frames, prediction[:, leg, joint], color="tab:blue",
                linewidth=1.4, label="NN prediction",
            )
            axis.set_title(
                f"{leg_label} {joint_name} | RMSE {joint_rmse[leg, joint]:.4f} rad",
                fontsize=10,
            )
            axis.grid(alpha=0.2)
            if joint == 0:
                axis.set_ylabel("Angle (rad)")
            if leg == NUM_LEGS - 1:
                axis.set_xlabel("Frame")
    figure.suptitle(
        "NN predictions and GA targets: training reconstruction\n"
        f"{len(targets)} training gaits | All-target RMSE {rmse:.5f} rad | MAE {mae:.5f} rad",
        fontsize=14,
    )
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=3)
    figure.tight_layout(rect=(0, 0, 1, 0.93))

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    plot_path = output_directory / "prediction_vs_target.png"
    metrics_path = output_directory / "prediction_metrics.json"
    try:
        figure.savefig(plot_path, dpi=150)
    finally:
        plt.close(figure)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return plot_path, metrics_path
