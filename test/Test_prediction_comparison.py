"""Check that NN comparison evidence measures every GA training target."""

import json

import matplotlib.image as mpimg
import numpy as np
import pytest

from NN.NN import generate_phase_gait, train_network


def test_train_network_writes_comparison(tmp_path):
    """Comparison errors must describe the final network and all training gaits."""
    targets = np.zeros((2, 300, 8, 3))
    targets[1] = 0.25
    np.savez(tmp_path / "run_training.npz", gaits=targets)
    output = tmp_path / "output"

    network = train_network(tmp_path, output / "model.pkl", epochs=1)

    assert (output / "prediction_vs_target.png").is_file()
    assert mpimg.imread(output / "prediction_vs_target.png").std() > 0
    metrics = json.loads((output / "prediction_metrics.json").read_text())
    errors = generate_phase_gait(network)[None] - targets
    assert metrics["rmse"] == pytest.approx(np.sqrt(np.mean(errors**2)))
    assert metrics["mae"] == pytest.approx(np.mean(np.abs(errors)))


def test_save_prediction_comparison(tmp_path):
    """Opposite target errors cannot cancel; each physical joint keeps its own score."""
    from NN.evaluation import save_prediction_comparison

    prediction = np.zeros((300, 8, 3))
    targets = np.ones((2, 300, 8, 3))
    targets[0] = -1
    # This joint has errors of -2 and +2; the other 23 have errors of -1 and +1.
    targets[:, :, 7, 2] *= 2

    plot_path, metrics_path = save_prediction_comparison(prediction, targets, tmp_path)
    assert mpimg.imread(plot_path).std() > 0
    metrics = json.loads(metrics_path.read_text())
    assert metrics["evaluation"] == "training_reconstruction"
    assert metrics["angle_unit"] == "radians"
    assert metrics["target_gaits"] == 2
    assert metrics["frames_per_gait"] == 300
    assert metrics["rmse"] == pytest.approx(np.sqrt(27 / 24))
    assert metrics["mae"] == pytest.approx(25 / 24)
    assert metrics["per_joint"]["L1"]["coxa"] == {"rmse": 1.0, "mae": 1.0}
    assert metrics["per_joint"]["R1"]["tibia"] == {"rmse": 2.0, "mae": 2.0}

    # A single perfectly reconstructed gait should also produce valid zero-error evidence.
    _, metrics_path = save_prediction_comparison(prediction, prediction[None], tmp_path)
    metrics = json.loads(metrics_path.read_text())
    assert metrics["rmse"] == 0
    assert metrics["mae"] == 0

    for bad_prediction, bad_targets in (
        (prediction[:299], targets),
        (prediction, targets[:, :299]),
        (prediction, targets[:0]),
        (prediction, targets[0]),
        (prediction, np.full_like(targets, np.nan)),
        (np.full_like(prediction, np.inf), targets),
    ):
        output = tmp_path / "invalid"
        with pytest.raises(ValueError):
            save_prediction_comparison(bad_prediction, bad_targets, output)
        assert not output.exists()
