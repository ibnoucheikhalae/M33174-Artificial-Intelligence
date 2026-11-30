"""Saved GA runs produce diagnostic PNGs without rerunning evolution."""

import pickle

import matplotlib.image as mpimg
import numpy as np
import pytest

from GA import evolution_graphs


@pytest.mark.parametrize("has_initial", [True, False])
def test_main(tmp_path, monkeypatch, capsys, has_initial):
    """Write readable PNGs for new runs and explain the missing plot for old ones."""
    data = {
        "fitness_history": np.array([[0.1, 0.0, 0.2], [0.2, 0.1, 0.4]]),
        "best_gait": np.full((1, 300, 8, 3), 0.1),
    }
    if has_initial:
        data["initial_best_gait"] = np.zeros((300, 8, 3))
    source = tmp_path / "run.pkl"
    with source.open("wb") as file:
        pickle.dump(data, file)
    out = tmp_path / "plots"
    monkeypatch.setattr(evolution_graphs, "PLOTS_DIRECTORY", out, raising=False)
    evolution_graphs.main([str(source)])
    names = ["graph1_fitness_evolution.png"]
    if has_initial:
        names.append("graph2_initial_vs_evolved.png")
    assert sorted(path.name for path in out.iterdir()) == sorted(names)
    for name in names:
        assert mpimg.imread(out / name).std() > 0
    messages = capsys.readouterr().out
    assert str(out / names[0]) in messages
    if not has_initial:
        assert "initial" in messages.lower()
        assert "skip" in messages.lower()


def test_main_missing_file(tmp_path, capsys):
    """Report a bad input path as a command-line error."""
    with pytest.raises(SystemExit) as error:
        evolution_graphs.main([str(tmp_path / "missing.pkl")])
    assert error.value.code == 2
    assert "missing.pkl" in capsys.readouterr().err


@pytest.mark.parametrize(
    "updates",
    [
        {"fitness_history": []},
        {"fitness_history": [[0.1, 0.0, np.nan]]},
        {"initial_best_gait": None},
        {"initial_best_gait": np.zeros((8, 3))},
        {"best_gait": np.empty((0, 300, 8, 3))},
        {"best_gait": np.full((1, 300, 8, 3), np.inf)},
    ],
)
def test_main_invalid_data(tmp_path, monkeypatch, capsys, updates):
    """Reject malformed diagnostics before writing any plots."""
    data = {
        "fitness_history": [[0.1, 0.0, 0.2]],
        "initial_best_gait": np.zeros((300, 8, 3)),
        "best_gait": np.ones((1, 300, 8, 3)),
    }
    data.update(updates)
    source = tmp_path / "invalid.pkl"
    with source.open("wb") as file:
        pickle.dump(data, file)
    out = tmp_path / "plots"
    monkeypatch.setattr(evolution_graphs, "PLOTS_DIRECTORY", out)
    with pytest.raises(SystemExit) as error:
        evolution_graphs.main([str(source)])
    assert error.value.code == 2
    assert "invalid.pkl" in capsys.readouterr().err
    assert not out.exists()
