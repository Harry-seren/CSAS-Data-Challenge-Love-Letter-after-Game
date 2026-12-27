from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import calibrate
import calibration
import run
from pressing_core.space import pair_models as pm, press_kit as pk


def example_fit():
    surface = pk.ValueSurface(4., np.full((68, 105), .05), .05, 400)
    structure = pk.StructureValue(surface, (0., 1., -.2, .02, .05, -.01), 3, 380)
    bank = pm.MotionBank()
    rng = np.random.default_rng(42)
    for mid in (3, 1):
        bank[mid] = np.tile([200., 15., 7., 10.], (11, 1))
        x = np.column_stack([np.ones(200), rng.normal(size=(200, 14))])
        y = rng.normal(size=(200, 4))
        bank.context[mid] = np.tile(x.T @ np.column_stack([x, y]), (11, 1, 1))
    return surface, structure, pk.Physics(v_ball=12.3), bank, np.arange(9, dtype=float)


def test_round_trip_preserves_models_and_blocks_own_matches(tmp_path):
    fit = example_fit()
    path = tmp_path / "model.npz"
    calibration.save_fit(path, fit, "WSL")
    meta, loaded = calibration.load_fit(path)
    assert meta["training_ids"] == [1, 3]
    assert loaded[2] == fit[2]
    assert loaded[1].base is loaded[0]
    np.testing.assert_array_equal(loaded[4], fit[4])
    np.testing.assert_allclose(loaded[1].at(10, 5, 4, 105, 68), fit[1].at(10, 5, 4, 105, 68))
    for frames in range(3, 11):
        assert pm.coefficients(loaded[3], 2, frames) == pm.coefficients(fit[3], 2, frames)
        np.testing.assert_allclose(pm.contextual_coefficients(loaded[3], 2, frames),
                                   pm.contextual_coefficients(fit[3], 2, frames))
    calibration.check_target(meta, dict(edition="WSL", match_id=2))
    with pytest.raises(ValueError, match="contributed"):
        calibration.check_target(meta, dict(edition="WSL", match_id=1))
    with pytest.raises(ValueError, match="league"):
        calibration.check_target(meta, dict(edition="NWSL", match_id=2))


def test_frozen_fit_is_checked_before_network_and_skips_local_training(monkeypatch, tmp_path):
    import online_data
    import online_parquet
    path = tmp_path / "model.npz"
    calibration.save_fit(path, example_fit(), "WSL")
    rows = pd.DataFrame({"match_id": [1, 2, 3, 4], "edition": ["WSL", "WSL", "WSL", "other"],
                         "date": ["1", "2", "3", "4"]})
    monkeypatch.setattr(run.pipeline.decisions, "read_matches", lambda _: rows.copy())
    monkeypatch.setattr(run.pipeline, "schedule", lambda *_: pytest.fail("local recalibration"))
    monkeypatch.setattr(online_data, "credentials", lambda: pytest.fail("unnecessary network access"))
    for ids, message in [([2, 3], "contributed"), ([4], "league")]:
        with pytest.raises(ValueError, match=message):
            next(run.online_runs(tmp_path, ids, parquet=True, calibration_path=path))
    for k in ["match", "events"]:
        folder, ext = run.pipeline.PRODUCTS[k]
        (tmp_path / folder).mkdir()
        (tmp_path / folder / f"2{ext}").touch()
    monkeypatch.setattr(online_data, "credentials", lambda: None)
    monkeypatch.setattr(online_parquet, "read_columns", lambda mid, auth: b"test")
    monkeypatch.setattr(online_parquet, "as_tracking_jsonl", lambda t: t)
    jobs = run.online_runs(tmp_path, [2], parquet=True, calibration_path=path)
    row, model = next(jobs)
    assert row["match_id"] == 2 and model[2].v_ball == 12.3
    assert set(model[3]) == {1, 3}


def test_motion_error_matches_explicit_distances():
    bank = example_fit()[3]
    sample = pm.MotionBank()
    rng = np.random.default_rng(1)
    x = np.column_stack([np.ones(10), rng.normal(size=(10, 14))])
    y = rng.normal(size=(10, 4))
    sample.context[2] = np.tile(x.T @ np.column_stack([x, y]), (11, 1, 1))
    sample.displacement_sq[2] = np.full(11, np.square(y[:, :2]).sum())
    for h in [5, 10]:
        stats = calibrate.motion_errors(sample, bank, 2, h)
        expected = x @ pm.contextual_coefficients(bank, 2, h)[:, :2]
        straight = x[:, 1:3] * 4 * h / pk.FPS
        assert stats[f"runs_{h}"] == len(x)
        assert stats[f"fitted_sse_{h}"] == pytest.approx(np.square(expected - y[:, :2]).sum())
        assert stats[f"straight_sse_{h}"] == pytest.approx(np.square(straight - y[:, :2]).sum())


def test_displacement_excludes_cross_period_steps():
    m = SimpleNamespace(n_frames=6, xy=np.zeros((6, 1, 2)), vel=np.ones((6, 1, 2)),
                        det=np.ones((6, 1), bool), period=np.array([1, 1, 0, 2, 2, 2]),
                        poss_pid=np.ones(6), pid=np.ones(1))
    samples = pk.displacement_samples(pd.DataFrame({"match_id": [1]}), step=1,
                                      horizons=(.1,), loaded={1: m})
    assert samples["all", .1].shape == (2, 4)


def test_saved_fold_check_rejects_in_sample_scoring(tmp_path):
    ids = list(calibrate.PILOT + calibrate.EXTRA)
    folds = np.repeat(np.arange(1, 6), 4)
    fixtures = pd.DataFrame(dict(match_id=ids, fold=folds, edition="WSL", edition_id=892,
                                 split="train", tracking_version=4., tracking_hz=10, events_version=3))
    fixtures.to_csv(tmp_path / "fixtures.csv", index=False)
    held = fixtures[["match_id", "fold"]].assign(
        shot_n=100, shot_sum=5, location_loss=20, structure_loss=19, lane_n=50,
        lane_loss=10, default_lane_loss=11, runs_5=10, runs_10=10, fitted_sse_5=5.,
        fitted_sse_10=20., straight_sse_5=7., straight_sse_10=25.)
    held.to_csv(tmp_path / "heldout.csv", index=False)
    surface, shape, phys, source, choice = example_fit()
    for fold in range(6):
        bank = pm.MotionBank()
        for mid in fixtures.loc[fixtures.fold.ne(fold), "match_id"]:
            bank[mid] = source[1]
            bank.context[mid] = source.context[1]
        path = tmp_path / ("wsl20.npz" if not fold else f"fold_{fold}.npz")
        calibration.save_fit(path, (surface, shape, phys, bank, choice), "WSL")
    calibrate.check_saved(tmp_path)
    overall = pd.read_csv(tmp_path / "diagnostics.csv").iloc[-1]
    assert overall.fitted_10 == pytest.approx(np.sqrt(2))
    assert overall.structure == pytest.approx(.19)
    (tmp_path / "fold_2.npz").write_bytes((tmp_path / "wsl20.npz").read_bytes())
    with pytest.raises(ValueError, match="Training IDs"):
        calibrate.check_saved(tmp_path)


def test_pass_stability_preserves_match_pairs_and_pass_counts(tmp_path):
    pd.DataFrame({"match_id": [1, 2]}).to_csv(tmp_path / "fixtures.csv", index=False)
    table = pd.DataFrame(dict(match_id=[1, 1, 2, 2], impact=["closed_space", "no_space_reduction"] * 2,
                              direction_n=[3, 2, 1, 2], epv_n=[1, 2, 1, 2],
                              mean_pass_epv=[.01, .01, .03, .05], forward_pct=[0, 50, 100, 50],
                              sideways_pct=[100, 50, 0, 50], backward_pct=[0] * 4))
    for name in ("full", "half"):
        table.to_csv(tmp_path / f"{name}_pass_by_match.csv", index=False)
    calibrate.pass_stability(tmp_path)
    result = pd.read_csv(tmp_path / "pass_stability.csv").set_index(["window", "measure"])
    row = result.loc["full", "forward_pct"]
    assert row.compression_minus_other == -25
    assert (row.lower_in_games, row.leave_min, row.leave_max) == (1, -50, 50)
    assert (row.boot_025, row.boot_975) == (-50, 50)
    assert result.loc[("half", "mean_pass_epv"), "compression_minus_other"] == pytest.approx(-.01)


def test_pass_stability_keeps_games_with_only_one_observed_group(tmp_path):
    pd.DataFrame({"match_id": [1, 2]}).to_csv(tmp_path / "fixtures.csv", index=False)
    table = pd.DataFrame(dict(match_id=[1, 2], impact=["closed_space", "no_space_reduction"],
                              direction_n=[3, 2], epv_n=[3, 2], mean_pass_epv=[.01, .02],
                              forward_pct=[0, 50], sideways_pct=[100, 50], backward_pct=[0, 0]))
    for name in ("full", "half"):
        table.to_csv(tmp_path / f"{name}_pass_by_match.csv", index=False)
    calibrate.pass_stability(tmp_path)
    result = pd.read_csv(tmp_path / "pass_stability.csv").set_index(["window", "measure"])
    row = result.loc["full", "forward_pct"]
    assert row.compression_minus_other == -50
    assert row.paired_games == row.leave_valid == 0
    assert 0 < row.boot_valid < 10000
    assert row.boot_025 == row.boot_975 == -50
