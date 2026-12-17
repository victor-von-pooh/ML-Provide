import numpy as np
import pytest
from ml_inference.uplift import qini_coefficient

from ml_provide import qini_tests
from ml_provide.qini_tests import qini_interval, resampled_qini


def trial(
    rows: int, lift: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    処置を無作為に配った記録と効果の見積もりを作る関数

    見積もりが 0 より大きい行だけ, 処置で結果が 1 になる確率が lift だけ
    上がる

    Parameters
    ----------
    rows: int
        行の数
    lift: float
        見積もりが 0 より大きい行の, 処置で上がる確率
    seed: int
        乱数の種

    Returns
    ----------
    found: tuple[np.ndarray, np.ndarray, np.ndarray]
        見積もり, 処置 (0 と 1), 結果 (0 と 1)
    """
    rng = np.random.default_rng(seed)
    scores = rng.normal(size=rows)
    treatment = rng.integers(0, 2, rows).astype(np.float64)
    chance = 0.3 + lift * treatment * (scores > 0)
    outcome = (rng.random(rows) < chance).astype(np.float64)
    found = (scores, treatment, outcome)

    return found


def test_resampled_qini_matches_coefficient() -> None:
    """
    選び直した行の Qini 係数が, 選び直した表で ML-Inference の
    qini_coefficient を数えた値と同じになることを確かめる関数

    Returns
    ----------
    None
    """
    rng = np.random.default_rng(3)
    # 同点の多い見積もりと額の結果
    scores = np.round(rng.normal(size=80), 1)
    treatment = rng.integers(0, 2, 80).astype(np.float64)
    outcome = np.round(rng.gamma(2.0, 100.0, 80), 0)
    picked = np.vstack([np.arange(80), rng.integers(0, 80, (4, 80))])
    found = resampled_qini(scores, treatment, outcome, picked)
    for index, rows in enumerate(picked):
        assert np.isclose(found[index], qini_coefficient(
            scores[rows], treatment[rows], outcome[rows]
        ))


def test_qini_interval_verdicts() -> None:
    """
    はっきり効く記録は区間が 0 より上で good, 効かない記録は good にならず,
    逆に並べた記録は bad になり, 同じ記録なら同じ区間になることを
    確かめる関数

    Returns
    ----------
    None
    """
    # はっきり効く記録
    scores, treatment, outcome = trial(2000, 0.3, 0)
    found = qini_interval(scores, treatment, outcome)
    assert found["verdict"] == "good" and found["low"] > 0
    assert (found["level"], found["draws"], found["seed"]) == (0.95, 1000, 0)
    assert found["method"] == "percentile"
    assert found == qini_interval(scores, treatment, outcome)
    # 効かない記録 (処置で何も変わらない) は, どの種でも good にならない
    for seed in range(5):
        scores, treatment, outcome = trial(2000, 0.0, seed)
        found = qini_interval(scores, treatment, outcome)
        assert found["verdict"] != "good"
    # 見積もりを逆に並べると bad
    scores, treatment, outcome = trial(2000, 0.3, 0)
    found = qini_interval(-scores, treatment, outcome)
    assert found["verdict"] == "bad" and found["high"] < 0


def test_qini_interval_draws_by_rows() -> None:
    """
    選び直す回数を行の数から決め, 行の数 × 回数が上限を超えない回数に
    減らすことを確かめる関数

    Returns
    ----------
    None
    """
    scores, treatment, outcome = trial(100_000, 0.3, 0)
    found = qini_interval(scores, treatment, outcome)
    assert (found["draws"], found["method"]) == (200, "percentile")
    assert found["verdict"] == "good"


def test_qini_interval_normal_for_large_tables(
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    200 回を選び直せない大きい表では, 回数を減らして正規近似の区間にし,
    判定は percentile の区間と同じ向きになることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        行の数 × 回数の上限を小さくして, 小さい表を大きい表として扱う

    Returns
    ----------
    None
    """
    scores, treatment, outcome = trial(2000, 0.3, 0)
    wide = qini_interval(scores, treatment, outcome)
    # 2000 行 × 200 回が上限を超えるので, 60 回の正規近似
    monkeypatch.setattr(qini_tests, "CELLS", 2000 * 60)
    found = qini_interval(scores, treatment, outcome)
    assert (found["draws"], found["method"]) == (60, "normal")
    center = qini_coefficient(scores, treatment, outcome)
    assert np.isclose((found["low"] + found["high"]) / 2, center)
    assert found["verdict"] == wide["verdict"] == "good"
    # 上限がもっと小さくても, 50 回より減らさない
    monkeypatch.setattr(qini_tests, "CELLS", 2000)
    found = qini_interval(scores, treatment, outcome)
    assert (found["draws"], found["method"]) == (50, "normal")
    # 効かない記録は, 正規近似でも good にならない
    for seed in range(5):
        scores, treatment, outcome = trial(2000, 0.0, seed)
        found = qini_interval(scores, treatment, outcome)
        assert found["verdict"] != "good"
