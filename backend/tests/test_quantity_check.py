"""
量を決める型と需要の結果の判定を, 学習・評価の段階と同じ損の差の表で
決めることのテスト
"""

import json
from pathlib import Path
from typing import Any

import ml_quest
import numpy as np
import pandas as pd
import pytest
from ml_quest.verdict_files import read_verdict
from test_briefs import demand_case
from test_problems import shop_problem
from verdict_helpers import write_evaluation

from ml_provide.briefs import (
    CHANGED_NEXT,
    CHANGED_REASON,
    REFERENCE_POINT,
    aligned_brief,
    brief_of,
    check_level,
    decision_changed,
)
from ml_provide.checks import result_check
from ml_provide.problems import with_baseline
from ml_provide.rivals import quantile_answer

# 常に学習用の分位点を答える相手 (ML-Quest の学習のスクリプトが書く名前)
QUANTILE = "常に学習用データの 75% 分位点 (6) を答える場合"

# 量を決める型の意思決定 (足りない 1 単位の損 3, 余る 1 単位の損 1. τ は
# 0.75 で, 目指す点は 75 %)
QUANTITY = {"decision": {"type": "quantity", "under_cost": 3, "over_cost": 1}}

# 実際の値 (10 行)
ACTUAL = [3.0, 5.0, 8.0, 2.0, 7.0, 4.0, 6.0, 5.0, 9.0, 1.0]


def rivals_of(percent: int = 75) -> dict[str, Any]:
    """
    量を決める型の比べる相手を作る関数

    Parameters
    ----------
    percent: int = 75
        損の差の表の相手の分位点の水準

    Returns
    ----------
    rivals: dict[str, Any]
        rival_spec の形の相手 (今のやり方は無い)
    """
    rivals = {
        "answers": [{"name": "常に平均値 (5) を返すモデル", "answer": 5.0}],
        "current": None, "current_name": "今のやり方", "named": None,
        "question": None, "broken": False,
        "quantile": {
            "name": QUANTILE.replace("75%", f"{percent}%"),
            "percent": percent, "answer": 6.0,
        },
    }

    return rivals


def frame_of(level: list[float]) -> pd.DataFrame:
    """
    置いた量の列を持つ予測の表を作る関数

    Parameters
    ----------
    level: list[float]
        行ごとの置いた量

    Returns
    ----------
    frame: pd.DataFrame
        status, 実際の値 (demand), 予測, 足す量, 置いた量の列
    """
    frame = pd.DataFrame({
        "status": ["ok"] * len(ACTUAL), "demand": ACTUAL,
        "prediction": level, "action": level, "level": level,
    })

    return frame


def losses(level: list[float]) -> np.ndarray:
    """
    置いた量の行ごとの損を求める関数 (足りない量 × 3 + 余った量 × 1)

    Parameters
    ----------
    level: list[float]
        行ごとの置いた量

    Returns
    ----------
    values: np.ndarray
        行ごとの損
    """
    placed, actual = np.asarray(level), np.asarray(ACTUAL)
    values = 3 * np.maximum(actual - placed, 0) + np.maximum(
        placed - actual, 0
    )

    return values


def test_quantile_answer(tmp_path: Path) -> None:
    """
    損の差の表から, 学習用の分位点を常に答える相手を読むことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    assert quantile_answer(tmp_path) is None
    rows = [
        {"rows": 10, "value": 1.0, "trivial_name": "今のやり方 (前と同じ)",
         "trivial_value": 2.0, "better": "lower"},
        {"rows": 10, "value": 1.0, "trivial_name": QUANTILE,
         "trivial_value": 2.0, "better": "lower"},
    ]
    write_evaluation(tmp_path, "decision_valid", rows, "valid")
    found = quantile_answer(tmp_path)
    assert found == {"name": QUANTILE, "percent": 75, "answer": 6.0}
    # テスト用の分割の表を先に読む (相手の行が無ければ None)
    write_evaluation(tmp_path, "decision_test", rows[:1], "test")
    assert quantile_answer(tmp_path) is None


@pytest.mark.parametrize(
    ("exact", "expected"),
    [(12345.6, 12345.6), (None, 12350.0), ("12345.6", 12350.0),
     (True, 12350.0), (float("nan"), 12350.0), (float("inf"), 12350.0)],
)
def test_quantile_answer_exact(
    tmp_path: Path, exact: Any, expected: float
) -> None:
    """
    相手の行に trivial_answer の数があれば, 名前の中の 4 桁の値でなく
    その値を答える値にすることを確かめる関数 (有限の数でない値と, 列の
    無い前の実験は名前の値)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    exact: Any
        行の trivial_answer (None は列を書かない)
    expected: float
        読むはずの答える値

    Returns
    ----------
    None
    """
    name = "常に学習用データの 75% 分位点 (1.235e+04) を答える場合"
    row: dict[str, Any] = {"rows": 10, "value": 1.0, "trivial_name": name,
                           "trivial_value": 2.0, "better": "lower"}
    if exact is not None:
        row["trivial_answer"] = exact
    write_evaluation(tmp_path, "decision_test", [row], "test")
    found = quantile_answer(tmp_path)
    assert found == {"name": name, "percent": 75, "answer": expected}


def test_quantity_check_counts_losses() -> None:
    """
    量を決める型の結果を, 置いた量の損で比べることを確かめる関数

    Returns
    ----------
    None
    """
    level = [4.0, 6.0, 8.0, 3.0, 7.0, 5.0, 7.0, 6.0, 9.0, 2.0]
    check = result_check(frame_of(level), "demand", "regression", QUANTITY,
                         rivals_of())
    assert check is not None
    assert check["metric"] == "loss"
    assert check["value"] == pytest.approx(float(losses(level).sum()))
    # 相手は常に 6 を置く場合 (損は学習・評価の段階と同じ式)
    assert check["baseline_name"] == QUANTILE
    assert check["baseline"] == pytest.approx(float(losses([6.0] * 10).sum()))
    assert check["rows"] == 10 and check["rivals"] == 1
    assert check["rival_names"] == [QUANTILE]
    row = check["loss_rows"][0]
    diff = losses(level) - losses([6.0] * 10)
    assert row["diff_mean"] == pytest.approx(float(diff.mean()))
    assert row["better"] == "lower" and row["where"] == "渡した表の"

    # 損で比べる相手に平均値はもともと無いので, 元の単位に戻せずに外したとは
    # 言わない (MAE で比べるときは言う)
    lost = {**rivals_of(), "answers": [],
            "unrestored": ["常に平均値 (1.7) を返すモデル"]}
    found = result_check(frame_of(level), "demand", "regression", QUANTITY,
                         lost)
    assert found == check
    lost["answers"] = [{"name": "常に中央値 (5) を返すモデル", "answer": 5.0}]
    found = result_check(frame_of(level), "demand", "regression", None, lost)
    assert found is not None and found["metric"] == "mae"
    assert found["unrestored"] == lost["unrestored"]

    # 目指す点の水準が違う (決め直した損得) か, 相手が無ければ MAE で比べる
    for rivals in (rivals_of(50), {**rivals_of(), "quantile": None}):
        other = result_check(frame_of(level), "demand", "regression",
                             QUANTITY, rivals)
        assert other is not None and other["metric"] == "mae"
    # 損得を列の名前で書いた決め方 (学習・評価の段階も損の表を書かない)
    named = {"decision": {**QUANTITY["decision"], "under_cost": "cost"}}
    other = result_check(frame_of(level), "demand", "regression", named,
                         rivals_of())
    assert other is not None and other["metric"] == "mae"


def test_quantity_check_with_current() -> None:
    """
    今のやり方とも置いた量の損で比べ, 今ある量より少ない値は今ある量に
    することを確かめる関数

    Returns
    ----------
    None
    """
    level = [4.0, 6.0, 8.0, 3.0, 7.0, 5.0, 7.0, 6.0, 9.0, 2.0]
    frame = frame_of(level)
    current = pd.Series([1.0, 5.0, None, 2.0, 7.0, 4.0, 6.0, 5.0, 9.0, 1.0])
    decision = {"decision": {**QUANTITY["decision"], "stock": 2}}
    check = result_check(frame, "demand", "regression", decision,
                         {**rivals_of(), "current_name": "今のやり方 (前)"},
                         current=current)
    assert check is not None and check["rivals"] == 2
    row = check["loss_rows"][1]
    assert row["trivial_name"] == "今のやり方 (前)"
    # 値の無い 1 行を除き, 今ある量 2 より少ない値は 2 にする
    kept = [0, 1, 3, 4, 5, 6, 7, 8, 9]
    base = np.maximum(current.dropna().to_numpy(), 2.0)
    actual = np.asarray(ACTUAL)[kept]
    rival = 3 * np.maximum(actual - base, 0) + np.maximum(base - actual, 0)
    assert row["rows"] == 9
    assert row["trivial_value"] == pytest.approx(float(rival.sum()))


@pytest.mark.parametrize(
    ("level", "color"),
    [
        ([3.0, 5.0, 8.0, 2.0, 7.0, 4.0, 6.0, 5.0, 9.0, 1.0], "good"),
        ([0.0] * 10, "bad"),
    ],
)
def test_same_verdict_as_training(
    tmp_path: Path, level: list[float], color: str
) -> None:
    """
    同じ行の損の差の表なら, 推論の段階の判定が学習・評価の段階の判定
    (ML-Quest の read_verdict) と同じ色になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    level: list[float]
        行ごとの置いた量
    color: str
        判定の色

    Returns
    ----------
    None
    """
    check = result_check(frame_of(level), "demand", "regression", QUANTITY,
                         rivals_of())
    assert check is not None
    # 学習のスクリプトと同じく, 差の値と行の数の組は JSON の文字で書く
    rows = [
        {**row, "diff_counts": json.dumps(row["diff_counts"]),
         "where": None}
        for row in check["loss_rows"]
    ]
    write_evaluation(tmp_path, "decision_test", rows, "test")
    verdict = read_verdict(tmp_path).to_dict()
    assert verdict["measure"] == "decision"
    assert check_level(check) == verdict["level"] == color

    # 結論も同じ色. 理由の箇条は渡した表の損から始める
    meta = {
        "task": "regression", "summary": {"predicted": 10},
        "check": check, "has_target": True, "decision": QUANTITY,
        "trained_decision": QUANTITY["decision"],
    }
    found = aligned_brief(brief_of(meta), verdict, meta)
    assert found is not None and found["level"] == color
    head = "渡した表の 10 件で測った、置いた量の損は "
    assert any(point.startswith(head) for point in found["points"])
    assert not any(" MAE " in point for point in found["points"])
    # 学習の評価を結論にしたときは, 渡した表の損の差の判定の文 (大小と
    # 偶然の見込み) を外し, 参考であることを添える. 赤は渡した表の判定で
    # 結論を下げるので, その文を残す
    chance = any(point.startswith("この差") for point in found["points"])
    if color == "bad":
        assert REFERENCE_POINT not in found["points"]
    else:
        assert REFERENCE_POINT in found["points"] and not chance


@pytest.mark.parametrize("current", [
    {"type": "lag", "periods": 7},
    {"type": "mean", "periods": 3},
    {"type": "column", "column": "sales"},
])
def test_added_baseline_is_not_a_change(
    tmp_path: Path, current: dict[str, Any]
) -> None:
    """
    今のやり方を答えた量の問題で, 損得を変えていなければ学習のときの判定を
    使い, 損得を変えたときだけ灰の「判定できない」にすることを確かめる関数

    学習のときの決め方には, 列で答えたときだけ列の名前で入り, ほかは入らない

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    current: dict[str, Any]
        問題の設定の今のやり方 (action.current)

    Returns
    ----------
    None
    """
    problem = ml_quest.answer(shop_problem(), "action.current", current)
    trained = dict(QUANTITY["decision"])
    if current["type"] == "column":
        trained["current"] = current["column"]
    decided, notes = with_baseline(problem, dict(trained), "date")
    assert decided is not None and notes == []
    assert decided["current"]["type"] == current["type"]

    # 学習のときの判定は, 置いた量が実際の値と同じで緑
    check = result_check(frame_of(ACTUAL), "demand", "regression", QUANTITY,
                         rivals_of())
    assert check is not None
    write_evaluation(tmp_path, "decision_test", [
        {**row, "diff_counts": json.dumps(row["diff_counts"]),
         "where": None}
        for row in check["loss_rows"]
    ], "test")
    verdict = read_verdict(tmp_path).to_dict()
    meta = {
        "task": "regression", "summary": {"predicted": 10},
        "check": check, "has_target": True,
        "decision": {"decision": decided}, "trained_decision": trained,
    }
    found = aligned_brief(brief_of(meta), verdict, meta)
    assert found is not None and found["level"] == "good"
    assert CHANGED_REASON not in found["points"]

    # 足りない損を変えると, 今のやり方があっても灰
    changed = {**meta, "decision": {
        "decision": {**decided, "under_cost": 5}
    }}
    found = aligned_brief(brief_of(changed), verdict, changed)
    assert found is not None and found["level"] == "unknown"
    assert CHANGED_REASON in found["reason"]


@pytest.mark.parametrize(("trained", "decided", "changed"), [
    ("stock", "stock", False),
    ("stock", {"type": "column", "column": "stock"}, False),
    ("stock", "sales", True),
    ("stock", {"type": "column", "column": "sales"}, True),
    ("stock", {"type": "lag", "periods": 7}, True),
])
def test_other_baseline_column_is_a_change(
    trained: str, decided: Any, changed: bool
) -> None:
    """
    比べる列が同じなら書き方が違っても同じ決め方とし, 学習のときと違う
    やり方に替えたときは決め直したとすることを確かめる関数

    Parameters
    ----------
    trained: str
        学習のときの今のやり方 (列の名前)
    decided: Any
        結果の今のやり方
    changed: bool
        決め直したとするか

    Returns
    ----------
    None
    """
    decision = QUANTITY["decision"]
    assert decision_changed({
        "decision": {"decision": {**decision, "current": decided}},
        "trained_decision": {**decision, "current": trained},
    }) is changed


def test_unjudged_loss_check() -> None:
    """
    損の差の表の行が崩れた結果は, 判定できない (灰) にすることを確かめる
    関数

    Returns
    ----------
    None
    """
    base = {"metric": "loss", "value": 1.0, "baseline": 2.0, "rows": 10}
    for rows in (None, [], ["broken"]):
        assert check_level({**base, "loss_rows": rows}) == "unknown"


def test_demand_with_changed_costs_is_unknown() -> None:
    """
    需要の結果で, 発注の損得を決め直し, 元の実験を損の差の表で判定した
    ときは, 灰の「判定できない」にすることを確かめる関数

    Returns
    ----------
    None
    """
    meta, verdict = demand_case(120.0)
    verdict = {**verdict, "measure": "decision"}
    trained = {"type": "order", "shortage_cost": 3.0, "holding_cost": 1.0,
               "max_order": 100}
    same = {**meta, "trained_decision": trained,
            "decision": {**meta["decision"], "decision": dict(trained)}}
    found = aligned_brief(brief_of(same), verdict, same)
    assert found is not None and found["level"] == verdict["level"] == "good"

    changed = {**same, "decision": {**meta["decision"], "decision": {
        **trained, "shortage_cost": 5.0
    }}}
    found = aligned_brief(brief_of(changed), verdict, changed)
    assert found is not None
    assert (found["level"], found["verdict"]) == ("unknown", "unknown")
    assert CHANGED_REASON in found["reason"]
    assert found["next"] == CHANGED_NEXT
    # 発注の数の上限だけを変えても, 発注の損は変わるので灰
    capped = {**same, "decision": {**meta["decision"], "decision": {
        **trained, "max_order": 50
    }}}
    found = aligned_brief(brief_of(capped), verdict, capped)
    assert found is not None and found["level"] == "unknown"
    # 指標の差の表で判定した前の実験は, 決め直しても元の実験の色
    found = aligned_brief(brief_of(changed), {**verdict, "measure": "diff"},
                          changed)
    assert found is not None and found["level"] == "good"
