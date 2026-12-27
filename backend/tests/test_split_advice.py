"""
テスト用の分割で推論し直せば判定できるときだけ分割を勧めることと, 比べた件が
少ないか, ここで比べて良かったときに結論を変えなかった訳を伝えることのテスト
"""

import shutil
from pathlib import Path
from typing import Any, Optional
from unittest.mock import Mock

import ml_inference
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_chain_verdicts import chain_result
from test_current_method import (
    GUESS,
    GUESS_NAME,
    METHOD,
    STRONG,
    UNCLEAR,
    UNTESTED,
    add_center,
    amount_meta,
    in_experiment,
    predicted,
    split_amount,
)
from test_measurements import amount_problem, amount_rows
from verdict_helpers import write_evaluation

from ml_provide import api, member_ids
from ml_provide.aheads import ahead_tally
from ml_provide.briefs import (
    CURRENT_TOLD,
    FEW_NEXT,
    FEW_POINT,
    FEW_REASON,
    SPLIT_AGAIN,
    UNCHANGED,
    UNJUDGED,
    aligned_brief,
    brief_of,
    given_point,
)
from ml_provide.rivals import (
    ABSENT_LOSS,
    ABSENT_SOURCE,
    GIVE_COLUMN,
    absence,
)
from ml_provide.store import Store

# 学習用の目的の値の平均 (学習のときの判定が無い実験で, 比べる相手になる)
CENTER = 29.5

# 学習のときの判定に書いてある直し方
RELEARN = (
    "今のやり方と比べるには、学習のプロジェクトを書き出し直してください。"
)


@pytest.mark.parametrize("judged", [False, True])
@pytest.mark.parametrize("change", ["none", "clip", "few", "lost"])
def test_split_is_advised_when_it_decides(
    client: TestClient, tmp_path: Path, monkeypatch: Any,  # noqa: F811
    change: str, judged: bool
) -> None:
    """
    学習のときの判定が無く, 分割で今のやり方と比べられる実験でだけ分割の推論を
    勧め, 勧めたとおりにすると判定できることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        値を差し替える道具
    change: str
        分割で比べられなくすること (none は変えない)
    judged: bool
        学習のときの判定があるか (今のやり方とは比べていない)

    Returns
    ----------
    None
    """
    steps = [{"op": "clip", "columns": ["y"], "factor": 0.1}]
    bundle = split_amount(client, tmp_path, GUESS,
                          steps if change == "clip" else None,
                          0.0 if judged else -CENTER)
    run = tmp_path / "元" / "run"
    write_evaluation(run, "trivial_test", STRONG)
    write_evaluation(run, "current_untested", [UNTESTED])
    if not judged:
        shutil.rmtree(run / "evaluations")
        add_center(run / "inference", CENTER)
    if change == "few":
        monkeypatch.setattr(member_ids, "FEW_ROWS", 25)
    elif change == "lost":
        monkeypatch.setattr(member_ids, "find_test_split", Mock(
            return_value={"split": None, "dataset": None, "rows": None}
        ))
    # (今のやり方の値が無い表)
    csv = tmp_path / "rows.csv"
    amount_rows(100).iloc[60:].drop(columns="guess").to_csv(csv, index=False)
    level = "unclear" if judged else "unknown"
    view = predicted(client, bundle, csv)
    assert view["experiment_verdict"]["level"] == level
    assert view["brief"]["level"] == level
    advised = change == "none" and not judged
    following = SPLIT_AGAIN if advised else GIVE_COLUMN
    assert view["brief"]["next"] == (RELEARN if judged else following)
    if change in ("none", "clip"):
        found = predicted(client, bundle)["brief"]["level"]
        assert found == ("good" if advised else level)


@pytest.mark.parametrize(("steps", "judges"), [
    ([{"op": "standardize", "columns": ["y"]}], True),
    ([{"op": "minmax", "columns": ["y"]}], True),
    ([{"op": "clip", "columns": ["y"], "factor": 0.1}], False),
], ids=["standardize", "minmax", "clip"])
def test_changed_target_is_read_in_original_unit(
    client: TestClient, tmp_path: Path,  # noqa: F811
    steps: list[dict[str, Any]], judges: bool
) -> None:
    """
    目的の値を標準化などで変えて学習した実験は, 元の単位に戻して分割で
    比べられ, 外れ値を丸めた実験は比べられないと見分けることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    steps: list[dict[str, Any]]
        目的の値を変える手順
    judges: bool
        分割で判定できるか

    Returns
    ----------
    None
    """
    bundle = split_amount(client, tmp_path, GUESS, steps, -CENTER)
    shutil.rmtree(tmp_path / "元" / "run" / "evaluations")
    add_center(tmp_path / "元" / "run" / "inference", CENTER)
    place = client.get(f"/api/bundles/{bundle}").json()["path"]
    assert api.split_judges(
        Store(tmp_path / "home"), bundle, ml_inference.load_bundle(place),
        {}, "y"
    ) is judges
    compared = predicted(client, bundle)["check"]["current_name"] is not None
    assert compared is judges


def test_kept_column_is_enough(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    元のデータが無くても, 分割に今のやり方の列が残っていれば, 分割で比べ
    られると見分けることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = in_experiment(client, tmp_path, amount_rows(60), {
        "target": "y", "task": "regression", "steps": [
            {"op": "drop_columns", "columns": ["day", "member"]},
        ],
    }, [[1.0, 0.0]], [0.0], amount_problem(
        tmp_path, GUESS, baseline=METHOD
    ), STRONG)
    (tmp_path / "元" / "train.csv").unlink()
    place = client.get(f"/api/bundles/{bundle}").json()["path"]
    model = ml_inference.load_bundle(place)
    store = Store(tmp_path / "home")
    # (学習のときの判定があれば, 分割で比べても結論は変わらない)
    assert not api.split_judges(store, bundle, model, {}, "y")
    shutil.rmtree(tmp_path / "元" / "run" / "evaluations")
    assert api.split_judges(store, bundle, model, {}, "y")
    assert predicted(client, bundle)["check"]["current_name"] == GUESS_NAME


def test_split_is_not_read_without_need(
    client: TestClient, tmp_path: Path, monkeypatch: Any  # noqa: F811
) -> None:
    """
    分割を推論した結果と, 学習のときの判定がある実験では, 分割で比べられるかを
    調べないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        関数を差し替える道具

    Returns
    ----------
    None
    """
    compares = Mock(return_value=True)
    monkeypatch.setattr(api, "split_compares", compares)
    bundle = split_amount(client, tmp_path, GUESS)
    run = tmp_path / "元" / "run"
    csv = tmp_path / "rows.csv"
    amount_rows(100).iloc[60:].to_csv(csv, index=False)
    write_evaluation(run, "trivial_test", STRONG)
    assert predicted(client, bundle, csv)["brief"]["level"] == "good"
    write_evaluation(run, "current_untested", [UNTESTED])
    assert predicted(client, bundle, csv)["brief"]["level"] == "unclear"
    shutil.rmtree(run / "evaluations")
    predicted(client, bundle)
    compares.assert_not_called()
    predicted(client, bundle, csv)
    compares.assert_called_once()


def test_chain_does_not_advise_split(
    client: TestClient, pathfinder_home: Path, tmp_path: Path,  # noqa: F811
    monkeypatch: Any
) -> None:
    """
    段をつないだ結果では, 1 つの段だけの分割の推論を勧めないことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: Any
        関数を差し替える道具

    Returns
    ----------
    None
    """
    judges = Mock(return_value=True)
    monkeypatch.setattr(api, "split_judges", judges)
    chain_result(client, pathfinder_home, tmp_path)
    judges.assert_not_called()


@pytest.mark.parametrize(("check", "advised"), [
    ({}, True),
    ({"uncounted": ["頭だけ学習したモデル"]}, False),
    ({"unrestored": ["平均"]}, False),
], ids=["all", "uncounted", "unrestored"])
def test_left_out_rivals_stop_advice(
    check: dict[str, Any], advised: bool
) -> None:
    """
    比べられずに外した相手があれば, 分割で推論し直しても判定できないので,
    分割を勧めないことを確かめる関数

    Parameters
    ----------
    check: dict[str, Any]
        確認の変える項目
    advised: bool
        分割を勧めるか

    Returns
    ----------
    None
    """
    # 今のやり方の値が無い表と, 分割で比べるようになる前の版の分割の結果
    rivals = {"current": GUESS, "current_name": GUESS_NAME}
    old = {**amount_meta(5.0, **check), "rivals": rivals}
    old["check"].pop("current_name")
    old["check"]["rival_names"] = ["中央値"]
    table = {**old, "ids": None, "split_compares": True}
    for meta in (table, old):
        found = aligned_brief(brief_of(meta), {"level": "unknown"}, meta)
        assert found is not None and found["level"] == "unknown"
        assert (found["next"] == SPLIT_AGAIN) == advised
        # 学習のときの判定があれば, 分割の推論では変わらないので勧めない
        found = aligned_brief(brief_of(meta), UNCLEAR, meta)
        assert found is not None
        assert (found["level"], found["next"]) == ("unclear", RELEARN)


def test_same_split_is_not_advised_again() -> None:
    """
    今のやり方と比べられないと分かった分割の結果と, 学習し直さないと比べられ
    ない前の版の結果では, 同じ分割の推論を勧めないことを確かめる関数

    Returns
    ----------
    None
    """
    now = amount_meta(5.0, current_name=None, absent={
        "name": GUESS_NAME, **absence(ABSENT_SOURCE, GUESS)
    })
    old = amount_meta(5.0)
    old["check"].pop("current_name")
    old["check"]["rival_names"] = ["中央値"]
    old["rivals"] = {"current": None, "current_name": GUESS_NAME,
                     "absent": absence(ABSENT_LOSS)}
    for meta, reason in ((now, ABSENT_SOURCE), (old, ABSENT_LOSS)):
        found = aligned_brief(brief_of(meta), {"level": "unknown"}, meta)
        assert found is not None and found["level"] == "unknown"
        assert reason in found["reason"]
        assert found["next"] != SPLIT_AGAIN


@pytest.mark.parametrize(("value", "level"), [
    (5.0, "good"), (15.0, "bad"),
])
def test_few_rows_of_split_and_chain(value: float, level: str) -> None:
    """
    分割の結果も段をつないだ結果も, 比べた件が少なければ, 良くても悪くても
    結論を決めないことを確かめる関数

    Parameters
    ----------
    value: float
        モデルの MAE
    level: str
        比べた数だけの判定の色

    Returns
    ----------
    None
    """
    meta = amount_meta(value, rows=3, diff_sd=0.1)
    brief = brief_of(meta)
    assert brief is not None and brief["check_level"] == level
    found = aligned_brief(brief, UNCLEAR, meta)
    assert found is not None and found["level"] == "unclear"
    assert FEW_POINT.format(count=3) in found["points"]

    meta["chain"] = {"parts": []}
    for learned, head in ((UNCLEAR, ""), ({"level": "unknown"}, UNJUDGED)):
        found = aligned_brief(brief, learned, meta)
        assert found is not None and found["level"] == "unknown"
        assert found["reason"] == head + FEW_REASON.format(count=3)
        assert found["next"] == FEW_NEXT


@pytest.mark.parametrize("decided", [True, False])
@pytest.mark.parametrize("days", [4, 5])
def test_few_days_of_answers(decided: bool, days: int) -> None:
    """
    先の日の答え合わせでも, 損で比べたときと当たった割合で比べたときの
    どちらでも, 比べた日が 5 日に満たないことを要約に残すことを確かめる関数

    Parameters
    ----------
    decided: bool
        見逃しと空振りの損で比べるか
    days: int
        答え合わせのできる日の数

    Returns
    ----------
    None
    """
    dates = pd.date_range("2026-01-01", periods=days + 1).strftime("%Y-%m-%d")
    frame = pd.DataFrame({
        "day": dates[:days], "target_time": dates[1:], "status": "ok",
        "label": [str(place % 2) for place in range(days)],
        "prediction": [str((place + 1) % 2) for place in range(days)],
        "action": [str(place % 2 == 0) for place in range(days)],
    })
    meta: dict[str, Any] = {
        "task": "classification", "summary": {"predicted": days},
        "check_target": "label", "check_counted": True,
        "ahead": {"horizon": 1, "time": "day", "freq": "D",
                  "target": "label"},
        "rivals": {"answers": [{"name": "常に 0 を返すモデル",
                                "answer": "0"}]},
    }
    if decided:
        meta["decision"] = {"summary": {}, "decision": {
            "type": "triage", "positive": 1, "miss_cost": 5,
            "false_alarm_cost": 1,
        }}
    # (最後の日の答えは, まだ表に無い)
    counted = ahead_tally(frame, meta)
    assert counted is not None
    meta["ahead_tally"], meta["check"] = counted
    brief = brief_of(meta)
    assert brief is not None
    assert brief.get("few_rows") == (3 if days == 4 else 4)


@pytest.mark.parametrize(("check", "more", "verdict", "told"), [
    ({}, {}, {}, True),
    ({"baseline_name": "中央値", "current_row": {
        "value": 5.0, "current": 12.0, "rows": 100,
    }}, {}, {}, True),
    ({"current_name": None}, {}, {}, False),
    ({}, {"ids": {"columns": [], "note": None}}, {}, True),
    ({"chosen_metric": "f1"}, {}, {}, False),
    ({}, {}, {"level": "good"}, False),
    ({}, {}, {"text": "差が小さいので、まだ言い切れません。"}, False),
], ids=["strongest", "other", "current", "split", "chosen", "good", "small"])
def test_result_tells_why_unchanged(
    check: dict[str, Any], more: dict[str, Any], verdict: dict[str, Any],
    told: bool
) -> None:
    """
    渡した表か分割で今のやり方より良くても結論を変えなかったときだけ, 比べた
    数と訳を 1 回だけ伝えることを確かめる関数

    Parameters
    ----------
    check: dict[str, Any]
        確認の変える項目
    more: dict[str, Any]
        結果の変える項目
    verdict: dict[str, Any]
        元の実験の判定の変える項目
    told: bool
        伝えるか

    Returns
    ----------
    None
    """
    meta = {**amount_meta(5.0, **check), "ids": None, **more}
    learned = {**UNCLEAR, **verdict}
    point: Optional[str] = given_point(learned, meta)
    assert (point is not None) == told
    if point is None:
        return
    current = "12" if "current_row" in check else "10"
    assert point.startswith(
        f"{GUESS_NAME} の MAE は {current}、モデルは 5 ですが、"
    )
    found = aligned_brief(brief_of(meta), learned, meta)
    assert found is not None and found["level"] == "unclear"
    assert [text for text in found["points"]
            if UNCHANGED in text or CURRENT_TOLD in text] == [point]
    # 損で比べたときは, 指標の名前でなく損と言う
    meta["check"]["metric"] = "loss"
    point = given_point({**learned, "measure": "decision"}, meta)
    assert point is not None
    assert point.startswith(f"{GUESS_NAME} の損は {current}、モデルは 5 です")
