"""
今のやり方と簡単なやり方を, モデルと同じ期間で測って比べる API のテスト
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_quest.conclusion import SIMPLE_UNCHECKED
from test_api import client  # noqa: F401
from test_measure_period import (
    FIRST,
    add_ahead,
    day_name,
    errors_of,
    moving_of,
    sales,
)
from test_measurements import (
    USABLE,
    amount_problem,
    paired_ends,
    post,
    saved,
)

from ml_provide import measure as measure_module
from ml_provide import periods


def weekly(days: int) -> pd.DataFrame:
    """
    sales の表の売上を, 店と曜日ごとに違う数にした表を作る関数

    Parameters
    ----------
    days: int
        日数

    Returns
    ----------
    frame: pd.DataFrame
        表
    """
    frame = sales(days)
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    frame["y"] = (500.0 + 90 * (number % 7) + number * number % 13
                  + 700 * (frame["shop"] == "西"))

    return frame


def rival_errors(
    frame: pd.DataFrame, shifts: list[int], first: int, last: int,
    answer: Callable[[dict[Any, float], int, str, int], float]
) -> np.ndarray:
    """
    期間の中で相手が出した答えの絶対誤差の平均を, 1 行ずつ数えて返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        sales の表
    shifts: list[int]
        予測する期
    first: int
        期間の最初の日
    last: int
        期間の最後の日
    answer: Callable[[dict[Any, float], int, str, int], float]
        日と店から売上への辞書, 予測を出す日, 店, 何日先かから, 答えを返す関数

    Returns
    ----------
    errors: np.ndarray
        予測を出した行ごとの誤差 (表の行の順)
    """
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    sold = dict(zip(zip(number, frame["shop"], strict=True), frame["y"],
                    strict=True))
    errors = np.array([
        np.mean([abs(answer(sold, day, shop, shift) - sold[day + shift, shop])
                 for shift in shifts])
        for day, shop in zip(number, frame["shop"], strict=True)
        if first <= day <= last
    ])

    return errors


def test_usable_beyond_simple(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    30 週間分あり, 線に届いて, 簡単なやり方の一番手強いものも線に届かなければ
    「使ってよい」と答え, その差の幅も番号から求められることを確かめる関数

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
    frame = sales(298)
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    bundle = add_ahead(client, tmp_path, "前", sales(103), [2.0, 1.0])
    question = {**USABLE, "line": 72.0}
    view = post(client, bundle, moving_of(csv), question=question)
    period = view["measurement"]["subject"]["period"]
    first, last = ((pd.Timestamp(period[key]) - FIRST).days
                   for key in ("start", "end"))
    assert (period["blocks"], first, last) == (30, 85, 294)

    # 売上は毎日増えるだけなので, 一番手強いのは直前の値と同じ. 予測を出す日の
    # 値はまだ分からないので, 前の日の値になる
    errors = rival_errors(frame, [3], first, last,
                          lambda sold, day, shop, shift: sold[day - 1, shop])
    simple = view["simple"]["measurement"]
    assert simple["subject"]["name"] == "直前と同じ値を返すモデル"
    assert simple["notes"] == [periods.SEASON_NONE, periods.PAST_LATEST.format(
        way="「直前と同じ」", lag=1
    )]
    assert simple["metrics"][0]["value"] == pytest.approx(errors.mean())
    assert (simple["metrics"][0]["count"], simple["metrics"][0]["groups"]
            ) == (420, 30)
    assert simple["subject"]["period"] == period
    assert simple["learned_checked"] is None
    assert len(view["simple"]["candidates"]) == 3

    # 線に届いていて, 簡単なやり方は届かない
    assert view["answer"]["level"] == "good"
    assert SIMPLE_UNCHECKED not in view["answer"]["reasons"]
    assert view["current"]["reason"] == measure_module.NO_PROBLEM

    # 番号から, 同じ答えと, 簡単なやり方との差の幅
    mine = view["measurement"]["id"]
    names = saved(client)
    again = client.post("/api/measurements/answer", json={
        "question": question, "measurement": mine,
        "simple": view["simple"]["candidates"], "other": simple["id"],
    }).json()
    assert again["answer"] == view["answer"]
    assert again["simple"] == view["simple"]
    model = errors_of(frame, [2.0, 1.0], [3], first, last)
    ends = paired_ends(
        model.to_numpy(), errors,
        [str((day - first) // 7) for day in model.index], 1.6991
    )
    gap = again["gap"]
    assert (gap["value"], gap["low"], gap["high"]) == (
        pytest.approx(ends, abs=0.1)
    )
    assert gap["high"] < 0 and gap["groups"] == 30
    # (相手は学習しないので, いつまでのデータで学習したかは無い)
    assert gap["period"]["learned_until"] == {
        "measurement": period["learned_until"], "other": None
    }
    assert saved(client) == names

    # 簡単なやり方も届く緩い線なら, 使ってよいとは言わない
    loose = post(client, bundle, moving_of(csv),
                 question={**USABLE, "line": 1e5})
    assert loose["answer"]["level"] == "unclear"


def test_simple_ways_of_each_shop(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    簡単なやり方が, 店ごとの平均値と中央値と, 前の週の同じ曜日と同じ値で, どの
    日の値と比べたかを知らせることを確かめる関数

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
    frame = weekly(143)
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    # 5 日前の分までしか分からないので, 3 日先だけもう 1 週間さかのぼる
    bundle = add_ahead(
        client, tmp_path, "新", frame, [2.0, 1.0], "range",
        problem=amount_problem(tmp_path, None, available_lag=5)
    )
    view = post(client, bundle, moving_of(csv), question=USABLE)
    simple = view["simple"]["measurement"]
    assert simple["subject"]["name"] == "7 期前と同じ値を返すモデル"
    assert simple["notes"] == [
        periods.SEASON_FOUND.format(periods=7),
        periods.PAST_KNOWN.format(
            way="「7 期前と同じ」", periods=7,
            backs="、1〜2 期先の分は 7 期前、3 期先の分は 14 期前"
        )
    ]
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    until = pd.Timestamp(
        view["measurement"]["subject"]["period"]["learned_until"]
    )
    known = frame[number <= (until - FIRST).days - 5].groupby("shop")["y"]
    levels = {"平均値": known.mean(), "中央値": known.median()}
    want = {
        "7 期前と同じ値を返すモデル": rival_errors(
            frame, [1, 2, 3], 119, 139, lambda sold, day, shop, shift:
            sold[day - [6, 5, 11][shift - 1], shop]
        ),
        **{f"常に「shop」ごとの{label}を返すモデル": rival_errors(
            frame, [1, 2, 3], 119, 139,
            lambda sold, day, shop, shift, level=level: level[shop]
        ) for label, level in levels.items()},
    }
    found = {}
    for name in view["simple"]["candidates"]:
        content = client.get(f"/api/measurements/{name}").json()
        assert content["metrics"][0]["count"] == 42
        found[content["subject"]["name"]] = content["metrics"][0]["value"]
    assert found == pytest.approx(
        {name: errors.mean() for name, errors in want.items()}
    )


@pytest.mark.parametrize("length, same", [(7, True), (14, False)])
def test_current_same_as_simple(
    client: TestClient, tmp_path: Path, length: int,  # noqa: F811
    same: bool
) -> None:
    """
    今のやり方が前の週の同じ曜日と同じなら, 簡単なやり方の候補とまとめて, 1 つ
    の結果にすることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    length: int
        今のやり方が何日前と同じか
    same: bool
        簡単なやり方と同じか

    Returns
    ----------
    None
    """
    frame = weekly(143)
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    problem = amount_problem(tmp_path, {"type": "lag", "periods": length})
    bundle = add_ahead(client, tmp_path, "新", frame, [2.0, 1.0],
                       problem=problem)
    view = post(client, bundle, moving_of(csv), question=USABLE)
    current, simple = (view[name]["measurement"]
                       for name in ("current", "simple"))
    assert len(view["simple"]["candidates"]) == 3
    assert (current["id"] in view["simple"]["candidates"]) == same
    # 店ごとのふだんの値より, 前の週の同じ曜日のほうが手強い
    assert (simple == current) == same


@pytest.mark.parametrize("mode, rule, lag, backs, notes", [
    # 前の週の同じ曜日. 3 日先なら 4 日前の値で, もう分かっている
    ("point", {"type": "lag", "periods": 7}, 2, [6, 5, 4], []),
    ("range", {"type": "lag", "periods": 7}, 2, [6, 5, 4], []),
    # 5 日前の分までしか分からなければ, 3 日先だけ, もう 1 週間さかのぼる. 6 日前
    # の分までなら, 2 日先も
    ("point", {"type": "lag", "periods": 7}, 5, [6, 5, 11],
     [periods.PAST_KNOWN.format(
         way="今のやり方の「7 期前と同じ」", periods=7,
         backs=" 14 期前"
     ), periods.UNLIKE_LEARNED]),
    ("range", {"type": "lag", "periods": 7}, 5, [6, 5, 11],
     [periods.PAST_KNOWN.format(
         way="今のやり方の「7 期前と同じ」", periods=7,
         backs="、1〜2 期先の分は 7 期前、3 期先の分は 14 期前"
     ), periods.UNLIKE_LEARNED]),
    ("range", {"type": "lag", "periods": 7}, 6, [6, 12, 11],
     [periods.PAST_KNOWN.format(
         way="今のやり方の「7 期前と同じ」", periods=7,
         backs="、1 期先の分は 7 期前、2〜3 期先の分は 14 期前"
     ), periods.UNLIKE_LEARNED]),
    # 前の日と同じなら, どの先の日も, 分かっている中で一番新しい日
    ("range", {"type": "lag", "periods": 1}, 1, [1, 1, 1],
     [periods.PAST_LATEST.format(way="今のやり方の「1 期前と同じ」", lag=1),
      periods.UNLIKE_LEARNED]),
], ids=["known-point", "known-range", "back-point", "back-range",
        "back-more", "latest"])
def test_current_from_known_values(
    client: TestClient, tmp_path: Path, mode: str,  # noqa: F811
    rule: dict[str, Any], lag: int, backs: list[int], notes: list[str]
) -> None:
    """
    問題に書いた今のやり方を, 予測を出す日に分かっている値だけから作って比べ,
    決まりと違う値にしたときは知らせることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    mode: str
        point か range
    rule: dict[str, Any]
        問題の今のやり方
    lag: int
        問題の, 何期前の分まで分かっているか
    backs: list[int]
        何日先かごとの, 予測を出す日から何日前の値か
    notes: list[str]
        結果に添える文

    Returns
    ----------
    None
    """
    frame = sales(143)
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    problem = amount_problem(tmp_path, rule, available_lag=lag)
    bundle = add_ahead(client, tmp_path, "新", frame, [2.0, 1.0], mode,
                       problem=problem)
    view = post(client, bundle, moving_of(csv), question=USABLE)
    shifts = [3] if mode == "point" else [1, 2, 3]
    want = rival_errors(
        frame, shifts, 119, 139,
        lambda sold, day, shop, shift: sold[day - backs[shift - 1], shop]
    )
    current = view["current"]["measurement"]
    assert current["metrics"][0]["value"] == pytest.approx(want.mean())
    assert current["metrics"][0]["count"] == 42
    assert current["notes"] == notes
    assert current["subject"]["available_lag"] == lag

    # 今のやり方との差で「使ってよいか」に答える. 3 週間分では言い切らない
    mine = errors_of(frame, [2.0, 1.0], shifts, 119, 139)
    assert view["answer"]["level"] == (
        "unclear" if mine.mean() < want.mean() else "bad"
    )


def test_mean_from_known_values(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    直前の k 期の平均も, 予測を出す日に分かっている値だけから求めることを確か
    める関数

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
    frame = sales(143)
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    problem = amount_problem(tmp_path, {"type": "mean", "periods": 5},
                             available_lag=2)
    bundle = add_ahead(client, tmp_path, "新", frame, [2.0, 1.0],
                       problem=problem)
    current = post(client, bundle, moving_of(csv))["current"]["measurement"]
    want = rival_errors(
        frame, [3], 119, 139, lambda sold, day, shop, shift: float(np.mean(
            [sold[day - back, shop] for back in range(2, 7)]
        ))
    )
    assert current["metrics"][0]["value"] == pytest.approx(want.mean())
    assert current["notes"] == [
        periods.PAST_MEAN.format(periods=5, lag=2), periods.UNLIKE_LEARNED
    ]


def test_current_written_in_column(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    列で書いた今のやり方は, 当てる日の行の値と比べ, いつ決めた値かで有利に
    なりうることを知らせるのを確かめる関数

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
    frame = sales(143)
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    bundle = add_ahead(client, tmp_path, "新", frame, [2.0, 1.0], "range",
                       problem=problem)
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    csv = tmp_path / "rows.csv"
    frame.assign(guess=frame["y"] + number % 7).to_csv(csv, index=False)
    current = post(client, bundle, moving_of(csv))["current"]["measurement"]
    want = rival_errors(
        frame, [1, 2, 3], 119, 139, lambda sold, day, shop, shift:
        sold[day + shift, shop] + (day + shift) % 7
    )
    assert current["metrics"][0]["value"] == pytest.approx(want.mean())
    assert current["notes"] == [
        periods.AHEAD_COLUMN.format(span="1〜3", column="guess")
    ]


def test_rivals_that_cannot_be_measured(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    相手の答えが分からなければ理由を返し, 別の期間で測った相手とは比べないこと
    を確かめる関数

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
    frame = sales(143)
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    evaluation = moving_of(csv)
    bundle = add_ahead(client, tmp_path, "新", frame, [2.0, 1.0],
                       problem=amount_problem(tmp_path, None))
    view = post(client, bundle, evaluation, question=USABLE)
    assert "今のやり方をデータでどう書きますか" in view["current"]["reason"]

    # 前のモデルの期間 (91 日目から) で測った相手
    old = add_ahead(client, tmp_path, "前", sales(103), [2.0, 0.0])
    simple = post(client, old, evaluation)["simple"]["measurement"]
    assert simple["subject"]["period"]["start"] == day_name(91)
    reason = measure_module.OTHER_SETTING.format(name="期間")
    asked = client.post("/api/measurements/answer", json={
        "question": {**USABLE, "line": 80.0},
        "measurement": view["measurement"]["id"], "simple": simple["id"],
    }).json()
    assert asked["simple"]["reason"] == reason
    assert (asked["answer"], asked["answer_reason"]) == (None, reason)
    assert "NaN" not in json.dumps(asked)
