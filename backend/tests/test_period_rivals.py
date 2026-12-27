"""
今のやり方と簡単なやり方を, モデルと同じ期間で測って比べる API のテスト
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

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
from ml_provide.period_rivals import simple_answers

# N 期先だけを当てる実験の評価の表
POINT_TABLE: list[dict[str, Any]] = [
    {"rows": 4, "better_rows": 3, "worse_rows": 1, "trivial_answer": answer,
     "trivial_name": f"常に{label} ({answer:.4g}) を返すモデル",
     "trivial_kind": "constant"}
    for label, answer in (("平均値", 1500.0), ("中央値", 1800.0))
]


def range_table(answers: dict[str, list[float]]) -> list[dict[str, Any]]:
    """
    1 期先からの全てを当てる実験の, 先の期ごとに比べた評価の表を作る関数

    Parameters
    ----------
    answers: dict[str, list[float]]
        平均値などの呼び方から, 先の期ごとの値

    Returns
    ----------
    rows: list[dict[str, Any]]
        評価の表の行
    """
    rows = [
        {"rows": 4, "metric": "mae", "column": f"y_lead{place}",
         "trivial_name": f"常に{label} ({value:.4g}) を返すモデル",
         "trivial_kind": "constant", "diff_mean": -1.0}
        for label, values in answers.items()
        for place, value in enumerate(values, 1)
    ]

    return rows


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
    30 週間分あり, 線に届いて, いつも同じ答えを返すやり方が線に届かなければ
    「使ってよい」と答え, 簡単なやり方との差の幅も番号から求められることを
    確かめる関数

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
    bundle = add_ahead(client, tmp_path, "前", sales(103), [2.0, 1.0],
                       table=POINT_TABLE)
    question = {**USABLE, "line": 80.0}
    view = post(client, bundle, moving_of(csv), question=question)
    period = view["measurement"]["subject"]["period"]
    first, last = ((pd.Timestamp(period[key]) - FIRST).days
                   for key in ("start", "end"))
    assert (period["blocks"], first, last) == (30, 85, 294)

    # 期間の売上には, 中央値のほうが平均値より近い
    errors = {
        value: rival_errors(frame, [3], first, last,
                            lambda sold, day, shop, shift, value=value: value)
        for value in (1500.0, 1800.0)
    }
    simple = view["simple"]["measurement"]
    assert simple["subject"]["name"] == "常に中央値 (1800) を返すモデル"
    assert simple["metrics"][0]["value"] == pytest.approx(
        errors[1800.0].mean()
    )
    assert (simple["metrics"][0]["count"], simple["metrics"][0]["groups"]
            ) == (420, 30)
    assert simple["subject"]["period"] == period
    assert simple["learned_checked"] is None
    assert len(view["simple"]["candidates"]) == 2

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
        model.to_numpy(), errors[1800.0],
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


def test_simple_for_each_day_ahead(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    1 日先からの全てを当てるモデルでは, 簡単なやり方も, 学習の段階が先の日ごと
    に求めた値を答えることを確かめる関数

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
    answers = {"平均値": [1500.0, 1520.0, 1540.0],
               "中央値": [2800.0, 2820.0, 2850.0]}
    bundle = add_ahead(client, tmp_path, "全", frame, [2.0, 1.0], "range",
                       table=range_table(answers))
    view = post(client, bundle, moving_of(csv), question=USABLE)
    simple = view["simple"]["measurement"]
    assert simple["subject"]["name"] == (
        "常に列ごとの中央値 (2800〜2850) を返すモデル"
    )
    assert simple["metrics"][0]["value"] == pytest.approx(rival_errors(
        frame, [1, 2, 3], 119, 139,
        lambda sold, day, shop, shift: answers["中央値"][shift - 1]
    ).mean())
    assert simple["metrics"][0]["count"] == 42
    assert len(view["simple"]["candidates"]) == 2


def test_label_missing_for_some_days() -> None:
    """
    前の相手と同じ値なので書かれなかった相手を, 先の期の全てで同じ種類の値に
    そろえ, 答えの分からない期があれば候補を作らないことを確かめる関数

    Returns
    ----------
    None
    """
    def spec(**values: float) -> dict[str, Any]:
        return {"answers": [
            {"name": f"常に{label} ({value:.4g}) を返すモデル",
             "answer": value} for label, value in values.items()
        ]}

    first = spec(平均値=5.0, 中央値=3.0)
    second = spec(平均値=6.0, 中央値=3.0, 最頻値=0.0)
    assert simple_answers([first, second]) == [
        {"name": "常に列ごとの平均値 (5〜6) を返すモデル",
         "answer": [5.0, 6.0]},
        {"name": "常に中央値 (3) を返すモデル", "answer": [3.0, 3.0]},
        {"name": "常に列ごとの最頻値 (0〜3) を返すモデル",
         "answer": [3.0, 0.0]},
    ]
    assert simple_answers([first, spec()]) == []
    assert simple_answers([second])[2] == {
        "name": "常に最頻値 (0) を返すモデル", "answer": [0.0]
    }


@pytest.mark.parametrize("mode, rule, lag, backs, note", [
    # 前の週の同じ曜日. 3 日先なら 4 日前の値で, もう分かっている
    ("point", {"type": "lag", "periods": 7}, 2, [6, 5, 4], None),
    ("range", {"type": "lag", "periods": 7}, 2, [6, 5, 4], None),
    # 5 日前の分までしか分からなければ, 3 日先だけ, もう 1 週間さかのぼる. 6 日前
    # の分までなら, 2 日先も
    ("point", {"type": "lag", "periods": 7}, 5, [6, 5, 11],
     periods.EARLIER_VALUE.format(periods=7)),
    ("range", {"type": "lag", "periods": 7}, 5, [6, 5, 11],
     periods.EARLIER_PART.format(periods=7, span="3")),
    ("range", {"type": "lag", "periods": 7}, 6, [6, 12, 11],
     periods.EARLIER_PART.format(periods=7, span="2〜3")),
    # 前の日と同じなら, どの先の日も, 分かっている中で一番新しい日
    ("range", {"type": "lag", "periods": 1}, 1, [1, 1, 1],
     periods.EARLIER_VALUE.format(periods=1)),
], ids=["known-point", "known-range", "back-point", "back-range",
        "back-more", "latest"])
def test_current_from_known_values(
    client: TestClient, tmp_path: Path, mode: str,  # noqa: F811
    rule: dict[str, Any], lag: int, backs: list[int], note: Optional[str]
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
    note: Optional[str]
        結果に添える文 (無ければ None)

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
    assert current["notes"] == ([] if note is None else [note])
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
        periods.EARLIER_MEAN.format(periods=5, lag=2)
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
    assert view["simple"]["reason"] == measure_module.NO_SIMPLE
    assert "今のやり方をデータでどう書きますか" in view["current"]["reason"]

    # 前のモデルの期間 (91 日目から) で測った相手
    old = add_ahead(client, tmp_path, "前", sales(103), [2.0, 0.0],
                    table=POINT_TABLE)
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
