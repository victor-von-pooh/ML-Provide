"""
学習に使っていない, いちばん新しい期間で測って比べる API のテスト
"""

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_inference.recent import OTHER_FORM
from test_api import client  # noqa: F401
from test_measurements import (
    CHOOSE,
    USABLE,
    add_model,
    amount_problem,
    evaluation_of,
    kept_in,
    paired_ends,
    post,
    refused,
    saved,
)

from ml_provide import measure as measure_module
from ml_provide import periods

# 表の最初の日
FIRST = pd.Timestamp("2026-01-01")

# 時刻の順の分け方
BY_TIME = {"method": "time", "valid": 0.15, "test": 0.15}


def day_name(number: int) -> str:
    """
    最初の日から何日後かを, 期間に書く時刻の形にする関数

    Parameters
    ----------
    number: int
        何日後か

    Returns
    ----------
    name: str
        ISO 8601 の文字
    """
    name = (FIRST + pd.Timedelta(days=number)).isoformat()

    return name


def sales(days: int) -> pd.DataFrame:
    """
    2 つの店の日別の表を作る関数

    日数を増やしても, 前からある日の値は変わらない

    Parameters
    ----------
    days: int
        日数

    Returns
    ----------
    frame: pd.DataFrame
        day, shop, x, y と, 天気にあたる z の列
    """
    number = np.repeat(np.arange(days), 2)
    shop = np.tile([0, 1], days)
    frame = pd.DataFrame({
        "day": [day_name(one)[:10] for one in number],
        "shop": np.where(shop == 0, "東", "西"),
        "x": 100.0 + number * 10 + shop,
        "z": (number * 7 + shop * 3) % 5 * 1.0,
        "y": 200.0 + number * 20 + (number * 3 + shop) % 11,
    })

    return frame


def add_ahead(
    api: TestClient, root: Path, name: str, train: pd.DataFrame,
    slopes: list[float], mode: str = "point", horizon: int = 3,
    problem: Optional[str] = None, **recipe: Any
) -> str:
    """
    x と z に傾きをかけて, 先の期の y を予測する推論パッケージを登録する関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        実験を置くディレクトリ
    name: str
        名前
    train: pd.DataFrame
        学習のデータ
    slopes: list[float]
        x, z の傾き. 何期先の予測でも同じ
    mode: str = "point"
        point (horizon 期先だけ) か range (1 期先からの全て)
    horizon: int = 3
        何期先か
    problem: Optional[str] = None
        つなぐ問題の識別子
    **recipe: Any
        レシピの変える項目

    Returns
    ----------
    bundle: str
        推論パッケージの id
    """
    lead = {"op": "lead", "mode": mode, "horizon": horizon, "by": ["shop"],
            "time": "day", "freq": "1D"}
    outputs = horizon if mode == "range" else 1
    bundle = add_model(api, root, name, train, {
        "target": "y", "task": "regression", "split": BY_TIME,
        "steps": [lead, {"op": "drop_columns", "columns": ["day", "shop"]}],
        **recipe,
    }, [slopes] * outputs, [0.0] * outputs, problem=problem)

    return bundle


def moving_of(source: Path, **more: Any) -> dict[str, Any]:
    """
    時間とともに進むデータで測る評価を作る関数

    Parameters
    ----------
    source: Path
        評価のデータの場所
    **more: Any
        evaluation_of の他の引数

    Returns
    ----------
    evaluation: dict[str, Any]
        評価
    """
    evaluation = {**evaluation_of(source, **more), "method": "moving"}

    return evaluation


def errors_of(
    frame: pd.DataFrame, slopes: list[float], shifts: list[int],
    first: int, last: int
) -> pd.Series:
    """
    期間の中で出した予測の絶対誤差の平均を, 1 行ずつ数えて返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        sales の表
    slopes: list[float]
        x, z の傾き
    shifts: list[int]
        予測する期
    first: int
        期間の最初の日
    last: int
        期間の最後の日

    Returns
    ----------
    errors: pd.Series
        予測を出した日 (何日後か) ごとの誤差. 店の数だけ同じ日がある
    """
    truth = {(row.day, row.shop): row.y for row in frame.itertuples()}
    days, values = [], []
    for row in frame.itertuples():
        number = (pd.Timestamp(row.day) - FIRST).days
        if first <= number <= last:
            guess = float(np.dot(slopes, [row.x, row.z][:len(slopes)]))
            days.append(number)
            values.append(np.mean([
                abs(guess - truth[day_name(number + shift)[:10], row.shop])
                for shift in shifts
            ]))
    errors = pd.Series(values, index=days)

    return errors


@pytest.mark.parametrize("mode, shifts", [("point", [3]),
                                          ("range", [1, 2, 3])])
def test_compares_in_unused_period(
    client: TestClient, tmp_path: Path,  # noqa: F811
    mode: str, shifts: list[int]
) -> None:
    """
    データが増えて列も足した新しいモデルと前のモデルを, どちらも学習に使って
    いない期間の件だけで比べ, 手計算と合う差が返ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    mode: str
        point か range
    shifts: list[int]
        予測する期

    Returns
    ----------
    None
    """
    # 前のモデルが学習に使った最後の正解は 84 日目, 新しいモデルは 118 日目
    frame = sales(143)
    csv = tmp_path / "grown.csv"
    frame.to_csv(csv, index=False)
    # (問題で人をまとまりと答えていても, 1 週間ごとに数える)
    problem = amount_problem(tmp_path, None, group_column="member")
    old = add_ahead(client, tmp_path, "前", sales(103).drop(columns="z"),
                    [2.0], mode, problem=problem)
    new = add_ahead(client, tmp_path, "新", frame, [2.0, 1.0], mode,
                    problem=problem)
    evaluation = moving_of(csv)
    view = post(client, new, evaluation, question=CHOOSE, other_bundle=old)

    # それぞれの期間は, 学習に使った最後の日の後から
    form = {"horizon": 3, "mode": mode, "freq": "P1DT0H0M0S",
            "targets": ["y"]}
    shared = {"start": day_name(119), "end": day_name(139), "blocks": 3,
              "days": 7, "narrow": False,
              "series": {"columns": ["shop"], "count": 2}}
    mine, rival = view["measurement"], view["other"]["measurement"]
    assert mine["subject"]["period"] == {
        **shared, **form, "learned_until": day_name(118)
    }
    assert rival["subject"]["period"] == {
        **shared, **form, "learned_until": day_name(84),
        "start": day_name(91), "blocks": 7,
    }
    assert mine["subject"]["reading"]["targets"] == ["y"]
    assert mine["metrics"][0]["value"] == pytest.approx(
        errors_of(frame, [2.0, 1.0], shifts, 119, 139).mean(), abs=1e-3
    )
    assert rival["metrics"][0]["value"] == pytest.approx(
        errors_of(frame, [2.0], shifts, 91, 139).mean(), abs=1e-3
    )

    # 差は, 短いほうの期間の 3 週間から (自由度 2)
    first, second = (errors_of(frame, slopes, shifts, 119, 139)
                     for slopes in ([2.0, 1.0], [2.0]))
    weeks = [str((day - 119) // 7) for day in first.index]
    ends = paired_ends(first.to_numpy(), second.to_numpy(), weeks, 2.920)
    gap = view["gap"]
    assert (gap["value"], gap["low"], gap["high"]) == (
        pytest.approx(ends, abs=2e-3)
    )
    assert (gap["count"], gap["groups"]) == (42, 3)
    assert (gap["measurement"], gap["other"]) == (
        pytest.approx(first.mean(), abs=1e-3),
        pytest.approx(second.mean(), abs=1e-3),
    )
    assert gap["period"] == {**shared, "learned_until": {
        "measurement": day_name(118), "other": day_name(84)
    }}

    # 答えの限界は期間の長さで書き, 期間の違いを外した件と数えない
    answer = view["answer"]
    assert answer["answer"] == "first"
    assert answer["gap"] == {key: gap[key] for key in answer["gap"]}
    assert answer["limits"] == [
        "測った期間が 3 週間分と短いので、90% 信頼区間は目安です。言い切るに"
        "は 30 週間分以上必要です。"
    ]
    assert view["left_out_effect"] is None

    # 番号からも同じ答え. 測り直さず, 相手を入れ替えると差の向きだけが変わる
    names = saved(client)
    # (2 つのモデルと, 簡単なやり方の 3 つの候補)
    assert len(names) == 5
    answered = client.post("/api/measurements/answer", json={
        "question": CHOOSE, "measurement": mine["id"], "other": rival["id"],
    }).json()
    assert (answered["gap"], answered["answer"]) == (gap, answer)
    swapped = post(client, old, evaluation, question=CHOOSE,
                   other_measurement=mine["id"])
    assert swapped["measurement"]["id"] == rival["id"]
    assert swapped["gap"]["value"] == pytest.approx(-gap["value"])
    assert swapped["gap"]["period"]["start"] == day_name(119)
    assert swapped["answer"]["answer"] == "second"
    assert swapped["answer"]["limits"] == answer["limits"]
    # (増えるのは, 前のモデルの期間で測った簡単なやり方の 3 つだけ)
    again = saved(client)
    assert set(names) < set(again) and len(again) == 8


def test_rows_not_predicted(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    予測できなかった件と正解の無い件を, 比べる期間の中だけで数えることを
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
    old = add_ahead(client, tmp_path, "前", sales(103).drop(columns="z"),
                    [2.0])
    frame = sales(143)
    # x が無いとどちらも, z が無いと新しいモデルだけが予測できない. 100 日目は
    # 前のモデルだけが測る期間. 128 日目の正解が無いと, 125 日目の件は数え
    # られない
    frame.loc[frame["day"] == day_name(100)[:10], "x"] = None
    frame.loc[frame["day"] == day_name(122)[:10], "x"] = None
    frame.loc[frame["day"] == day_name(131)[:10], "z"] = None
    frame.loc[frame["day"] == day_name(128)[:10], "y"] = None
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    new = add_ahead(client, tmp_path, "新", frame, [2.0, 1.0])
    view = post(client, new, moving_of(csv), question=CHOOSE,
                other_bundle=old)
    assert view["measurement"]["left_out"] == {
        "failed": 4, "unlabeled": 2, "learned": 0
    }
    assert view["other"]["measurement"]["left_out"] == {
        "failed": 4, "unlabeled": 2, "learned": 0
    }
    assert view["gap"]["count"] == 42 - 6
    # (前のモデルの予測できなかった件は, 比べる期間の 2 行だけ)
    assert view["answer"]["limits"][:4] == [
        "予測できなかった件が 4 行あり、数に入れていません。",
        "正解の無い件が 2 行あり、数に入れていません。",
        "予測できなかった件が 2 行あり、数に入れていません。",
        "片方でしか測れなかった件が 2 行あり、比べていません。",
    ]

    # 残った行の偏りは, 前のモデルが同じ期間で測れた件から調べる
    effect = view["left_out_effect"]
    kept = errors_of(frame.fillna({"x": 0, "z": 0, "y": 0}), [2.0], [3], 119,
                     139)
    kept = kept.drop([122, 125])
    assert effect["count"] == 4
    assert effect["metrics"][0]["whole"] == pytest.approx(kept.mean(),
                                                          abs=1e-3)
    assert effect["metrics"][0]["rest"] == pytest.approx(
        kept.drop(131).mean(), abs=1e-3
    )


def test_usable_needs_more_days(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    使ってよい線に届いたかがはっきりしなければ, 日が進むのを待つ文を返すことを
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
    bundle = add_ahead(client, tmp_path, "前", sales(103), [2.0, 1.0])
    frame = sales(120)
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)

    # 線が測った値と同じとき
    middle = float(errors_of(frame, [2.0, 1.0], [3], 89, 116).mean())
    unsure = post(client, bundle, moving_of(csv),
                  question={**USABLE, "line": middle})["answer"]
    assert unsure["level"] == "unknown"
    assert periods.MORE_DAYS in unsure["missing"][0]
    assert "件数" not in "".join(unsure["missing"] + unsure["limits"])


def test_one_block(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    1 週間分しか無ければ信頼区間を出さず, 足りなければ理由を返すことを確かめる
    関数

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
    first, second = (
        add_ahead(client, tmp_path, name, sales(103), [slope, 1.0])
        for name, slope in (("前", 2.0), ("新", 2.1))
    )
    csv = tmp_path / "rows.csv"
    sales(95).to_csv(csv, index=False)
    view = post(client, first, moving_of(csv), question=CHOOSE,
                other_bundle=second)
    reason = "測った期間が 1 週間分だけなので、信頼区間を出せません。"
    assert view["gap"]["low"] is None
    assert view["gap"]["reason"] == reason
    assert view["measurement"]["metrics"][0]["reason"] == reason
    assert view["answer"]["answer"] == "unknown"
    assert reason in view["answer"]["missing"]

    sales(94).to_csv(csv, index=False)
    assert refused(client, first, moving_of(csv)).startswith(
        "どの推論パッケージも学習に使っていない期間が 6 日分しかありません。"
    )


def test_other_that_cannot_be_compared(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    比べる相手を期間で測れないか, 予測するものか測り方が違えば, 測れたモデルの
    結果と比べられない理由を返すことを確かめる関数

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
    bundle = add_ahead(client, tmp_path, "新", frame, [2.0, 1.0])

    # いつまでのデータで学習したかが分からない
    lost = add_ahead(client, tmp_path, "別", sales(143).assign(x=1.0),
                     [2.0, 1.0])
    view = post(client, bundle, evaluation, question=CHOOSE,
                other_bundle=lost)
    assert view["measurement"]["metrics"][0]["value"] is not None
    assert view["other"]["measurement"] is None
    assert view["other"]["reason"].startswith("学習に使った行のうち、新しい側")
    assert view["gap"] is None and view["answer"] is None

    # 何期先を予測するかが違う
    for name, mode, horizon in (("二", "point", 2), ("全", "range", 3)):
        rival = add_ahead(client, tmp_path, name, frame, [2.0, 1.0], mode,
                          horizon)
        view = post(client, bundle, evaluation, question=CHOOSE,
                    other_bundle=rival)
        assert view["other"]["measurement"] is not None
        assert view["gap"] is None and view["answer"] is None
        assert view["gap_reason"] == view["answer_reason"] == OTHER_FORM

    # 固定のデータで測った結果
    number = post(client, bundle, evaluation_of(csv))["measurement"]["id"]
    view = post(client, bundle, evaluation, question=CHOOSE,
                other_measurement=number)
    assert view["gap"] is None and view["answer"] is None
    assert "評価" in view["gap_reason"]


def test_other_end_of_period(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    休業日の行を前処理で除くかどうかが違い, 測れる最後の日が違うモデルどうしも,
    両方で測った期間の同じ件で比べることを確かめる関数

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
    # 水曜日が休業日で, 最後の 139 日目も水曜日. 休業日を除くモデルが最後に
    # 測れるのは月曜日の 137 日目, 除かないモデルは 138 日目
    frame = sales(140)
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    opened = pd.to_datetime(frame["day"]).dt.day_of_week != 2
    frame["open"] = opened.astype(int)
    frame.loc[~opened, "y"] = 0.0
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    lead = {"op": "lead", "horizon": 1, "by": ["shop"], "time": "day",
            "freq": "1D"}
    drop = {"op": "drop_columns", "columns": ["day", "shop", "open"]}
    keep = {"op": "filter_rows", "column": "open", "compare": "==",
            "value": 1}
    every = add_ahead(client, tmp_path, "全て", frame, [2.0, 0.0],
                      steps=[lead, drop])
    part = add_ahead(client, tmp_path, "営業日", frame, [2.1, 1.0],
                     steps=[keep, lead, drop])
    view = post(client, part, moving_of(csv), question=CHOOSE,
                other_bundle=every)
    ends = [one["subject"]["period"]["end"] for one in (
        view["measurement"], view["other"]["measurement"]
    )]
    assert ends == [day_name(137), day_name(138)]

    # 予測を出した日と次の日が営業日の件だけを, 137 日目から 1 週間ごとに
    gap = view["gap"]
    period = gap["period"]
    assert period["end"] == day_name(137)
    truth = {(day, shop): value for day, shop, value in zip(
        number, frame["shop"], frame["y"], strict=True
    )}
    rows = frame[opened & ~number.isin(number[~opened] - 1) & (
        number > 137 - 7 * period["blocks"]
    ) & (number <= 137)]
    want = np.array([truth[number[place] + 1, row.shop]
                     for place, row in zip(rows.index, rows.itertuples(),
                                           strict=True)])
    ends = paired_ends(
        np.abs(2.1 * rows["x"] + rows["z"] - want).to_numpy(),
        np.abs(2 * rows["x"] - want).to_numpy(),
        [str((137 - number[place]) // 7) for place in rows.index],
        {2: 2.920, 1: 6.314}[period["blocks"] - 1]
    )
    assert (gap["value"], gap["low"], gap["high"]) == (
        pytest.approx(ends, abs=2e-3)
    )
    assert (gap["count"], gap["groups"]) == (len(rows), period["blocks"])

    # 除かないモデルだけが測れた件は, 比べていないことを限界に書く
    alone = 2 * 2 * period["blocks"]
    assert f"片方でしか測れなかった件が {alone} 行あり、比べていません。" in (
        view["answer"]["limits"]
    )


def test_no_shared_period(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    2 つの期間の重なりが 1 つのまとまりに足りなければ, 比べずに理由を返すことを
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
    csv = tmp_path / "rows.csv"
    sales(143).to_csv(csv, index=False)
    bundles = [add_ahead(client, tmp_path, name, sales(143), [slope, 1.0])
               for name, slope in (("前", 2.0), ("新", 2.1))]
    first, second = (
        post(client, bundle, moving_of(csv))["measurement"]["id"]
        for bundle in bundles
    )
    path = kept_in(client) / f"{second}.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    content["subject"]["period"]["end"] = day_name(124)
    path.write_text(json.dumps(content), encoding="utf-8")
    view = client.post("/api/measurements/answer", json={
        "question": CHOOSE, "measurement": first, "other": second,
    }).json()
    reason = periods.NO_SHARED.format(days="1 週間")
    assert (view["gap_reason"], view["answer_reason"]) == (reason, reason)


def test_narrow_interval(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    予測する先が 1 日に満たなければ, 信頼区間が狭めに出ることを答えの限界と
    差に添えることを確かめる関数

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
    # 1 時間ごとの記録で, 6 時間先まで
    frame = sales(600)
    hours = np.repeat(np.arange(600), 2)
    frame["day"] = [
        str(FIRST + pd.Timedelta(hours=int(hour))) for hour in hours
    ]
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    lead = {"op": "lead", "mode": "range", "horizon": 6, "by": ["shop"],
            "time": "day", "freq": "1h"}
    first, second = (
        add_ahead(client, tmp_path, name, frame, [slope, 1.0], "range", 6,
                  steps=[lead, {"op": "drop_columns",
                                "columns": ["day", "shop"]}])
        for name, slope in (("前", 2.0), ("新", 2.1))
    )
    for question in (CHOOSE, {**USABLE, "line": 1e6}):
        view = post(client, first, moving_of(csv), question=question,
                    other_bundle=second)
        assert view["gap"]["period"]["days"] == 1
        assert view["answer"]["limits"][-1] == periods.NARROW
        assert view["gap"]["notes"] == [periods.NARROW]


def test_refuses_period(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    期間を選べない推論パッケージと, 期間で測る評価では使えない設定を, 理由を
    付けて断ることを確かめる関数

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
    bundle = add_ahead(client, tmp_path, "新", frame, [2.0, 1.0])
    for more, reason in (
        ({"set_aside": True}, measure_module.ASIDE_MODEL),
        ({"left_out": 2}, periods.WHOLE_PERIOD),
        ({"whole_data": {"source": str(csv)}}, periods.WHOLE_PERIOD),
        ({"group_column": "shop"}, "まとまりの列は選べません。"),
        ({"target": "x"}, "目的変数ではありません。"),
    ):
        assert reason in refused(client, bundle, evaluation, **more)

    # 時刻の順に分けていない
    mixed = add_ahead(client, tmp_path, "順", frame, [2.0, 1.0], split={
        "method": "random", "valid": 0.15, "test": 0.15, "seed": 0
    })
    assert "時刻の順に分けずに" in refused(client, mixed, evaluation)


@pytest.mark.parametrize("days, count, text", [
    (7, 16, "測った期間が 16 週間分と短いので、90% 信頼区間は目安です。言い"
     "切るには 30 週間分以上必要です。"),
    (28, 4, "測った期間が 16 週間分と短いので、90% 信頼区間は目安です。言い"
     "切るには 120 週間分以上必要です。"),
    (1, 9, "測った期間が 9 日分と短いので、90% 信頼区間は目安です。言い切るに"
     "は 30 日分以上必要です。"),
])
def test_length_of_period_in_words(days: int, count: int, text: str) -> None:
    """
    まとまりの数の文を期間の長さの文に言い直し, ほかの値は変えないことを確かめる
    関数

    Parameters
    ----------
    days: int
        1 つのまとまりの日数
    count: int
        まとまりの数
    text: str
        言い直した文

    Returns
    ----------
    None
    """
    head = "しきい値 (平均絶対誤差) を"
    given = periods.FEW_COUNTED_GROUPS.format(place=head, count=count,
                                              needed=30)
    told = periods.in_period_words(
        {"limits": [given, "ほか"], "count": count, "low": None}, days
    )
    assert told == {"limits": [head + text, "ほか"], "count": count,
                    "low": None}


@pytest.mark.parametrize("mode", ["point", "range"])
def test_ahead_bundle_fits_problem(
    client: TestClient, tmp_path: Path, mode: str  # noqa: F811
) -> None:
    """
    1 期先からの全てを予測する推論パッケージを, 同じ目的の列の問題とずれている
    とみなさず, 目的の列が違う問題ではずれを知らせることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    mode: str
        point か range

    Returns
    ----------
    None
    """
    problem = amount_problem(tmp_path, None)
    train = sales(103)
    fits = add_ahead(client, tmp_path, "合う", train, [2.0, 1.0], mode,
                     problem=problem)
    linked = client.get(f"/api/bundles/{fits}/problem").json()["linked"]
    assert linked["issues"] == []

    # (学習に使う列はそのままで, 当てる列だけを替える)
    other = train.rename(columns={"y": "amount"})
    wrong = add_ahead(client, tmp_path, "違う", other, [2.0, 1.0], mode,
                      problem=problem, target="amount")
    linked = client.get(f"/api/bundles/{wrong}/problem").json()["linked"]
    issue = next(text for text in linked["issues"] if "目的変数" in text)
    assert "列 y と" in issue and "列 amount が" in issue
