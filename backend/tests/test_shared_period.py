"""
期間の違う 2 つの結果を, どちらのモデルも学習に使っていない期間に切りそろえる
テスト
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from ml_quest.measurement import FEW_ITEMS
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
    CHOOSE,
    add_model,
    amount_problem,
    kept_in,
    paired_ends,
    post,
)

from ml_provide import measure as measure_module
from ml_provide import periods

# 先へずらす手順と, 営業日の行だけを残す手順
LEAD = {"op": "lead", "horizon": 1, "by": ["shop"], "time": "day",
        "freq": "1D"}
OPENED = {"op": "filter_rows", "column": "open", "compare": "==", "value": 1}
DROP = {"op": "drop_columns", "columns": ["day", "shop", "open"]}


def closed_sales(days: int) -> pd.DataFrame:
    """
    水曜日が休業日で売上が 0 の, 2 つの店の日別の表を作る関数

    Parameters
    ----------
    days: int
        日数

    Returns
    ----------
    frame: pd.DataFrame
        sales の表に, 営業日かの open を足したもの
    """
    frame = sales(days)
    opened = pd.to_datetime(frame["day"]).dt.day_of_week != 2
    frame["open"] = opened.astype(int)
    frame.loc[~opened, "y"] = 0.0

    return frame


# 除かないモデルと除くモデルの, 学習に使った最後の日と, 正解の分かる最後の日 (最初
# の日から何日後か), 比べる期間のまとまりの数
@pytest.mark.parametrize("days, learned, ends, blocks", [
    # 結果ごとに区切った期間どうしでは, 重なりが 6 日しかない
    (64, (52, 51), (62, 60), 1),
    (120, (100, 99), (118, 116), 2),
    # 除くモデルの期間は 3 週間分なので, どちらの結果も短くなる
    (148, (124, 122), (146, 144), 2),
])
def test_days_unused_by_both(
    client: TestClient, tmp_path: Path, days: int,  # noqa: F811
    learned: tuple[int, int], ends: tuple[int, int], blocks: int
) -> None:
    """
    測れる最後の日が違う 2 つのモデルを, どちらも学習に使っていない日を全て
    使って比べ, 数えなかった件を理由ごとに正しく数えることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    days: int
        表の日数
    learned: tuple[int, int]
        学習に使った最後の日
    ends: tuple[int, int]
        正解の分かる最後の日
    blocks: int
        比べる期間のまとまりの数

    Returns
    ----------
    None
    """
    frame = closed_sales(days)
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    every = add_ahead(client, tmp_path, "全て", frame, [2.0, 0.0],
                      steps=[LEAD, DROP])
    part = add_ahead(client, tmp_path, "営業日", frame, [2.1, 1.0],
                     steps=[OPENED, LEAD, DROP])
    view = post(client, part, moving_of(csv), question=CHOOSE,
                other_bundle=every)
    found = [one["subject"]["period"] for one in (
        view["other"]["measurement"], view["measurement"]
    )]
    assert [(one["learned_until"], one["end"]) for one in found] == [
        (day_name(day), day_name(end))
        for day, end in zip(learned, ends, strict=True)
    ]

    # 予測を出した日と次の日が営業日の件だけを, 最後の日から 1 週間ごとに
    last = min(ends)
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    first = last - 7 * blocks + 1
    assert first > max(learned) >= first - 7
    truth = dict(zip(zip(number, frame["shop"], strict=True), frame["y"],
                     strict=True))
    opened = {day for day, one in zip(number, frame["open"], strict=True)
              if one}
    rows = frame[number.isin([
        day for day in range(first, last + 1) if {day, day + 1} <= opened
    ])]
    want = np.array([truth[number[row.Index] + 1, row.shop]
                     for row in rows.itertuples()])
    errors = (np.abs(2.1 * rows["x"] + rows["z"] - want).to_numpy(),
              np.abs(2.0 * rows["x"] - want).to_numpy())
    gap = view["gap"]
    assert (gap["count"], gap["groups"]) == (len(rows), blocks)
    assert gap["value"] == pytest.approx(
        errors[0].mean() - errors[1].mean(), abs=2e-3
    )
    if blocks > 1:
        ends_of_gap = paired_ends(
            *errors, [str((last - number[place]) // 7)
                      for place in rows.index], 6.314
        )
        assert (gap["value"], gap["low"], gap["high"]) == (
            pytest.approx(ends_of_gap, abs=2e-3)
        )
    period = gap["period"]
    # (始まりは, 期間の中で正解の分かる最初の日)
    assert (period["start"], period["end"]) == (day_name(first),
                                                day_name(last))
    assert period["series"] == {"columns": ["shop"], "count": 2}

    # 除くモデルは, 水曜日に予測できず, 火曜日の次の日の正解が無い. 店が 2 つ
    # なので, 1 週間に 2 行ずつ
    lines = [
        f"予測できなかった件が {2 * blocks} 行あり、数に入れていません。",
        f"正解の無い件が {2 * blocks} 行あり、数に入れていません。",
        f"片方でしか測れなかった件が {4 * blocks} 行あり、比べていません。",
    ]
    limits = view["answer"]["limits"]
    assert [line for line in limits if "件が" in line] == lines

    # 番号から答えても, 相手を入れ替えても同じ
    names = [one["id"] for one in (view["measurement"],
                                   view["other"]["measurement"])]
    again = client.post("/api/measurements/answer", json={
        "question": CHOOSE, "measurement": names[0], "other": names[1],
    }).json()
    assert (again["gap"], again["answer"]) == (gap, view["answer"])
    swapped = client.post("/api/measurements/answer", json={
        "question": CHOOSE, "measurement": names[1], "other": names[0],
    }).json()
    assert swapped["gap"]["value"] == pytest.approx(-gap["value"])
    assert sorted(swapped["answer"]["limits"]) == sorted(limits)


def test_series_in_shared_period(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    比べる期間より前に閉めた店を, 比べた店の数に入れないことを確かめる関数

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
    old = add_ahead(client, tmp_path, "前", sales(103), [2.0, 0.0])
    frame = sales(143)
    # 前のモデルの期間は 91 日目から始まる. 西の店は 99 日目で閉め, 新しいモデル
    # の期間はその後から始まる
    frame = frame[(frame["shop"] == "東")
                  | (frame["day"] < day_name(100)[:10])]
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    new = add_ahead(client, tmp_path, "新", frame, [2.0, 1.0])
    view = post(client, old, moving_of(csv), question=CHOOSE,
                other_bundle=new)
    assert [one["subject"]["period"]["series"]["count"] for one in (
        view["measurement"], view["other"]["measurement"]
    )] == [2, 1]
    assert view["gap"]["period"]["series"] == {"columns": ["shop"],
                                               "count": 1}


def test_other_with_longer_blocks(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    比べられない相手の期間の長さも, 相手のまとまりの長さで言うことを確かめる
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
    frame = sales(143)
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    week, fortnight = (
        add_ahead(client, tmp_path, name, frame, [2.0, 1.0], horizon=horizon)
        for name, horizon in (("7 日先", 7), ("14 日先", 14))
    )
    view = post(client, week, moving_of(csv), question=CHOOSE,
                other_bundle=fortnight)
    other = view["other"]["measurement"]
    assert (other["subject"]["period"]["days"],
            other["subject"]["period"]["blocks"]) == (14, 1)
    assert other["metrics"][0]["reason"] == periods.ONE_BLOCK.format(
        count="2 週間"
    )


def test_current_in_shared_period(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    前のモデルのほうが長い期間で測れても, 予測できなかった件の偏りは, 今の
    やり方も比べる期間にそろえて調べることを確かめる関数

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
    # 131 日目は z が無く, 前のモデルだけが予測できない
    frame = sales(143)
    frame.loc[frame["day"] == day_name(131)[:10], "z"] = None
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    problem = amount_problem(tmp_path, {"type": "lag", "periods": 7})
    old = add_ahead(client, tmp_path, "前", sales(103), [2.0, 1.0],
                    problem=problem)
    new = add_ahead(client, tmp_path, "新", frame.drop(columns="z"), [2.0])
    view = post(client, old, moving_of(csv), question=CHOOSE,
                other_bundle=new)
    assert view["current"]["measurement"]["subject"]["period"][
        "start"
    ] == day_name(91)
    assert view["gap"]["period"]["start"] == day_name(119)

    # 前の週の同じ曜日は, 3 日先なら予測を出す日の 4 日前
    later, before = (
        frame["y"].groupby(frame["shop"]).shift(shift) for shift in (-3, 4)
    )
    number = (pd.to_datetime(frame["day"]) - FIRST).dt.days
    current = (later - before).abs().groupby(number).mean()
    gaps = errors_of(frame, [2.0], [3], 119, 139).groupby(
        level=0
    ).mean() - current.loc[119:139]
    gap = view["left_out_effect"]["gap"]
    assert view["left_out_effect"]["count"] == 2
    assert (gap["whole"], gap["rest"]) == (
        pytest.approx(gaps.mean(), abs=1e-3),
        pytest.approx(gaps.drop(131).mean(), abs=1e-3),
    )


def weekly_model(
    api: TestClient, root: Path, name: str, train: pd.DataFrame, slope: float
) -> str:
    """
    週ごとの記録から, 次の週の値を予測する推論パッケージを登録する関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        実験を置くディレクトリ
    name: str
        名前
    train: pd.DataFrame
        学習のデータ (day, x, y)
    slope: float
        x の傾き

    Returns
    ----------
    bundle: str
        推論パッケージの id
    """
    bundle = add_model(api, root, name, train, {
        "target": "y", "task": "regression",
        "split": {"method": "time", "valid": 0.15, "test": 0.15}, "steps": [
            {"op": "lead", "horizon": 1, "time": "day", "freq": "7D"},
            {"op": "drop_columns", "columns": ["day"]},
        ],
    }, [[slope]], [0.0])

    return bundle


def test_weekly_records_of_one_series(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    1 週間に 1 件しか入らない記録でも, 足りない数を行の数でなく期間の長さで
    言うことを確かめる関数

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
    number = np.arange(200)
    frame = pd.DataFrame({
        "day": [day_name(int(week) * 7)[:10] for week in number],
        "x": 100.0 + number, "y": 200.0 + 2 * number + number * 3 % 11,
    })
    first, second = (weekly_model(client, tmp_path, name, frame[:160], slope)
                     for name, slope in (("前", 2.0), ("新", 2.5)))
    csv = tmp_path / "rows.csv"

    def ask(rows: int) -> dict[str, Any]:
        frame[:rows].to_csv(csv, index=False)

        return post(client, first, moving_of(csv), question=CHOOSE,
                    other_bundle=second)

    # 予測を出せる 159 週のうち後ろの 24 週がテスト用
    view = ask(160)
    assert (view["gap"]["count"], view["gap"]["groups"]) == (24, 24)
    assert view["answer"]["limits"] == [
        periods.SHORT_PERIOD.format(count="24 週間", needed="30 週間")
    ]
    view = ask(137)
    assert (view["gap"]["count"], view["gap"]["low"]) == (1, None)
    assert view["gap"]["reason"] == periods.ONE_BLOCK.format(count="1 週間")
    assert FEW_ITEMS not in json.dumps(view, ensure_ascii=False)


def test_result_of_former_version(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    切りそろえるための記録が無い古い結果は, 答えに使わず, 測れば同じ番号で
    測り直すことを確かめる関数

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
    bundle = add_ahead(client, tmp_path, "新", frame, [2.0, 1.0])
    view = post(client, bundle, moving_of(csv))
    assert periods.RECUT not in view["measurement"]
    number = view["measurement"]["id"]
    path = kept_in(client) / f"{number}.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    del content[periods.RECUT]
    content["metrics"][0]["value"] = 0.0
    path.write_text(json.dumps(content), encoding="utf-8")
    reason = measure_module.OLD_PERIOD.format(name=number)
    for response in (
        client.post("/api/measurements/answer",
                    json={"question": CHOOSE, "measurement": number,
                          "other": number}),
        client.get(f"/api/measurements/{number}"),
    ):
        assert response.status_code == 400
        assert response.json()["detail"] == reason
    again = post(client, bundle, moving_of(csv))["measurement"]
    assert again["id"] == number
    assert again["metrics"] == view["measurement"]["metrics"]
    assert client.get(f"/api/measurements/{number}").status_code == 200
