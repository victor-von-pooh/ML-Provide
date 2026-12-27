"""
段をつないだ推論を初めから終わりまで動かして, 次の段が学習のときと同じように
答えることのテスト
"""

from pathlib import Path
from typing import Any, Optional

import ml_quest
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_chains import PROBLEM_ID, UMBRELLA
from test_class_words import save_chain, write_stage
from test_link_values import FILL, HOT, LAST, LOWER, SCALE, rule

# 2 段目が使わない x を落とす手順
DROP_X = {"op": "drop_columns", "columns": ["x"]}

# sky が空の行を除く手順
DROP_BLANK = {"op": "drop_missing", "columns": ["sky"]}

# 前の日の x
LAST_X = {"op": "lag", "columns": ["x"], "lags": [1]}


def add_shoes(home: Path) -> None:
    """
    傘の答えから, 長靴が要るかを決める 3 段目を問題に足す関数

    Parameters
    ----------
    home: Path
        ML-Pathfinder の保存場所 (save_chain で 2 段の問題を置いたもの)

    Returns
    ----------
    None
    """
    place = home / "problems" / PROBLEM_ID / "problem.yaml"
    problem = ml_quest.add_part(ml_quest.load_problem(place), "長靴")
    for key, value in {
        **{key.replace("parts.1", "parts.2"): value
           for key, value in UMBRELLA.items()},
        "ml.parts.2.information.columns": ["x", "sky", "label", "shoes"],
        "ml.parts.2.target.column": "shoes",
        "ml.parts.2.information.known": ["label"],
        "ml.parts.2.information.unknown": ["x", "sky"],
        "ml.parts.2.from": [
            {"part": "傘", "output": "label", "column": "label"}
        ],
        "ml.parts.2.what": "長靴が要るか", "action.part": "長靴",
    }.items():
        problem = ml_quest.answer(problem, key, value)
    ml_quest.save_problem(problem, place)


def link_column(home: Path, column: str) -> None:
    """
    傘の段で, 天気の答えを入れる列を選び直す関数

    Parameters
    ----------
    home: Path
        ML-Pathfinder の保存場所 (save_chain で 2 段の問題を置いたもの)
    column: str
        天気の答えを入れる列

    Returns
    ----------
    None
    """
    place = home / "problems" / PROBLEM_ID / "problem.yaml"
    problem = ml_quest.load_problem(place)
    for key, value in {
        "ml.parts.1.information.columns": ["x", column, "label"],
        "ml.parts.1.information.known": [column],
        "ml.parts.1.from": [
            {"part": "天気", "output": "sky", "column": column}
        ],
    }.items():
        problem = ml_quest.answer(problem, key, value)
    ml_quest.save_problem(problem, place)


def chained(
    api: TestClient, root: Path, home: Path, frame: pd.DataFrame,
    first: list[dict[str, Any]], second: list[dict[str, Any]],
    weight: list[list[float]], bias: list[float],
    third: Optional[tuple[Any, Any, Any]] = None
) -> Any:
    """
    x から sky を当てる段と, sky から傘が要るかを当てる段をつないで推論する
    関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        一時ディレクトリ
    home: Path
        ML-Pathfinder の保存場所
    frame: pd.DataFrame
        x, sky, label の表 (sky の答えは x の 1.5 と 2.5 で変わる). 3 段目が
        あれば shoes も
    first: list[dict[str, Any]]
        1 段目の sky の前処理
    second: list[dict[str, Any]]
        2 段目の前処理
    weight: list[list[float]]
        2 段目の重み
    bias: list[float]
        2 段目の切片
    third: Optional[tuple[Any, Any, Any]] = None
        label から shoes を当てる 3 段目の, 前処理と重みと切片

    Returns
    ----------
    response: Any
        段をつないだ推論の返事
    """
    kinds = frame["sky"].nunique()
    weather = write_stage(api, root / "weather", frame, {
        "target": "sky",
        "steps": [{
            "op": "drop_columns", "columns": list(frame.columns[2:])
        }, *first],
    }, [[0.0], [8.0], [16.0]][:kinds], [0.0, -12.0, -32.0][:kinds])
    umbrella = write_stage(api, root / "umbrella", frame, {
        "target": "label", "steps": [
            *({"op": "drop_columns", "columns": [name]}
              for name in frame.columns[3:]), *second
        ],
    }, weight, bias)
    bundles = {"天気": weather, "傘": umbrella}
    save_chain(home, {"sky": str(frame["sky"].iloc[-1]), "label": "要る"})
    if third:
        steps, *rest = third
        bundles["長靴"] = write_stage(api, root / "shoes", frame, {
            "target": "shoes", "steps": steps
        }, *rest)
        add_shoes(home)
    source = root / "given.csv"
    frame.to_csv(source, index=False)
    response = api.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": bundles, "source": str(source),
    })

    return response


def result_rows(api: TestClient, response: Any) -> list[dict[str, Any]]:
    """
    段をつないだ推論の結果の行を読む関数

    Parameters
    ----------
    api: TestClient
        クライアント
    response: Any
        段をつないだ推論の返事

    Returns
    ----------
    rows: list[dict[str, Any]]
        結果の行 (ファイルの並び)
    """
    assert response.status_code == 201, response.text
    place = f"/api/results/{response.json()['id']}/rows?limit=100"
    rows: list[dict[str, Any]] = api.get(place).json()["rows"]

    return rows


@pytest.mark.parametrize(("names", "first", "step"), [
    ((1, 2), [], rule("==", 2)),
    ((1, 2), [], rule(">=", 2)),
    ((False, True), [], rule("==", True)),
    # (クラスは名前の順に並ぶ)
    (("HARE", "Snow"), [LOWER], rule("==", "Snow")),
], ids=["equal", "least", "bool", "writing"])
def test_chain_meets_the_condition(
    client: TestClient, tmp_path: Path, pathfinder_home: Path,  # noqa: F811
    names: tuple[Any, Any], first: list[dict[str, Any]], step: dict[str, Any]
) -> None:
    """
    次の段がつなぎの列に条件をかけていても, 本当の値を渡したときと同じ答えに
    なることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    names: tuple[Any, Any]
        つなぎの列の値
    first: list[dict[str, Any]]
        1 段目の sky の前処理
    step: dict[str, Any]
        2 段目の条件

    Returns
    ----------
    None
    """
    x = np.linspace(0, 3, 40)
    frame = pd.DataFrame({
        "x": x, "sky": [names[int(item)] for item in x > 1.5],
        "label": np.where(x > 1.5, "要る", "要らない"),
    })
    rows = result_rows(client, chained(
        client, tmp_path, pathfinder_home, frame, first, [DROP_X, step],
        [[-5.0], [5.0]], [2.5, -2.5]
    ))
    assert [row["prediction"] for row in rows] == list(frame["label"])


def test_chain_skips_only_the_unlearned_kind(
    client: TestClient, tmp_path: Path, pathfinder_home: Path  # noqa: F811
) -> None:
    """
    2 段目が学習していない種類を 1 段目が答えた行だけ, 予測せずに理由を書く
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    # 2 段目の学習では, 正解が空の雪の行を使わない
    x = np.linspace(0, 3, 40)
    sky = np.where(x > 2.5, "3雪", np.where(x > 1.5, "2雨", "1晴"))
    label = np.where(x > 1.5, "要る", "要らない").astype(object)
    label[x > 2.5] = None
    frame = pd.DataFrame({"x": x, "sky": sky, "label": label})
    rows = result_rows(client, chained(
        client, tmp_path, pathfinder_home, frame, [], [DROP_X, HOT],
        [[-5.0, 5.0], [5.0, -5.0]], [0.0, 0.0]
    ))
    unseen = [row for row in rows if row["status"] == "skipped"]
    assert len(unseen) == int((x > 2.5).sum())
    assert {row["reason"] for row in unseen} == {
        "1 段目「天気」の予測「3雪」は、2 段目「傘」が学習した「sky」の値 "
        "(1晴、2雨) に無いので、予測していません。"
    }
    assert all(row["prediction"] is None for row in unseen)
    assert {row["prediction"] for row in rows if row["status"] == "ok"} == {
        "要る", "要らない"
    }


def test_chain_refuses_values_of_another_kind(
    client: TestClient, tmp_path: Path, pathfinder_home: Path  # noqa: F811
) -> None:
    """
    1 段目の答えを 2 段目が学習した値にできなければ, 結果を作らずに, 段と列の
    名前を伝えることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    x = np.linspace(0, 3, 40)
    frame = pd.DataFrame({
        "x": x, "sky": np.where(x > 1.5, 900, 100),
        "label": np.where(x > 1.5, "要る", "要らない"),
    })
    response = chained(client, tmp_path, pathfinder_home, frame,
                       [rule(">=", 500)], [DROP_X, SCALE], [[-5.0], [5.0]],
                       [0.0, 0.0])
    assert response.status_code == 400
    assert response.json()["detail"] == (
        "1 段目「天気」の予測を、2 段目「傘」の入力の列「sky」に渡せません。"
        "1 段目「天気」は、「sky」を条件で 2 つに分けて 0、1 と答えます。"
        "2 段目「傘」がこの列を、分ける前と後のどちらの値で学習したかを見分け"
        "られません。2 段目「傘」を学習した表の「sky」を見て、合う方で直して"
        "ください。\n"
        "・分ける前の値なら、「sky」の前処理を 1 段目「天気」と同じ「条件で列"
        "を作る」 (500 以上) だけにして学習し直すと、つなげます。作る列の名前"
        "は入れずに、「sky」を書き換えてください。空の行を扱う手順は残せ"
        "ます。\n"
        "・分けた後の答え (0、1) なら、列の名前を「sky」以外に変えて学習し直し"
        "、問題の設定で 1 段目「天気」の予測を入れる列をその名前に変えると、"
        "つなげます。"
    )
    assert client.get("/api/results").json() == []


@pytest.mark.parametrize("step", [
    rule(">=", 1), rule(">=", 5), rule("<=", 0), rule("<", 0.5)
], ids=["least-1", "least-5", "most-0", "below-half"])
@pytest.mark.parametrize(("written", "before", "after"), [
    (False, [], []), (False, [FILL], []), (False, [], [FILL]),
    (False, [DROP_BLANK], []), (True, [], []), (True, [FILL], []),
], ids=["same", "same-fill", "same-fill-after", "same-drop", "renamed",
        "renamed-fill"])
def test_chain_after_the_told_fix(
    client: TestClient, tmp_path: Path, pathfinder_home: Path,  # noqa: F811
    step: dict[str, Any], written: bool, before: list[dict[str, Any]],
    after: list[dict[str, Any]]
) -> None:
    """
    1 段目が条件で 2 つに分けていて断られた 2 段目を, 文のとおりに直すと, 本当
    の値を渡したときと同じ答えになることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    step: dict[str, Any]
        1 段目の条件
    written: bool
        2 段目の表に, 分けた後の 0 と 1 が書いてあるか
    before: list[dict[str, Any]]
        2 段目に残す, 空の行を扱う手順 (条件の前)
    after: list[dict[str, Any]]
        2 段目に残す, 空の行を扱う手順 (条件の後)

    Returns
    ----------
    None
    """
    sky = np.tile([-3.0, 0.0, 0.4, 1.0, 2.0, 5.0, 8.0], 8)
    met = {
        (">=", 1): sky >= 1, (">=", 5): sky >= 5, ("<=", 0): sky <= 0,
        ("<", 0.5): sky < 0.5,
    }[step["compare"], step["value"]]
    frame = pd.DataFrame({
        "x": np.where(met, 3.0, 0.0), "sky": sky,
        "label": np.where(met, "要る", "要らない"),
    })
    weather = write_stage(client, tmp_path / "weather", frame, {
        "target": "sky",
        "steps": [{"op": "drop_columns", "columns": ["label"]}, step],
    }, [[-4.0], [4.0]], [6.0, -6.0])
    save_chain(pathfinder_home, {"sky": "1", "label": "要る"})
    source = tmp_path / "given.csv"
    frame.to_csv(source, index=False)

    def sent(name: str, own: pd.DataFrame, steps: list[dict[str, Any]]) -> Any:
        """
        2 段目を学習し, 1 段目とつないで推論する関数

        Parameters
        ----------
        name: str
            2 段目の名前
        own: pd.DataFrame
            2 段目の表
        steps: list[dict[str, Any]]
            2 段目の前処理

        Returns
        ----------
        response: Any
            段をつないだ推論の返事
        """
        umbrella = write_stage(client, tmp_path / name, own, {
            "target": "label", "steps": [DROP_X, *steps]
        }, [[-5.0], [5.0]], [2.5, -2.5])
        response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
            "bundles": {"天気": weather, "傘": umbrella},
            "source": str(source),
        })

        return response

    own = frame.assign(sky=met.astype(int)) if written else frame
    refused = sent("first", own, [])
    assert refused.status_code == 400
    assert "合う方で直してください" in refused.json()["detail"]

    # 空の行を扱う手順を残すのは, 空の行がある表のとき
    if before or after:
        own = own.assign(sky=own["sky"].where(np.arange(len(own)) % 9 != 4))
    steps = [*before, *([] if written else [step]), *after]
    if written:
        own = own.rename(columns={"sky": "wet"})
        steps = [{**used, "columns": ["wet"]} for used in steps]
        link_column(pathfinder_home, "wet")
    rows = result_rows(client, sent("again", own, steps))
    assert [row["prediction"] for row in rows] == list(frame["label"])


def snowy() -> tuple[pd.DataFrame, np.ndarray]:
    """
    3 日に 1 日ほど雪が降る表を作る関数 (2 段目は, 正解が空の雪の行を学習に
    使わないので, 雪を知らない)

    Parameters
    ----------
    None

    Returns
    ----------
    found: tuple[pd.DataFrame, np.ndarray]
        x, sky, label の表と, 前の日の x (最初の日は空)
    """
    x = np.array([0.5, 2.0, 1.0, 2.8, 0.2, 1.8, 2.9, 1.2] * 6)
    sky = np.where(x > 2.5, "3雪", np.where(x > 1.5, "2雨", "1晴"))
    last = np.concatenate([[np.nan], x[:-1]])
    label = np.where(last > 1.5, "要る", "要らない").astype(object)
    label[sky == "3雪"] = None
    frame = pd.DataFrame({"x": x, "sky": sky, "label": label})

    return frame, last


UNSEEN = (
    "1 段目「天気」の予測「3雪」は、2 段目「傘」が学習した「sky」の値 "
    "(1晴、2雨) に無いので、予測していません。"
)


def test_unlearned_rows_stay_in_the_days(
    client: TestClient, tmp_path: Path, pathfinder_home: Path  # noqa: F811
) -> None:
    """
    2 段目が空の行を除いてから前の日の値を使っていても, 学習していない種類の
    次の日の答えが, 1 日ずれないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    frame, last = snowy()
    rows = result_rows(client, chained(
        client, tmp_path, pathfinder_home, frame, [], [
            {"op": "drop_missing", "columns": ["sky"]}, LAST_X, DROP_X, HOT
        ], [[-8.0, 0.0, 0.0], [8.0, 0.0, 0.0]], [12.0, -12.0]
    ))
    for row, before in list(zip(rows, last, strict=True))[1:]:
        if row["sky"] == "3雪":
            assert (row["prediction"], row["reason"]) == (None, UNSEEN)
        else:
            assert row["prediction"] == ("要る" if before > 1.5 else "要らない")


def test_unlearned_kinds_in_the_past_are_not_used(
    client: TestClient, tmp_path: Path, pathfinder_home: Path  # noqa: F811
) -> None:
    """
    2 段目がつなぎの列の前の日の値を使っていれば, 学習していない種類の次の日
    も, 理由を書いて予測しないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    frame, last = snowy()
    # (列は 今日の晴, 今日の雨, 前の日の晴, 前の日の雨)
    rows = result_rows(client, chained(
        client, tmp_path, pathfinder_home, frame, [], [DROP_X, *LAST],
        [[0.0, 0.0, 8.0, -8.0], [0.0, 0.0, -8.0, 8.0]], [0.0, 0.0]
    ))
    past = ("この行が使う過去の「sky」に、2 段目「傘」が学習していない値 "
            "(3雪) が入るので、予測していません。")
    for row, before in list(zip(rows, last, strict=True))[1:]:
        if row["sky"] == "3雪" or before > 2.5:
            assert row["prediction"] is None
            assert row["reason"] == (UNSEEN if row["sky"] == "3雪" else past)
        else:
            assert row["prediction"] == ("要る" if before > 1.5 else "要らない")


def test_third_stage_reads_the_day_before(
    client: TestClient, tmp_path: Path, pathfinder_home: Path  # noqa: F811
) -> None:
    """
    3 段目が 2 段目の答えの前の日の値を使うときは, 2 段目が予測しなかった日の
    次の日も, 理由を書いて予測せず, ほかの日の答えは変えないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    frame, last = snowy()
    today = np.where(frame["x"] > 1.5, "要る", "要らない").astype(object)
    today[frame["sky"] == "3雪"] = None
    frame = frame.assign(
        label=today, shoes=np.where(last > 1.5, "要る", "要らない")
    )
    # (3 段目は空の行を除いてから前の日を見るので, 2 段目が予測しなかった行を
    # 空で渡すと 1 日ずれる)
    rows = result_rows(client, chained(
        client, tmp_path, pathfinder_home, frame, [], [DROP_X, HOT],
        [[5.0, -5.0], [-5.0, 5.0]], [-1.0, 1.0], third=([
            {"op": "drop_columns", "columns": ["x", "sky"]},
            {"op": "drop_missing", "columns": ["label"]},
            {"op": "lag", "columns": ["label"], "lags": [1]},
            {"op": "one_hot", "columns": ["label_lag1"]},
            {"op": "drop_columns", "columns": ["label"]},
        ], [[5.0, -5.0], [-5.0, 5.0]], [1.0, -1.0])
    ))
    for index, row in enumerate(rows):
        if frame["sky"][index] == "3雪":
            assert row["prediction"] is None
            assert row["reason"] == (
                f"2 段目「傘」で予測できなかった行です。その段の理由: {UNSEEN}"
            )
        elif index and frame["sky"][index - 1] == "3雪":
            assert row["prediction"] is None
            assert row["reason"] == (
                "この行が使う過去の「label」に、2 段目「傘」が予測しなかった行の"
                "答えが入るので、予測していません。"
            )
        else:
            assert row["prediction"] == frame["shoes"][index]


@pytest.mark.parametrize(("names", "first", "steps"), [
    (("HARE", "Snow"), [LOWER], [DROP_X, rule("==", "Snow")]),
    ((0.4, 7.5), [rule(">=", 1)],
     [DROP_X, rule(">=", 1, name="flag"),
      {"op": "drop_columns", "columns": ["sky"]}]),
], ids=["writing", "rule"])
def test_table_shows_the_answers(
    client: TestClient, tmp_path: Path, pathfinder_home: Path,  # noqa: F811
    names: tuple[Any, Any], first: list[dict[str, Any]],
    steps: list[dict[str, Any]]
) -> None:
    """
    2 段目に元の書き方の値や, 条件で分ける前の値の見本を渡しても, 結果の表には
    前の段の答えが出ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    names: tuple[Any, Any]
        つなぎの列の値
    first: list[dict[str, Any]]
        1 段目の sky の前処理
    steps: list[dict[str, Any]]
        2 段目の前処理

    Returns
    ----------
    None
    """
    x = np.linspace(0, 3, 40)
    frame = pd.DataFrame({
        "x": x, "sky": [names[int(item)] for item in x > 1.5],
        "label": np.where(x > 1.5, "要る", "要らない"),
    })
    rows = result_rows(client, chained(
        client, tmp_path, pathfinder_home, frame, first, steps,
        [[-5.0], [5.0]], [2.5, -2.5]
    ))
    assert [row["prediction"] for row in rows] == list(frame["label"])
    low, high = ("hare", "snow") if names[0] == "HARE" else ("0", "1")
    assert [str(row["sky"]) for row in rows] == [
        high if item > 1.5 else low for item in x
    ]
