"""
行を外して測ったときに, 残った行の偏りを控えめに見ることのテスト
"""

from pathlib import Path
from typing import Any, Optional

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_measurements import (
    CHOOSE,
    USABLE,
    add_amount,
    add_class,
    add_model,
    amount_problem,
    amount_rows,
    class_problem,
    class_rows,
    evaluation_of,
    post,
)

import ml_provide.measure as measure_module
from ml_provide.measure import (
    EASIER_GAP,
    EASIER_ROWS,
    OLD_COUNTING,
    UNCHECKED_GAP,
    UNCHECKED_ROWS,
)

REACHED = "使ってよい線に届いています。"
BEATS_CURRENT = (
    "使ってよい線は決まっていませんが、今のやり方より良い結果です。"
)


def split_rows(root: Path, hard: float) -> tuple[Path, Path]:
    """
    評価の表と, そのうち正解だけが hard ずれた 8 行を外した表を書く関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    hard: float
        外す行の, 正解をずらす量

    Returns
    ----------
    places: tuple[Path, Path]
        外す前の表と, 残った表
    """
    frame = amount_rows()
    frame.loc[frame["x"] < 8, "y"] += hard
    whole, rest = root / "whole.csv", root / "rest.csv"
    frame.to_csv(whole, index=False)
    frame[frame["x"] >= 8].to_csv(rest, index=False)

    return whole, rest


def asked_line(line: Optional[float]) -> dict[str, Any]:
    """
    「使ってよいか」の問いに, 使ってよい線を書く関数

    Parameters
    ----------
    line: Optional[float]
        線 (無ければ None)

    Returns
    ----------
    question: dict[str, Any]
        問い
    """
    question = dict(USABLE) if line is None else {**USABLE, "line": line}

    return question


def test_easier_rows_are_not_enough(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    難しい行を外すと前のモデルの値も良くなるとき, その分を差し引いても線に
    届くときだけ「使ってよい」と答え, 測った値は変えないことを確かめる関数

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
    whole, rest = split_rows(tmp_path, 10.0)
    old = add_amount(client, tmp_path, "前", 0.5)
    new = add_amount(client, tmp_path, "後")
    given = {"other_bundle": old, "left_out": 8,
             "whole_data": {"source": str(whole)}}

    def ask(line: float, **more: Any) -> dict[str, Any]:
        return post(client, new, evaluation_of(rest),
                    question=asked_line(line), **{**given, **more})

    # 前のモデルの誤差の平均は, 全ての行と残った行で違う
    frame = pd.read_csv(whole)
    errors = (frame["x"] + 0.5 - frame["y"]).abs()
    before, after = errors.mean(), errors[frame["x"] >= 8].mean()
    assert before - after > 1.5
    near = ask(2.0)
    assert near["left_out_effect"] == {
        "count": 8, "used": "line", "gap": None, "metrics": [{
            "name": "mae", "better": "lower",
            "whole": pytest.approx(before), "rest": pytest.approx(after),
            "eased": pytest.approx(before - after),
        }]
    }
    assert near["whole"]["measurement"]["metrics"][0]["count"] == 40
    assert near["answer"]["level"] == "unclear"
    assert near["answer"]["reasons"] == [REACHED, EASIER_ROWS]
    assert "条件" in near["answer"]["label"]

    # 差し引いても届く線なら, そのまま使ってよい
    far = ask(4.0)
    assert (far["answer"]["level"], far["answer"]["reasons"]) == (
        "good", [REACHED]
    )
    # 測った値と, 前のモデルとの差は, 残った行のまま
    main = near["measurement"]["metrics"][0]
    assert main["value"] == pytest.approx(
        (frame["x"] - frame["y"]).abs()[frame["x"] >= 8].mean()
    )
    plain = post(client, new, evaluation_of(rest), question=asked_line(2.0),
                 other_bundle=old)
    assert plain["measurement"] == near["measurement"]
    assert plain["gap"] == near["gap"] == far["gap"]
    # 外した行が無ければ, 偏りは調べない
    assert plain["left_out_effect"] is None and plain["whole"] is None
    assert plain["answer"]["level"] == "good"

    # 届いていない線の答えは変えない
    assert ask(0.1)["answer"]["level"] == "bad"
    # 「どれにするか」は同じ行の差で決めるので, 響かない
    chosen = [post(client, new, evaluation_of(rest), question=CHOOSE, **more)
              for more in ({"other_bundle": old}, given)]
    assert chosen[0]["answer"] == chosen[1]["answer"] is not None

    # 番号からも, 同じ偏りと答えになる
    response = client.post("/api/measurements/answer", json={
        "question": asked_line(2.0), "left_out": 8,
        "measurement": near["measurement"]["id"],
        "simple": near["simple"]["candidates"],
        "other": near["other"]["measurement"]["id"],
        "whole": near["whole"]["measurement"]["id"],
    })
    assert response.status_code == 200, response.text
    assert response.json() == {**near, "current": None, "whole_current": None}


def test_harder_rows_do_not_help(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    やさしい行を外して前のモデルの値が悪くなっても, 良いほうへは動かさない
    ことを確かめる関数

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
    whole, rest = split_rows(tmp_path, 0.0)
    frame = pd.read_csv(whole)
    frame.loc[frame["x"] < 8, "y"] = frame["x"]
    frame.to_csv(whole, index=False)
    old = add_amount(client, tmp_path, "前")
    new = add_amount(client, tmp_path, "後", 0.1)
    for line, level in ((1.0, "good"), (0.5, "bad")):
        view = post(client, new, evaluation_of(rest),
                    question=asked_line(line), other_bundle=old, left_out=8,
                    whole_data={"source": str(whole)})
        found = view["left_out_effect"]["metrics"][0]
        assert found["rest"] > found["whole"] and found["eased"] == 0
        assert view["answer"]["level"] == level


def test_guard_is_checked_with_care(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    しきい値も, 残った行で良くなった分を差し引いて確かめることを確かめる関数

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
    # 正解を直して外した 12 行は, 前のモデルが全て外す
    frame = class_rows(120)
    frame["label"] = ["yes" if x >= 60 else "no" for x in frame["x"]]
    kept = frame["x"] % 10 != 0
    frame.loc[~kept, "label"] = frame["label"].map({"yes": "no", "no": "yes"})
    whole, rest = tmp_path / "whole.csv", tmp_path / "rest.csv"
    frame.to_csv(whole, index=False)
    frame[kept].to_csv(rest, index=False)
    old = add_class(client, tmp_path, "前", 59.5)
    new = add_class(client, tmp_path, "後", 59.5)

    def ask(line: Optional[float], guard: float, **more: Any) -> Any:
        evaluation = evaluation_of(rest, "accuracy", "higher", [
            {"name": "recall", "better": "higher", "line": guard}
        ])
        view = post(client, new, evaluation, question=asked_line(line),
                    positive="yes", other_bundle=old, left_out=12, **more)

        return view

    given = {"whole_data": {"source": str(whole)}}
    view = ask(0.8, 0.8, **given)
    metrics = view["left_out_effect"]["metrics"]
    assert [one["whole"] for one in metrics] == pytest.approx([0.9, 0.9])
    assert [one["eased"] for one in metrics] == pytest.approx([0.1, 0.1])
    assert view["answer"]["level"] == "good"
    for line, guard in ((0.8, 0.9), (0.9, 0.8)):
        answer = ask(line, guard, **given)["answer"]
        assert answer["level"] == "unclear"
        assert answer["reasons"][-1] == EASIER_ROWS


@pytest.mark.parametrize(("flipped", "eased", "guard", "level"), [
    # 外したのが, 当たりでないのに当たりと答えた行なら, 見つけた割合は変わら
    # ない. 主な項目が良くなった分を, しきい値に流用しない
    ("yes", 0.0, 0.9, "good"),
    # 外したのが見逃した行なら, 見つけた割合のほうが大きく良くなる
    ("no", 1 / 6, 0.85, "unclear"), ("no", 1 / 6, 0.75, "good"),
])
def test_guard_uses_its_own_share(
    client: TestClient, tmp_path: Path,  # noqa: F811
    flipped: str, eased: float, guard: float, level: str
) -> None:
    """
    しきい値は, 主な項目ではなく, その守る項目が残った行で良くなった分だけ厳しく
    することを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    flipped: str
        外す 12 行に, 前のモデルが付けた (違っている) 答え
    eased: float
        見つけた割合が, 残った行で良くなった分
    guard: float
        しきい値
    level: str
        答え

    Returns
    ----------
    None
    """
    frame = class_rows(120)
    frame["label"] = ["yes" if x >= 60 else "no" for x in frame["x"]]
    gone = frame[frame["label"] == flipped].index[::5]
    frame.loc[gone, "label"] = "no" if flipped == "yes" else "yes"
    whole, rest = tmp_path / "whole.csv", tmp_path / "rest.csv"
    frame.to_csv(whole, index=False)
    frame.drop(index=gone).to_csv(rest, index=False)
    old = add_class(client, tmp_path, "前", 59.5)
    new = add_class(client, tmp_path, "後", 59.5)
    view = post(
        client, new, evaluation_of(rest, "accuracy", "higher", [
            {"name": "recall", "better": "higher", "line": guard}
        ]), question=asked_line(0.8), positive="yes", other_bundle=old,
        left_out=len(gone), whole_data={"source": str(whole)}
    )
    metrics = view["left_out_effect"]["metrics"]
    assert [one["eased"] for one in metrics] == pytest.approx([0.1, eased])
    assert view["answer"]["level"] == level


def test_effect_that_cannot_be_checked(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    行を外したのに, 前のモデルを渡されないか測れなくて偏りが分からなければ,
    線に届いたとは言い切らないことを確かめる関数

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
    whole, rest = split_rows(tmp_path, 10.0)
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    old = add_amount(client, tmp_path, "前", 0.5)
    new = add_amount(client, tmp_path, "後", problem=problem)
    broken = add_class(client, tmp_path)
    data = {"whole_data": {"source": str(whole)}}
    lost = {"whole_data": {"source": str(tmp_path / "無い.csv")}}

    def ask(line: Optional[float], **more: Any) -> dict[str, Any]:
        view = post(client, new, evaluation_of(rest),
                    question=asked_line(line), left_out=8, **more)

        return view

    for given in ({"other_bundle": broken, **data},
                  {"other_bundle": old, **lost}, {"other_bundle": old},
                  {}, data):
        for line, used, reasons in (
            (2.0, "line", [REACHED, UNCHECKED_ROWS]),
            # 今のやり方との差だけで決めるときも同じ
            (None, "current", [BEATS_CURRENT, UNCHECKED_GAP]),
        ):
            view = ask(line, **given)
            unknown = {"count": 8, "metrics": None, "gap": None, "used": used}
            assert view["left_out_effect"] == unknown
            assert view["answer"]["level"] == "unclear"
            assert view["answer"]["reasons"] == reasons
            # 番号からも同じ
            numbers = {
                name: view[name]["measurement"]["id"]
                for name in ("current", "other", "whole", "whole_current")
                if view[name] and view[name]["measurement"]
            }
            response = client.post("/api/measurements/answer", json={
                "question": asked_line(line), "left_out": 8, **numbers,
                "measurement": view["measurement"]["id"],
                "simple": view["simple"]["candidates"],
            })
            assert response.json()["answer"] == view["answer"]
            assert response.json()["left_out_effect"] == unknown
    assert ask(2.0, other_bundle=old, **lost)["whole"]["reason"]


@pytest.mark.parametrize("line", [2.0, None])
def test_wrong_whole_is_not_trusted(
    client: TestClient, tmp_path: Path, line: Optional[float]  # noqa: F811
) -> None:
    """
    外す前の結果の行の数が, 残った行と外した行を合わせた数と違えば, 偏りが
    無いとはみなさず, 線に届いたとは言い切らないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    line: Optional[float]
        使ってよい線 (無ければ今のやり方との差で決める)

    Returns
    ----------
    None
    """
    whole, rest = split_rows(tmp_path, 0.0)
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    old = add_amount(client, tmp_path, "前", 0.5)
    new = add_amount(client, tmp_path, "後", problem=problem)
    every = {"source": str(whole)}

    def ask(**more: Any) -> dict[str, Any]:
        return post(client, new, evaluation_of(rest),
                    question=asked_line(line), **more)

    right = ask(other_bundle=old, left_out=8, whole_data=every)
    assert right["left_out_effect"]["metrics"] is not None
    assert right["answer"]["level"] == "good"
    # 行を外していなければ, 外す前の表も同じ行なので, 今までどおり答える
    same = ask(other_bundle=old, whole_data={"source": str(rest)})
    assert same["left_out_effect"] is None
    assert same["answer"] == right["answer"] == ask()["answer"]

    # 外した後の表を渡すか, 外した行の数を渡さないか, 数を間違える
    wrong = [
        ask(other_bundle=old, left_out=8, whole_data={"source": str(rest)}),
        ask(other_bundle=old, whole_data=every), ask(whole_data=every),
        ask(other_bundle=old, left_out=7, whole_data=every),
    ]
    # 外した後の行で測った結果の番号を, 外す前の結果として渡す
    numbers = {name: right[name]["measurement"]["id"]
               for name in ("current", "other")}
    for told in ({"whole": numbers["other"]},
                 {"whole": numbers["other"],
                  "whole_current": numbers["current"]}):
        response = client.post("/api/measurements/answer", json={
            "question": asked_line(line), "left_out": 8, **numbers, **told,
            "measurement": right["measurement"]["id"],
            "simple": right["simple"]["candidates"],
        })
        wrong.append(response.json())
    for view in wrong:
        assert view["left_out_effect"]["metrics"] is None
        assert view["answer"]["level"] == "unclear"
        assert view["answer"]["reasons"][-1] == (
            UNCHECKED_GAP if line is None else UNCHECKED_ROWS
        )


def current_rows(root: Path, near: float) -> tuple[Path, Path]:
    """
    今のやり方 (guess の列) の誤差が, 外す 8 行だけ near になる評価の表と,
    その 8 行を外した表を書く関数

    Parameters
    ----------
    root: Path
        作業のディレクトリ
    near: float
        外す行での, 今のやり方の誤差 (残る行では 3)

    Returns
    ----------
    places: tuple[Path, Path]
        外す前の表と, 残った表
    """
    frame = amount_rows()
    frame["y"] = frame["x"]
    frame["guess"] = frame["y"] + 3.0
    frame.loc[frame["x"] < 8, "guess"] = frame["y"] + near
    # (差の幅が 0 にならないように, 少しずらす)
    frame["guess"] += [0.1 * (place % 3) for place in range(len(frame))]
    whole, rest = root / "whole.csv", root / "rest.csv"
    frame.to_csv(whole, index=False)
    frame[frame["x"] >= 8].to_csv(rest, index=False)

    return whole, rest


@pytest.mark.parametrize(("near", "error", "level"), [
    # 外した行では今のやり方が当たるので, 残った行の差は 0.56 だけ良く出る.
    # 新しいモデルの差は, 1.0 なら引いても残り, 0.4 なら残らない
    (0.2, 2.1, "good"), (0.2, 2.7, "unclear"),
    # 外した行のほうが差が良く出ていたなら, 動かさない
    (30.0, 2.7, "good"),
])
def test_gap_with_the_current_way_is_checked_with_care(
    client: TestClient, tmp_path: Path,  # noqa: F811
    near: float, error: float, level: str
) -> None:
    """
    線が無く, 今のやり方との差だけで決めるときは, 前のモデルと今のやり方の差が
    残った行で良くなった分だけ厳しく見ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    near: float
        外す行での, 今のやり方の誤差
    error: float
        新しいモデルの誤差
    level: str
        答え

    Returns
    ----------
    None
    """
    whole, rest = current_rows(tmp_path, near)
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    old = add_amount(client, tmp_path, "前", 2.0)
    new = add_amount(client, tmp_path, "後", error, problem=problem)
    view = post(client, new, evaluation_of(rest), question=asked_line(None),
                other_bundle=old, left_out=8,
                whole_data={"source": str(whole)})
    frame = pd.read_csv(whole)
    wrong = (frame["guess"] - frame["y"]).abs()
    gaps = [2.0 - wrong.mean(), 2.0 - wrong[frame["x"] >= 8].mean()]
    eased = max(gaps[0] - gaps[1], 0)
    effect = view["left_out_effect"]
    assert effect["gap"] == {
        "whole": pytest.approx(gaps[0]), "rest": pytest.approx(gaps[1]),
        "eased": pytest.approx(eased),
    }
    assert effect["used"] == "current" and (eased > 0) == (near < 3)
    # 前のモデルの値そのものは, どの行でも同じ
    assert effect["metrics"][0]["eased"] == 0
    assert view["answer"]["level"] == level
    assert view["answer"]["reasons"] == [
        BEATS_CURRENT, *([EASIER_GAP] if level == "unclear" else [])
    ]
    assert view["whole_current"]["measurement"]["metrics"][0]["count"] == 40

    # 線があれば, 差の偏りは使わない
    asked = {
        "measurement": view["measurement"]["id"], "left_out": 8,
        "current": view["current"]["measurement"]["id"],
        "simple": view["simple"]["candidates"],
        "other": view["other"]["measurement"]["id"],
        "whole": view["whole"]["measurement"]["id"],
        "whole_current": view["whole_current"]["measurement"]["id"],
    }
    for line, expected, used in (
        (None, view["answer"]["level"], "current"), (2.9, "good", "line"),
    ):
        response = client.post("/api/measurements/answer",
                               json={"question": asked_line(line), **asked})
        assert response.json()["answer"]["level"] == expected
        assert response.json()["left_out_effect"] == {**effect, "used": used}

    # 今のやり方を外す前の行で測った結果が無いか, 別の行で測ったものなら, 言い
    # 切らない
    for lost in (None, asked["current"]):
        response = client.post("/api/measurements/answer", json={
            "question": asked_line(None), **asked, "whole_current": lost
        })
        found = response.json()
        assert found["left_out_effect"]["gap"] is None
        assert found["answer"]["reasons"] == [BEATS_CURRENT, UNCHECKED_GAP]


@pytest.mark.parametrize(("every", "level"), [
    # 残った行の差は, 今のやり方が 2 行に 1 つ間違うなら 0.5, 9 行に 1 つなら
    # 0.11. 外した行では今のやり方だけが当たるので, どちらも偏りがある
    (2, "good"), (9, "unclear"),
])
def test_gap_where_higher_is_better(
    client: TestClient, tmp_path: Path,  # noqa: F811
    every: int, level: str
) -> None:
    """
    大きいほど良い項目でも, 今のやり方との差を, 残った行で良くなった分だけ厳しく
    見ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    every: int
        残る行で, 今のやり方が何行に 1 つ間違うか
    level: str
        答え

    Returns
    ----------
    None
    """
    frame = class_rows(120)
    truth = frame["x"] >= 60
    kept = frame["x"] % 10 != 0
    # 外す 12 行は, 前のモデルが全て間違え, 今のやり方が全て当たる
    actual = truth ^ ~kept
    place = kept.cumsum()
    said = actual ^ (kept & (place % every == 0))
    frame["label"] = actual.map({True: "yes", False: "no"})
    frame["called"] = said.map({True: "yes", False: "no"})
    whole, rest = tmp_path / "whole.csv", tmp_path / "rest.csv"
    frame.to_csv(whole, index=False)
    frame[kept].to_csv(rest, index=False)
    problem = class_problem(tmp_path, {"type": "column", "column": "called"})
    old = add_class(client, tmp_path, "前", 59.5)
    new = add_class(client, tmp_path, "後", 59.5, problem=problem)
    view = post(
        client, new, evaluation_of(rest, "accuracy", "higher"),
        question=asked_line(None), other_bundle=old, left_out=12,
        whole_data={"source": str(whole)}
    )
    missed = (said != actual)
    gaps = [0.9 - (1 - missed.mean()), missed[kept].mean()]
    assert view["left_out_effect"]["gap"] == {
        "whole": pytest.approx(gaps[0]), "rest": pytest.approx(gaps[1]),
        "eased": pytest.approx(gaps[1] - gaps[0]),
    }
    assert view["answer"]["level"] == level
    assert view["answer"]["reasons"] == [
        BEATS_CURRENT, *([EASIER_GAP] if level == "unclear" else [])
    ]


def test_simple_way_stays_unclear(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    線も今のやり方も無く, 簡単なやり方と比べるときは, 偏りが無くても「条件付き」
    までなので, 偏りで答えが変わらないことを確かめる関数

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
    whole, rest = split_rows(tmp_path, 10.0)
    old = add_amount(client, tmp_path, "前", 0.5)
    new = add_amount(client, tmp_path, "後")
    views = [
        post(client, new, evaluation_of(rest), question=asked_line(None),
             other_bundle=old, **more)
        for more in ({}, {"left_out": 8,
                          "whole_data": {"source": str(whole)}})
    ]
    assert views[0]["answer"] == views[1]["answer"]
    assert views[1]["answer"]["level"] == "unclear"
    assert views[1]["left_out_effect"]["used"] is None


def test_learned_rows_are_looked_at(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    評価の表を書き直していなくても, モデルが学習に使った行を外して測ったら,
    同じように残った行の偏りを見ることを確かめる関数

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
    new = add_amount(client, tmp_path, "後")
    learned = pd.read_csv(tmp_path / "後" / "train.csv")
    csv = tmp_path / "rows.csv"
    pd.concat([amount_rows(), learned]).to_csv(csv, index=False)

    # 前のモデルは, x を学習のときの範囲に収めるので, その行を大きく外す
    train = amount_rows()
    train[["x", "y"]] += 0.25
    old = add_model(client, tmp_path, "前", train, {
        "target": "y", "task": "regression", "steps": [
            {"op": "drop_columns", "columns": ["day", "member", "guess"]},
            {"op": "clip", "columns": ["x"]},
        ],
    }, [[1.0]], [0.0])
    view = post(client, new, evaluation_of(csv), question=asked_line(2.0),
                other_bundle=old)
    effect = view["left_out_effect"]
    assert effect["count"] == len(learned)
    assert effect["metrics"][0]["eased"] > 100
    assert view["answer"]["reasons"][-1] == EASIER_ROWS
    # 前のモデルを渡しても測れなければ, 言い切らない. 渡さなければ調べない
    for given, reasons in (
        ({"other_bundle": add_class(client, tmp_path)},
         [REACHED, UNCHECKED_ROWS]), ({}, [REACHED]),
    ):
        view = post(client, new, evaluation_of(csv), question=asked_line(2.0),
                    **given)
        assert (view["left_out_effect"] is None) == (not given)
        assert view["answer"]["reasons"] == reasons

    # 今のやり方との差だけで決めるときも, 使っていない行だけの差と比べる.
    # 学習に使った行では, 今のやり方はほとんど当たる
    learned["guess"] = learned["y"] + 1.0
    pd.concat([amount_rows(), learned]).to_csv(csv, index=False)
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    new = add_model(client, tmp_path, "今", learned, {
        "target": "y", "task": "regression",
        "steps": [{"op": "drop_columns",
                   "columns": ["day", "member", "guess"]}],
    }, [[1.0]], [0.0], problem=problem)
    view = post(client, new, evaluation_of(csv), question=asked_line(None),
                other_bundle=old)
    assert view["left_out_effect"]["count"] == len(learned)
    gap = view["left_out_effect"]["gap"]
    assert gap["whole"] > 0 > gap["rest"] and gap["eased"] > 100
    assert view["answer"]["reasons"] == [BEATS_CURRENT, EASIER_GAP]


def test_other_settings_cannot_be_compared(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    外す前の結果の番号が, 違う測り方で測ったものなら, 偏りが分からないものと
    して扱うことを確かめる関数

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
    whole, rest = split_rows(tmp_path, 10.0)
    old = add_amount(client, tmp_path, "前", 0.5)
    new = add_amount(client, tmp_path, "後")
    view = post(client, new, evaluation_of(rest), other_bundle=old,
                left_out=8, whole_data={"source": str(whole)})
    guards = [{"name": "rmse", "better": "lower", "line": 9.0}]
    others = [
        post(client, old, evaluation_of(whole, guards=guards)),
        post(client, old, evaluation_of(whole), id_column="day"),
    ]
    for whole_id, known in (
        (view["whole"]["measurement"]["id"], True),
        *((other["measurement"]["id"], False) for other in others),
    ):
        response = client.post("/api/measurements/answer", json={
            "question": asked_line(4.0), "left_out": 8, "whole": whole_id,
            "measurement": view["measurement"]["id"],
            "simple": view["simple"]["candidates"],
            "other": view["other"]["measurement"]["id"],
        })
        found = response.json()
        assert (found["left_out_effect"]["metrics"] is not None) == known
        assert found["answer"]["level"] == ("good" if known else "unclear")


@pytest.mark.parametrize(("stale", "level"), [
    ((), "good"), (("whole",), "unclear"), (("whole_current",), "unclear"),
    (("other",), "unclear"), (("current",), None), (("measurement",), None),
    # 全てが同じ頃の結果なら, 今までどおり比べる
    (("measurement", "current", "simple", "other", "whole", "whole_current"),
     "good"),
], ids=["新しい結果だけ", "外す前の前のモデル", "外す前の今のやり方",
        "前のモデル", "今のやり方", "モデル", "前の結果だけ"])
def test_results_of_old_counting_are_not_mixed(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, stale: tuple[str, ...],
    level: Optional[str]
) -> None:
    """
    数え方を直す前と後に測った結果を番号で渡されても, 混ぜて偏りを求めず,
    「使ってよい」と答えないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        その頃のバージョンへの置き換え
    stale: tuple[str, ...]
        直す前に測った結果を渡す項目
    level: Optional[str]
        答え (答えられなければ None)

    Returns
    ----------
    None
    """
    whole, rest = split_rows(tmp_path, 10.0)
    for path in (whole, rest):
        frame = pd.read_csv(path)
        frame.assign(guess=frame["x"] + 3).to_csv(path, index=False)
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    other = add_amount(client, tmp_path, "前", 0.5)
    bundle = add_amount(client, tmp_path, "後", problem=problem)

    def numbers() -> dict[str, Any]:
        view = post(client, bundle, evaluation_of(rest), question=USABLE,
                    other_bundle=other, left_out=8,
                    whole_data={"source": str(whole)})
        found = {name: view[name]["measurement"]["id"]
                 for name in ("current", "other", "whole", "whole_current")}

        return {**found, "measurement": view["measurement"]["id"],
                "simple": view["simple"]["candidates"]}

    with monkeypatch.context() as patch:
        patch.setattr(measure_module, "COUNTING_VERSION", 1)
        before = numbers()
    after = numbers()
    assert all(before[name] != after[name] for name in after)
    response = client.post("/api/measurements/answer", json={
        "question": USABLE, "left_out": 8, **after,
        **{name: before[name] for name in stale}
    })
    assert response.status_code == 200, response.text
    view = response.json()
    if level is None:
        assert view["answer"] is None
        assert view["answer_reason"] == OLD_COUNTING
        return
    assert view["answer"]["level"] == level
    effect = view["left_out_effect"]
    if level == "good":
        assert effect["gap"]["eased"] > 0
        return
    assert view["answer"]["reasons"][-1] == UNCHECKED_GAP
    assert effect["gap"] is None
    assert (effect["metrics"] is None) == (stale != ("whole_current",))
    assert view["gap_reason"] == (
        OLD_COUNTING if stale == ("other",) else None
    )


def test_bad_left_out_values_are_refused(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    外す前のデータの形が違うか, 外した行の数が負なら, 測る前に断ることを確か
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
    _, rest = split_rows(tmp_path, 10.0)
    new = add_amount(client, tmp_path)
    for more, status in (({"whole_data": {}}, 400), ({"left_out": -1}, 422)):
        response = client.post(f"/api/bundles/{new}/measure", json={
            "evaluation": evaluation_of(rest), **more
        })
        assert response.status_code == status
