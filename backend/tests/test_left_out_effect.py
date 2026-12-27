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
    class_rows,
    evaluation_of,
    post,
)

from ml_provide.measure import EASIER_ROWS, UNCHECKED_ROWS

REACHED = "使ってよい線に届いています。"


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
    assert near["left_out_effect"] == {"count": 8, "lined": True, "metrics": [{
        "name": "mae", "better": "lower", "whole": pytest.approx(before),
        "rest": pytest.approx(after), "eased": pytest.approx(before - after),
    }]}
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
    assert response.json() == {**near, "current": None}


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
    守る線も, 残った行で良くなった分を差し引いて確かめることを確かめる関数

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


def test_effect_that_cannot_be_checked(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    行を外したのに, 前のモデルを測れなくて偏りが分からなければ, 線に届いた
    とは言い切らないことを確かめる関数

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
                  {"other_bundle": old, **lost}, {"other_bundle": old}):
        view = ask(2.0, **given)
        assert view["left_out_effect"] == {
            "count": 8, "metrics": None, "lined": True
        }
        assert view["answer"]["level"] == "unclear"
        assert view["answer"]["reasons"][-1] == UNCHECKED_ROWS
        # 線が無ければ, 今のやり方と同じ行で比べた差で決めるので, 響かない
        view = ask(None, **given)
        assert view["answer"]["level"] == "good"
        assert view["left_out_effect"]["lined"] is False
    assert ask(2.0, other_bundle=old, **lost)["whole"]["reason"]

    # 比べる相手を渡さなければ, 今までどおり答える
    view = ask(2.0)
    assert view["left_out_effect"] is None
    assert view["answer"]["level"] == "good"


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
            "other": view["other"]["measurement"]["id"],
        })
        found = response.json()
        assert (found["left_out_effect"]["metrics"] is not None) == known
        assert found["answer"]["level"] == ("good" if known else "unclear")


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
