"""
問題の設定の損得で決めた答えで, 分類のモデルを測るテスト
"""

import json
from pathlib import Path
from typing import Any, Optional

import ml_quest
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest import example_problem
from test_api import client  # noqa: F401
from test_measure_rivals import (
    add_encoded,
    answered,
    numbers_of,
    shop_rows,
    weights_file,
)
from test_measurements import (
    CHOOSE,
    CREATED,
    USABLE,
    add_class,
    evaluation_of,
    kept_in,
    post,
    refused,
)
from test_progress import save

from ml_provide import measure as measure_module

# 新しい問題と前の問題の識別子
NEW = "aaaaaaaaaaaa"
OLD = "bbbbbbbbbbbb"

# 電話をかける損得 (確率が 1000 / (24000 × 0.3) = 約 0.139 より大きければ得) と,
# 見逃しと空振りの損 (確率が 0.25 以上なら回す)
CALL = {"type": "select", "value": 24000, "cost": 1000, "effect": 0.3}
TURN = {"type": "triage", "miss_cost": 300, "false_alarm_cost": 100}

# 確率ごとの行の数と, そのうち解約した人の数. どの確率も 0.5 に届かない
ROWS = 40
LEFT = {0.05: 2, 0.1: 4, 0.2: 8, 0.3: 12, 0.4: 16}


def leaving_rows() -> pd.DataFrame:
    """
    解約する人が少なく, 確率が 0.5 を超える人のいない評価の表を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    frame: pd.DataFrame
        x (境を 0 にしたモデルが LEFT の確率を答える入力), called (今のやり方
        で連絡したか), worth (1 人の価値), label (正解)
    """
    chance = np.repeat(list(LEFT), ROWS)
    place = np.tile(np.arange(ROWS), len(LEFT))
    left = np.repeat(list(LEFT.values()), ROWS)
    frame = pd.DataFrame({
        "x": np.log(chance / (1 - chance)),
        "called": np.where(place % 2 == 0, "済", "未"),
        "worth": np.where(place % 4 == 0, 60000.0, 6000.0),
        "label": np.where(place < left, "yes", "no"),
    })

    return frame


def chance_of(frame: pd.DataFrame, line: float) -> np.ndarray:
    """
    モデルが答える, 解約の確率を手計算する関数

    Parameters
    ----------
    frame: pd.DataFrame
        評価の表
    line: float
        モデルの答えの境

    Returns
    ----------
    chance: np.ndarray
        行ごとの確率
    """
    chance = 1 / (1 + np.exp(line - frame["x"].to_numpy()))

    return chance


def scores(acts: np.ndarray, frame: pd.DataFrame) -> dict[str, float]:
    """
    解約と答えた行から, 3 つの指標を手計算する関数

    Parameters
    ----------
    acts: np.ndarray
        解約と答えた行の目印
    frame: pd.DataFrame
        評価の表

    Returns
    ----------
    values: dict[str, float]
        accuracy, recall, precision
    """
    truth = (frame["label"] == "yes").to_numpy()
    values = {
        "accuracy": float((acts == truth).mean()),
        "recall": float(acts[truth].mean()),
        "precision": float(truth[acts].mean()),
    }

    return values


def values_of(view: dict[str, Any]) -> dict[str, Any]:
    """
    測った結果の, 指標の名前から値への対応を返す関数

    Parameters
    ----------
    view: dict[str, Any]
        測った結果

    Returns
    ----------
    values: dict[str, Any]
        指標の名前から値
    """
    values = {entry["name"]: entry["value"] for entry in view["metrics"]}

    return values


def leaving_problem(
    tmp_path: Path, decision: dict[str, Any], name: str = NEW,
    positive: str = "yes"
) -> str:
    """
    引き止める人を選ぶ問題を保存する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    decision: dict[str, Any]
        意思決定
    name: str = NEW
        識別子
    positive: str = "yes"
        当たりのクラス

    Returns
    ----------
    name: str
        識別子
    """
    problem = example_problem("解約の引き止め")
    problem["ml"]["parts"][0]["target"]["column"] = "label"
    problem["ml"]["parts"][0]["positive"] = positive
    problem["information"] = {
        "columns": ["x", "called", "worth", "label"], "known": ["x"],
        "unknown": [],
    }
    for key, value in (
        ("action.current", {"type": "column", "column": "called"}),
        ("action.decision", decision),
    ):
        problem = ml_quest.answer(problem, key, value)
    save(tmp_path, name, {**problem, "created_at": CREATED})

    return name


def full_evaluation(csv: Path, metric: str = "recall") -> dict[str, Any]:
    """
    確率からしか測れない loss まで, 4 つの指標で測る評価を作る関数

    Parameters
    ----------
    csv: Path
        評価の表の場所
    metric: str = "recall"
        主な項目

    Returns
    ----------
    evaluation: dict[str, Any]
        評価
    """
    guards = [
        {"name": name, "better": "higher", "line": 0.01}
        for name in ("accuracy", "recall", "precision") if name != metric
    ]
    guards.append({"name": "loss", "better": "lower", "line": 100.0})
    evaluation = evaluation_of(csv, metric, "higher", guards)

    return evaluation


@pytest.fixture()
def rows(tmp_path: Path) -> tuple[pd.DataFrame, Path]:
    """
    評価の表と, 書き出した場所を返す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    made: tuple[pd.DataFrame, Path]
        表と CSV の場所
    """
    frame = leaving_rows()
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)

    return frame, csv


@pytest.mark.parametrize(("decision", "line", "inside"), [
    (CALL, 1000 / 7200, "「yes」の確率が 13.9% より大きい行です。"),
    (TURN, 0.25, "「yes」の確率が 25% 以上の行です。"),
])
def test_counts_rows_chosen_by_decision(
    client: TestClient, tmp_path: Path,  # noqa: F811
    rows: tuple[pd.DataFrame, Path], decision: dict[str, Any], line: float,
    inside: str
) -> None:
    """
    確率が 0.5 を超える人のいない表でも, 問題の損得で決めた人を当たりとして
    数え, 前のモデルも新しい問題の決め方で数えることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    rows: tuple[pd.DataFrame, Path]
        評価の表と場所
    decision: dict[str, Any]
        新しい問題の意思決定
    line: float
        当たりと答える確率の境
    inside: str
        数え方の文に入る, 境の文

    Returns
    ----------
    None
    """
    frame, csv = rows
    new = add_class(client, tmp_path, "後", 0.0,
                    problem=leaving_problem(tmp_path, decision))
    # 前の問題では, 誰にも電話しない損得だった
    old = add_class(client, tmp_path, "前", -0.5, problem=leaving_problem(
        tmp_path, {**CALL, "cost": 7000}, OLD
    ))
    view = post(client, new, full_evaluation(csv), other_bundle=old,
                question={**USABLE, "line": 0.7})
    chance = chance_of(frame, 0.0)
    assert not (chance > 0.5).any()
    truth = frame["label"] == "yes"
    for found, cut in ((view["measurement"], 0.0),
                       (view["other"]["measurement"], -0.5)):
        values = values_of(found)
        loss = values.pop("loss")
        answer = chance_of(frame, cut)
        assert values == pytest.approx(scores(answer > line, frame))
        assert values["recall"] > 0.6
        # 確率だけで決まる loss は, 決め方で変わらない
        assert loss == pytest.approx(
            -np.log(np.where(truth, answer, 1 - answer)).mean(), rel=1e-4
        )
        assert found["subject"]["reading"]["decision"]["positive"] == "yes"
        assert inside in found["notes"][0]

    # 今のやり方と簡単なやり方の答えは, 損得で決めていない
    for name, acts in (("current", frame["called"] == "済"),
                       ("simple", np.zeros(len(frame), dtype=bool))):
        item = view[name]["measurement"]
        assert values_of(item)["accuracy"] == pytest.approx(
            (acts == truth).mean()
        )
        assert item["notes"] == []
    assert view["gap"]["value"] == pytest.approx(
        view["gap"]["measurement"] - view["gap"]["other"]
    )
    assert view["answer"]["level"] != "bad"


def test_without_decision_counts_likelier_class(
    client: TestClient, tmp_path: Path,  # noqa: F811
    rows: tuple[pd.DataFrame, Path]
) -> None:
    """
    損得で決めない問題と, 効果を確率の差で書いた問題では, 確率の高い種類を
    答えとして数え, 測り方の設定にも決め方を足さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    rows: tuple[pd.DataFrame, Path]
        評価の表と場所

    Returns
    ----------
    None
    """
    _, csv = rows
    problem = leaving_problem(tmp_path, {"type": "none"})
    bundle = add_class(client, tmp_path, line=0.0, problem=problem)
    first = post(client, bundle, full_evaluation(csv), question=USABLE)
    assert values_of(first["measurement"])["recall"] == 0.0
    assert "decision" not in first["measurement"]["subject"]["reading"]
    assert first["measurement"]["notes"] == []
    for decision in (
        {**CALL, "effect_kind": "uplift", "effect_goal": "reduce"},
        {"type": "select", "value": 24000},
    ):
        leaving_problem(tmp_path, decision)
        again = post(client, bundle, full_evaluation(csv), question=USABLE)
        assert again["measurement"]["id"] == first["measurement"]["id"]


def test_changed_decision_is_measured_again(
    client: TestClient, tmp_path: Path,  # noqa: F811
    rows: tuple[pd.DataFrame, Path]
) -> None:
    """
    問題の損得を直すと測り直し, 戻すと前の結果を返し, 違う決め方の結果どうし
    は比べないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    rows: tuple[pd.DataFrame, Path]
        評価の表と場所

    Returns
    ----------
    None
    """
    frame, csv = rows
    evaluation = full_evaluation(csv)
    bundle = add_class(client, tmp_path, line=0.0,
                       problem=leaving_problem(tmp_path, CALL))
    first = post(client, bundle, evaluation, question=USABLE)
    leaving_problem(tmp_path, {**CALL, "cost": 2000})
    dear = post(client, bundle, evaluation, question=USABLE)
    assert dear["measurement"]["id"] != first["measurement"]["id"]
    assert values_of(dear["measurement"])["recall"] == pytest.approx(
        scores(chance_of(frame, 0.0) > 2000 / 7200, frame)["recall"]
    )
    leaving_problem(tmp_path, CALL)
    assert post(client, bundle, evaluation, question=USABLE) == first

    # 決め方を残さずに測った前の結果も, 同じ決め方とはみなさない
    path = kept_in(client) / f"{first['measurement']['id']}.json"
    content = json.loads(path.read_text(encoding="utf-8"))
    del content["subject"]["reading"]["decision"]
    older = "0" * 32
    path.with_name(f"{older}.json").write_text(json.dumps(content),
                                               encoding="utf-8")
    reason = measure_module.OTHER_SETTING.format(
        name="当たりと答える行の決め方"
    )
    for other in (dear["measurement"]["id"], older):
        found = answered(client, {
            **numbers_of(first), "question": CHOOSE, "other": other,
        })
        assert found["answer"] is None and found["answer_reason"] == reason
        assert found["gap"] is None and found["gap_reason"] == reason


@pytest.mark.parametrize(("limit", "text"), [
    ({"budget": 50}, "行動する件数の上限 50"),
    ({"budget_cost": 30000}, "費用の上限 30,000 円"),
    ({}, None),
])
def test_limit_is_told_and_not_counted(
    client: TestClient, tmp_path: Path,  # noqa: F811
    rows: tuple[pd.DataFrame, Path], limit: dict[str, Any],
    text: Optional[str]
) -> None:
    """
    件数と費用の上限は数え方に入れず, 入れていないことを答えの限界に書くこと
    を確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    rows: tuple[pd.DataFrame, Path]
        評価の表と場所
    limit: dict[str, Any]
        問題に書いた上限
    text: Optional[str]
        限界の文に入る文 (上限が無ければ None)

    Returns
    ----------
    None
    """
    frame, csv = rows
    bundle = add_class(client, tmp_path, line=0.0, problem=leaving_problem(
        tmp_path, {**CALL, **limit}
    ))
    view = post(client, bundle, full_evaluation(csv), question=USABLE)
    assert values_of(view["measurement"])["recall"] == pytest.approx(
        scores(chance_of(frame, 0.0) > 1000 / 7200, frame)["recall"]
    )
    note, = view["measurement"]["notes"]
    assert note == (
        "「yes」と答える行は、問題の設定の損得（当たり 1 件の価値 24,000 円、"
        "行動 1 件の費用 1,000 円、防げる割合 0.3）で決めて数えました。"
        "「yes」の確率が 13.9% より大きい行です。"
    )
    told = [item for item in view["answer"]["limits"] if "上限" in item]
    if text is None:
        assert told == []
    else:
        assert len(told) == 1 and f"上限（{text}）は" in told[0]


def test_same_rows_as_prediction(
    client: TestClient, tmp_path: Path,  # noqa: F811
    rows: tuple[pd.DataFrame, Path]
) -> None:
    """
    同じ表を推論したときに行動すると決まる人と, 評価で当たりと答えたことに
    する人が, 同じ数で同じだけ当たることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    rows: tuple[pd.DataFrame, Path]
        評価の表と場所

    Returns
    ----------
    None
    """
    _, csv = rows
    bundle = add_class(client, tmp_path, line=0.0,
                       problem=leaving_problem(tmp_path, CALL))
    response = client.post(f"/api/bundles/{bundle}/predict", json={
        "source": str(csv), "decision": {**CALL, "positive": "yes"},
    })
    assert response.status_code == 201, response.text
    acting = response.json()["decision"]["summary"]["acting"]
    view = post(client, bundle, full_evaluation(csv))["measurement"]
    content = json.loads((
        kept_in(client) / f"{view['id']}.json"
    ).read_text(encoding="utf-8"))
    shares = [item["values"]["precision"] for item in content["items"]]
    assert sum(under for _, under in shares) == acting == 120


def test_amounts_by_row(
    client: TestClient, tmp_path: Path,  # noqa: F811
    rows: tuple[pd.DataFrame, Path]
) -> None:
    """
    価値を列の名前で書いた問題では行ごとの損得で決め, 値の無い行は数えず,
    列の無いデータでは測らないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    rows: tuple[pd.DataFrame, Path]
        評価の表と場所

    Returns
    ----------
    None
    """
    frame, csv = rows
    frame.loc[:4, "worth"] = np.nan
    frame.to_csv(csv, index=False)
    bundle = add_class(client, tmp_path, line=0.0, problem=leaving_problem(
        tmp_path, {**CALL, "value": "worth"}
    ))
    found = post(client, bundle, full_evaluation(csv))["measurement"]
    kept = frame.iloc[5:]
    values = values_of(found)
    del values["loss"]
    assert values == pytest.approx(scores(
        (chance_of(kept, 0.0) * kept["worth"] * 0.3 > 1000).to_numpy(), kept
    ))
    assert found["left_out"]["failed"] == 5
    assert "当たり 1 件の価値は「worth」の列の値" in found["notes"][0]
    assert "確率が" not in found["notes"][0]

    lacking = tmp_path / "lacking.csv"
    frame.drop(columns="worth").to_csv(lacking, index=False)
    assert "損得に使う列（「worth」）が、評価のデータにありません" in refused(
        client, bundle, full_evaluation(lacking)
    )


def test_previous_model_with_more_classes(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    番号に変えて学習したモデルでもデータに書いてある名前で当たりを決め, 3 種類
    を答える前のモデルは同じ損得で決められないと言うことを確かめる関数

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
    shop_rows({"店舗": 30, "電話": 30}).to_csv(csv, index=False)
    problem = leaving_problem(tmp_path, CALL, positive="電話")
    # いつも番号の 0 (店舗) の確率が一番高いが, 電話の確率は 0.139 より大きい
    two = add_encoded(client, tmp_path, "2 種類", ["店舗", "電話"], problem)
    three = add_encoded(client, tmp_path, "3 種類",
                        ["オンライン", "店舗", "電話"])
    view = post(client, two, evaluation_of(csv, "recall", "higher"),
                question=USABLE, other_bundle=three)
    assert view["measurement"]["metrics"][0]["value"] == 1.0
    assert view["other"]["measurement"] is None
    assert (
        "種類は「オンライン」、「店舗」、「電話」なので、「電話」と答える行を同じ"
        "損得で決められません"
    ) in view["other"]["reason"]


def test_decision_of_bundle_without_problem(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    問題をつないでいなければ推論パッケージに書いてある損得で決め, 決め方の
    関わらない loss だけの評価には残さないことを確かめる関数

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
    shop_rows({"店舗": 30, "電話": 30}).to_csv(csv, index=False)
    bundle = add_encoded(client, tmp_path, "番号", ["店舗", "電話"])
    path = weights_file(client, bundle).parent / "inference.yaml"
    info = yaml.safe_load(path.read_text(encoding="utf-8"))
    info["decision"] = {**CALL, "positive": "1"}
    path.write_text(yaml.safe_dump(info, allow_unicode=True),
                    encoding="utf-8")
    found = post(client, bundle, evaluation_of(csv, "recall", "higher"))
    subject = found["measurement"]["subject"]
    assert subject["reading"]["decision"] == {**CALL, "positive": "電話"}
    assert found["measurement"]["metrics"][0]["value"] == 1.0
    assert "価値 24,000、" in found["measurement"]["notes"][0]
    found = post(client, bundle, evaluation_of(csv, "loss", "lower"))
    assert "decision" not in found["measurement"]["subject"]["reading"]
