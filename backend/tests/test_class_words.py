"""
クラスを番号に変えて学習したモデルの答えを, データに書いてある値で返すこと
のテスト
"""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import ml_inference
import ml_quest
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_inference.bundle import load_bundle
from ml_quest import example_problem
from test_api import client, linear_spec  # noqa: F401
from test_chains import COMMON, PROBLEM_ID, UMBRELLA, WEATHER
from test_measurements import ALL, CREATED, PROBLEM, add_model
from test_progress import save
from verdict_helpers import write_evaluation

from ml_provide import api as api_module
from ml_provide.class_words import (
    BEFORE,
    CODES,
    NAMES,
    class_words,
    codes_read,
    mixed_words,
    read_words,
    worded,
    worded_rivals,
)

# クラスを番号に変える手順
ENCODE = [{"op": "label_encode", "columns": ["y"]}]

# 番号と見分けられる名前と, 番号の 0 と 1 にも読める名前
WORDS = ("継続", "解約")
DIGITS = ("1", "2")

# 傘の段の, つなぎの列の前処理と重み
ONE_HOT = [{"op": "one_hot", "columns": ["sky"]}]
SCALE = [{"op": "standardize", "columns": ["sky"]}]
HOT = [[5.0, 0.0], [0.0, 5.0]]
SLOPE = [[-5.0], [5.0]]

# 評価の表 (相手は, 学習用のデータで一番多いクラスを常に返すモデル)
SCORES = {"rows": 40, "correct": 36, "trivial_correct": 20,
          "trivial_kind": "constant"}


def rows_of(names: tuple[Any, Any], start: float = 0.0) -> pd.DataFrame:
    """
    x が 1.5 より大きければ 2 つ目のクラスになる表を作る関数

    Parameters
    ----------
    names: tuple[Any, Any]
        クラスの値
    start: float = 0.0
        x の最初の値

    Returns
    ----------
    frame: pd.DataFrame
        x (入力) と y (正解) の 40 行. 10 行ごとに正解が逆になるので, 境目を
        当てるモデルの正解率は 0.9
    """
    x = np.linspace(0, 3, 40)
    above = x > 1.5
    above[::10] = ~above[::10]
    frame = pd.DataFrame({
        "x": x + start, "y": [names[int(item)] for item in above]
    })

    return frame


def add_kinds(
    api: TestClient, root: Path, name: str, train: pd.DataFrame,
    steps: list[dict[str, Any]], answer: Optional[str] = None,
    problem: Optional[str] = None
) -> str:
    """
    x が 1.5 より大きければ 2 つ目のクラスを答える推論パッケージを登録する
    関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        実験を置くディレクトリ
    name: str
        名前
    train: pd.DataFrame
        学習用の表
    steps: list[dict[str, Any]]
        前処理の手順
    answer: Optional[str] = None
        評価の表に書く, 相手が常に返すクラス (無ければ評価の表を書かない)
    problem: Optional[str] = None
        つなぐ問題の識別子

    Returns
    ----------
    bundle: str
        推論パッケージの id
    """
    table = None if answer is None else [{**SCORES, "trivial_answer": answer}]
    bundle = add_model(
        api, root, name, train,
        {"target": "y", "task": "classification", "steps": steps},
        [[-4.0], [4.0]], [6.0, -6.0], table, problem
    )

    return bundle


def predicted(
    api: TestClient, root: Path, bundle: str, frame: pd.DataFrame,
    **body: Any
) -> dict[str, Any]:
    """
    表を推論して, 返事を返す関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        表を書くディレクトリ
    bundle: str
        推論パッケージの id
    frame: pd.DataFrame
        推論する表
    body: Any
        推論の設定 (rules, decision)

    Returns
    ----------
    view: dict[str, Any]
        結果 (rows に全ての行を足したもの)
    """
    source = root / "given.csv"
    frame.to_csv(source, index=False)
    response = api.post(f"/api/bundles/{bundle}/predict",
                        json={"source": str(source), **body})
    assert response.status_code == 201, response.text
    view = response.json()
    view["rows"] = api.get(
        f"/api/results/{view['id']}/rows?limit=100"
    ).json()["rows"]

    return view


def told(view: dict[str, Any]) -> dict[str, Any]:
    """
    推論の画面が出す値だけを選ぶ関数

    Parameters
    ----------
    view: dict[str, Any]
        predicted の値

    Returns
    ----------
    told: dict[str, Any]
        行, クラス, 件数, 文, 答え合わせ, 行動, 要約
    """
    told = {key: view.get(key) for key in (
        "rows", "classes", "summary", "sentences", "check", "has_target",
        "decision", "brief", "verdict"
    )}

    return told


def triage(positive: str) -> dict[str, Any]:
    """
    当たりのクラスを決めた, 振り分けの設定を返す関数

    Parameters
    ----------
    positive: str
        当たりのクラス

    Returns
    ----------
    decision: dict[str, Any]
        意思決定
    """
    decision = {"type": "triage", "positive": positive, "miss_cost": 3,
                "false_alarm_cost": 1}

    return decision


@pytest.mark.parametrize("names", [WORDS, DIGITS], ids=["words", "digits"])
def test_answers_in_written_values(
    client: TestClient, tmp_path: Path,  # noqa: F811
    names: tuple[str, str]
) -> None:
    """
    番号に変えて学習したモデルの返事が, 元の値のまま学習したモデルと全て同じ
    になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    names: tuple[str, str]
        クラスの値

    Returns
    ----------
    None
    """
    train = rows_of(names, 0.01)
    plain = add_kinds(client, tmp_path, "そのまま", train, [], names[0])
    coded = add_kinds(client, tmp_path, "番号", train, ENCODE, "0")
    views = [
        predicted(client, tmp_path, bundle, rows_of(names),
                  decision=triage(names[1]))
        for bundle in (plain, coded)
    ]
    assert told(views[1]) == told(views[0])

    # 予測, 確率の列, 件数, 行動, 答え合わせ, 相手の全てが元の値
    view = views[1]
    assert view["check"]["value"] == pytest.approx(0.9)
    assert view["check"]["actions"]["caught"] == 18
    assert {row["prediction"] for row in view["rows"]} == set(names)
    assert f"p:{names[1]}" in view["rows"][0]
    assert f"常に「{names[0]}」を返すモデル" in str(view["brief"])

    # 書き出す表と, 後から決め直した結果も同じ
    files = [client.get(f"/api/results/{item['id']}/download").text
             for item in views]
    assert files[1] == files[0]
    assert names[1] in files[1].splitlines()[-1]
    for path, body in (
        ("conclude", {"rules": {"positive": names[1], "threshold": 0.2}}),
        ("decide", {"decision": {**triage(names[1]), "miss_cost": 9}}),
        ("decide-trial", {"decision": {**triage(names[1]), "miss_cost": 5}}),
        ("backtest", None), ("remeasure", {"write": False}),
        ("explain", None), ("rows/3/reason", None),
    ):
        found = []
        for item in views:
            answer = client.post(f"/api/results/{item['id']}/{path}",
                                 json=body)
            assert answer.status_code == 200, answer.text
            data = answer.json()
            found.append(told(data) if path in ("conclude", "decide") else {
                key: value for key, value in data.items()
                if key not in ("id", "created_at", "bundle", "bundle_id",
                               "source")
            })
        assert found[1] == found[0], path


@pytest.mark.parametrize("names", [WORDS, DIGITS], ids=["words", "digits"])
def test_coded_table_is_counted_by_codes(
    client: TestClient, tmp_path: Path,  # noqa: F811
    names: tuple[str, str]
) -> None:
    """
    番号で書いた表を渡すと, 番号で答えて正しく数えることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    names: tuple[str, str]
        クラスの値

    Returns
    ----------
    None
    """
    bundle = add_kinds(client, tmp_path, "番号", rows_of(names, 0.01),
                       ENCODE, "0")
    # 当たりのクラスは, 番号の表でもデータに書いてある値で選ぶ
    view = predicted(client, tmp_path, bundle, rows_of((0, 1)),
                     decision=triage(names[1]))
    assert {row["prediction"] for row in view["rows"]} == {"0", "1"}
    assert view["classes"] == ["0", "1"]
    assert view["check"]["value"] == pytest.approx(0.9)
    assert view["check"]["actions"]["caught"] == 18
    assert "常に「0」を返すモデル" in str(view["brief"])
    # 自分で付けた番号だったときに気付けるように, 番号の読み方を伝える
    read = (f"正解の列の 0 を「{names[0]}」、1 を「{names[1]}」として読みました。"
            "違う場合は、正解の列をクラスの名前で書いた表を渡してください。")
    assert view["brief"]["points"][-1] == read
    opened = client.get(f"/api/results/{view['id']}").json()
    assert opened["brief"]["points"][-1] == read

    # 知らない値に付いた番号 (-1) と空の行があっても, 番号の表
    frame = rows_of((0, 1))
    frame["y"] = frame["y"].astype(float)
    frame.loc[5:6, "y"] = [-1, np.nan]
    partly = predicted(client, tmp_path, bundle, frame)
    assert partly["classes"] == ["0", "1"]
    assert partly["check"]["rows"] == 39

    # 一覧でも, 結果ごとに予測と同じ書き方で相手の名前を出す
    # (判定は同じ実験で使い回すので, 後に読む結果でも直ることを 2 つで見る)
    words = [predicted(client, tmp_path, bundle, rows_of(names))["id"]
             for _ in range(2)]
    listed = {item["id"]: str(item["experiment_verdict"])
              for item in client.get("/api/results").json()}
    assert "常に「0」を返すモデル" in listed[view["id"]]
    for item in words:
        assert f"常に「{names[0]}」を返すモデル" in listed[item]

    # 番号で答えた結果の画面では, 番号から選ぶ
    again = client.post(f"/api/results/{view['id']}/decide",
                        json={"decision": triage("1")}).json()
    assert again["check"]["actions"] == view["check"]["actions"]
    assert again["brief"]["points"][-1] == read


@pytest.mark.parametrize("given", ["names", "none", "codes"])
@pytest.mark.parametrize(("names", "positive"), [
    (WORDS, "解約"), (DIGITS, "1"), (DIGITS, "2"),
], ids=["words", "first", "second"])
def test_linked_decision_acts_on_its_class(
    client: TestClient, tmp_path: Path,  # noqa: F811
    names: tuple[str, str], positive: str, given: str
) -> None:
    """
    つないだ問題の意思決定をそのまま使うと, どの書き方の表でも, 問題で答えた
    当たりのクラスの行に行動することを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    names: tuple[str, str]
        クラスの値
    positive: str
        問題で答えた当たりのクラス
    given: str
        渡す表の正解の列 (names は元の値, none は列が無い, codes は番号)

    Returns
    ----------
    None
    """
    problem = ml_quest.answer(
        example_problem("解約の引き止め"), "action.decision",
        {"type": "triage", "miss_cost": 3, "false_alarm_cost": 1}
    )
    part = problem["ml"]["parts"][0]
    part["target"]["column"] = "y"
    part["positive"] = positive
    problem["information"] = {"columns": ["x", "y"], "known": ["x"],
                              "unknown": []}
    save(tmp_path, PROBLEM, {**problem, "created_at": CREATED})
    bundle = add_kinds(client, tmp_path, "番号", rows_of(names, 0.01),
                       ENCODE, "0", PROBLEM)
    linked = client.get(f"/api/bundles/{bundle}/problem").json()["linked"]
    assert linked["issues"] == []
    assert linked["decision"]["positive"] == positive

    frame = rows_of((0, 1) if given == "codes" else names)
    view = predicted(
        client, tmp_path, bundle,
        frame.drop(columns=["y"]) if given == "none" else frame,
        decision=linked["decision"], rules=linked["conclusion"]
    )
    # 境目 (x が 1.5) の近くは損得で決まるので, 離れた行で見る
    far = [row for row in view["rows"] if abs(row["x"] - 1.5) > 0.5]
    assert [row["action"] for row in far] == [
        (row["x"] > 1.5) == (positive == names[1]) for row in far
    ]
    assert view["decision"]["decision"]["positive"] == (
        str(names.index(positive)) if given == "codes" else positive
    )


@pytest.mark.parametrize("given", ["names", "none", "codes"])
@pytest.mark.parametrize("names", [WORDS, DIGITS], ids=["words", "digits"])
def test_bundle_decision_acts_on_its_class(
    client: TestClient, tmp_path: Path,  # noqa: F811
    names: tuple[str, str], given: str
) -> None:
    """
    推論パッケージが番号のクラスで持つ既定の意思決定も, 元の値にそろえて同じ
    クラスの行に行動することを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    names: tuple[str, str]
        クラスの値
    given: str
        渡す表の正解の列 (names は元の値, none は列が無い, codes は番号)

    Returns
    ----------
    None
    """
    # ML-Quest の学習のスクリプトは, 意思決定を番号のクラスで書いて渡す
    paths = write_run(tmp_path / "project", rows_of(names, 0.01), {
        "target": "y", "steps": ENCODE,
    }, [[-4.0], [4.0]], [6.0, -6.0])
    place = Path(paths["weights"]) / "inference"
    ml_inference.make_bundle(place, name="既定", decision=triage("0"), **paths)
    added = client.post("/api/bundles", json={"path": str(place)})
    bundle = added.json()["id"]
    shown = client.get(f"/api/bundles/{bundle}").json()["description"]
    assert shown["decision"]["positive"] == names[0]

    frame = rows_of((0, 1) if given == "codes" else names)
    view = predicted(client, tmp_path, bundle,
                     frame.drop(columns=["y"]) if given == "none" else frame)
    far = [row for row in view["rows"] if abs(row["x"] - 1.5) > 0.5]
    assert [row["action"] for row in far] == [row["x"] < 1.5 for row in far]
    assert view["decision"]["decision"]["positive"] == (
        "0" if given == "codes" else names[0]
    )


@pytest.mark.parametrize("positive", ["解約", "1"], ids=["name", "code"])
def test_positive_is_read_as_written(
    client: TestClient, tmp_path: Path, positive: str  # noqa: F811
) -> None:
    """
    当たりのクラスを, 値で書いても番号で書いても同じに読むことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    positive: str
        当たりのクラスに書いた値

    Returns
    ----------
    None
    """
    bundle = add_kinds(client, tmp_path, "番号", rows_of(WORDS, 0.01),
                       ENCODE, "0")
    view = predicted(client, tmp_path, bundle, rows_of(WORDS),
                     decision=triage(positive),
                     rules={"positive": positive, "threshold": 0.3})
    assert view["decision"]["decision"]["positive"] == "解約"
    assert view["check"]["actions"]["caught"] == 18

    # 結果の画面で決め直すときも同じ
    place = f"/api/results/{view['id']}"
    again = client.post(f"{place}/decide",
                        json={"decision": triage(positive)})
    assert again.status_code == 200, again.text
    assert again.json()["check"]["actions"] == view["check"]["actions"]
    for path, body in (
        ("decide-trial", {"decision": triage(positive)}),
        ("conclude", {"rules": {"positive": positive, "threshold": 0.3}}),
    ):
        answer = client.post(f"{place}/{path}", json=body)
        assert answer.status_code == 200, answer.text


def test_linked_problem_speaks_written_values(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    推論パッケージの画面のクラスと, つないだ問題の当たりのクラスが, 元の値で
    そろうことを確かめる関数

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
    problem = example_problem("解約の引き止め")
    part = problem["ml"]["parts"][0]
    part["target"]["column"] = "y"
    part["positive"] = "2"
    problem["information"] = {"columns": ["x", "y"], "known": ["x"],
                              "unknown": []}
    save(tmp_path, PROBLEM, {**problem, "created_at": CREATED})
    bundle = add_kinds(client, tmp_path, "番号", rows_of(DIGITS, 0.01),
                       ENCODE, "0", PROBLEM)
    view = client.get(f"/api/bundles/{bundle}").json()
    assert view["description"]["classes"] == ["1", "2"]
    linked = client.get(f"/api/bundles/{bundle}/problem").json()["linked"]
    assert linked["decision"]["positive"] == "2"
    assert linked["issues"] == []

    # モデルを組み立てた後の画面と, 番号で答えた問題でも同じ
    predicted(client, tmp_path, bundle, rows_of(DIGITS))
    view = client.get(f"/api/bundles/{bundle}").json()
    assert view["description"]["classes"] == ["1", "2"]
    part["positive"] = "0"
    save(tmp_path, PROBLEM, {**problem, "created_at": CREATED})
    linked = client.get(f"/api/bundles/{bundle}/problem").json()["linked"]
    assert linked["decision"]["positive"] == "1"


@pytest.mark.parametrize(("train", "steps", "given", "reason", "following"), [
    # 値の 1 だけの表は, 番号の 1 とも読める
    (rows_of(DIGITS, 0.01), ENCODE, ("1", "1"),
     "値 (1) が、元の値なのか学習のときに付けた番号なのかを決められない",
     "元の値 (1、2) だけで書き、2 の行も入れた表を渡すと"),
    # 元の値と番号が混ざった表
    (rows_of(DIGITS, 0.01), ENCODE, ("0", "2"),
     "元の値なのか学習のときに付けた番号なのかを決められない",
     "元の値 (1、2) だけで書き、2 の行も入れた表を渡すと"),
    # 学習のデータに無い値
    (rows_of(WORDS, 0.01), ENCODE, ("yes", "no"),
     "値 (no、yes) が、学習のときのクラスのどれとも合わない",
     "クラスの名前 (継続、解約) で書いた表を渡すと"),
    # 1 から付けた自分の番号 (1 は番号でもあるが, 2 は番号に無い)
    (rows_of(WORDS, 0.01), ENCODE, ("1", "2"),
     "クラスの名前でも番号でもない値 (2) が入っている",
     "クラスの名前 (継続、解約) で書いた表を渡すと"),
    # 番号の表に, ほかの値が混ざった表
    (rows_of(DIGITS, 0.01), ENCODE, ("0", "不明"),
     "クラスの名前でも番号でもない値 (不明) が入っている",
     "クラスの名前 (1、2) で書いた表を渡すと"),
    # 学習のときに 2 つに分けた数
    (rows_of((100, 900), 0.01), [
        {"op": "condition", "column": "y", "compare": ">=", "value": 500,
         "positive": "高い", "negative": "安い"},
    ], (120, 800), "クラスへ直す前の値 (800、120) が入っている",
     "クラスの名前 (安い、高い) で書いた表を渡すと"),
    # 学習のときに表記をそろえた値
    (rows_of(("ＮＯ", "ＹＥＳ"), 0.01), [
        {"op": "normalize_text", "columns": ["y"], "lowercase": True},
    ], ("ＮＯ", "ＹＥＳ"), "クラスへ直す前の値 (ＹＥＳ、ＮＯ) が入っている",
     "クラスの名前 (no、yes) で書いた表を渡すと"),
], ids=["one", "mixed", "unknown", "own", "stray", "condition", "normalize"])
def test_unreadable_truth_is_not_compared(
    client: TestClient, tmp_path: Path,  # noqa: F811
    train: pd.DataFrame, steps: list[dict[str, Any]],
    given: tuple[Any, Any], reason: str, following: str
) -> None:
    """
    正解の列を予測と同じ書き方に読めないときは, 正解率を出さず, 理由と
    比べられるようにする方法を伝えることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    train: pd.DataFrame
        学習用の表
    steps: list[dict[str, Any]]
        前処理の手順
    given: tuple[Any, Any]
        渡す表のクラスの値
    reason: str
        理由の文の一部
    following: str
        次にすることの文の一部

    Returns
    ----------
    None
    """
    bundle = add_kinds(client, tmp_path, "書き換え", train, steps, "0")
    view = predicted(client, tmp_path, bundle, rows_of(given))
    assert view["check"] is None and view["has_target"] is False
    assert view["brief"]["verdict"] == "unknown"
    assert reason in view["brief"]["reason"]
    assert following in view["brief"]["next"]
    assert view["brief"]["points"] == [
        view["brief"]["reason"], view["brief"]["next"]
    ]
    assert len(view["rows"]) == 40

    # 後の操作でも数え直さない
    again = client.post(f"/api/results/{view['id']}/conclude",
                        json={"rules": {}}).json()
    assert again["check"] is None
    refused = client.post(f"/api/results/{view['id']}/remeasure",
                          json={"write": False})
    assert refused.status_code == 400
    assert reason in refused.json()["detail"]
    assert following in refused.json()["detail"]


@pytest.mark.parametrize("given", [("01", "02"), ("01", "01")],
                         ids=["both", "one"])
def test_zero_led_classes_read_as_numbers(
    client: TestClient, tmp_path: Path,  # noqa: F811
    given: tuple[str, str]
) -> None:
    """
    0 で始まるクラスが CSV で数として読まれたら, 書いてある文字で比べ, 前処理が
    列の型を変えていて元の文字が分からないモデルでは, 番号とは読まずに直し方を
    伝えることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    given: tuple[str, str]
        渡す表のクラスの値

    Returns
    ----------
    None
    """
    cast = {"op": "cast", "columns": ["y"], "to": "str"}
    known, bundle = (
        write_stage(
            client, tmp_path / name, rows_of(("01", "02"), 0.01),
            {"target": "y", "steps": steps}, [[-4.0], [4.0]], [6.0, -6.0]
        )
        for name, steps in (("zero", ENCODE), ("cast", [cast, *ENCODE]))
    )
    view = predicted(client, tmp_path, known, rows_of(given))
    assert view["has_target"] is True
    assert {row["y"] for row in view["rows"]} == set(given)

    view = predicted(client, tmp_path, bundle, rows_of(given))
    assert view["has_target"] is False
    assert "0 で始まるクラス (01、02) が数として読まれた" in (
        view["brief"]["reason"]
    )
    assert "Parquet の表を渡すか" in view["brief"]["next"]

    # 案内どおりの表なら数える
    source = tmp_path / "given.parquet"
    rows_of(given).to_parquet(source, index=False)
    view = client.post(f"/api/bundles/{bundle}/predict",
                       json={"source": str(source)}).json()
    assert view["has_target"] is True


def test_retraining_advice_names_the_step(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    表を書き直しても見分けられないクラスでは, 前処理のどこを直すかを伝える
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
    # 0 から 10 は文字の順に番号が付くので, 2 は元の値の 2 とも番号の 2 とも
    # 読める
    train = pd.DataFrame({"x": np.linspace(0, 3, 44), "y": [*range(11)] * 4})
    bundle = write_stage(client, tmp_path / "many", train, {
        "target": "y", "steps": ENCODE,
    }, [[0.0]] * 11, [0.0] * 11)
    view = predicted(client, tmp_path, bundle, train)
    assert "値 (0、1、2 など) が、元の値なのか" in view["brief"]["reason"]
    assert view["brief"]["next"].startswith(
        "前処理の「ラベルエンコード」の列から目的の列「y」を外し"
    )


@pytest.mark.parametrize(("train", "step", "given", "value"), [
    (rows_of((100, 900), 0.01),
     {"compare": "<", "value": 500, "positive": "a", "negative": "b"},
     ("a", "b"), 0.9),
    # 文字と比べる条件の 1 は, クラスの名前としてだけ読む
    (rows_of(WORDS, 0.01), {"compare": "==", "value": "解約"}, (1, 1), 0.5),
], ids=["names", "digits"])
def test_rewritten_truth_is_compared_by_class_names(
    client: TestClient, tmp_path: Path,  # noqa: F811
    train: pd.DataFrame, step: dict[str, Any], given: tuple[Any, Any],
    value: float
) -> None:
    """
    目的の列を条件で分けて学習したモデルに, 文の案内どおりクラスの名前で書いた
    表を渡すと, 正しく数えることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    train: pd.DataFrame
        学習用の表
    step: dict[str, Any]
        条件
    given: tuple[Any, Any]
        渡す表のクラスの値
    value: float
        正解率

    Returns
    ----------
    None
    """
    bundle = add_kinds(client, tmp_path, "条件", train, [
        {"op": "condition", "column": "y", **step},
    ], "a")
    view = predicted(client, tmp_path, bundle, rows_of(given))
    assert view["check"]["value"] == pytest.approx(value)


@pytest.fixture
def numbered(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """
    元の値に戻す前のバージョンと同じ結果を保存させる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替え (undo で今のバージョンに戻る)
    """
    monkeypatch.setattr(api_module, "worded", lambda bundle: bundle)
    monkeypatch.setattr(api_module, "class_words", lambda bundle: {})
    monkeypatch.setattr(api_module, "spoken", lambda _, settings: settings)
    monkeypatch.setattr(
        api_module, "answered",
        lambda bundle, infer, settled=False: (bundle, infer(bundle), None)
    )

    return monkeypatch


def test_saved_codes_are_not_mixed_with_names(
    client: TestClient, tmp_path: Path,  # noqa: F811
    numbered: pytest.MonkeyPatch, pathfinder_home: Path
) -> None:
    """
    番号で保存した前の結果は同じ値のまま開き, 数え直すときに元の値の正解と
    混ぜないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    numbered: pytest.MonkeyPatch
        前のバージョンと同じ結果を保存させる差し替え
    pathfinder_home: Path
        ML-Pathfinder の保存場所 (差し替えを戻した後も同じ場所にする)

    Returns
    ----------
    None
    """
    bundle = add_kinds(client, tmp_path, "番号", rows_of(DIGITS, 0.01),
                       ENCODE, "0")
    old = predicted(client, tmp_path, bundle, rows_of(DIGITS),
                    decision=triage("1"))
    other = predicted(client, tmp_path, bundle, rows_of(DIGITS))
    wrong = old["check"]["value"]
    assert wrong < 0.5
    numbered.undo()
    numbered.setenv("ML_PATHFINDER_HOME", str(pathfinder_home))

    # 開くだけなら値は変わらない
    opened = client.get(f"/api/results/{old['id']}").json()
    assert opened["check"]["value"] == wrong
    assert opened["classes"] == ["0", "1"]

    # 試し, バックテスト, 測り直しは, 比べられないと伝える
    place = f"/api/results/{old['id']}"
    for path in ("backtest", "remeasure"):
        refused = client.post(f"{place}/{path}", json={})
        assert refused.status_code == 400
        assert "予測はクラスの番号で保存されていて" in refused.json()["detail"]
        assert "同じ表で推論し直すと" in refused.json()["detail"]
    tried = client.post(f"{place}/decide-trial",
                        json={"decision": triage("1")})
    assert tried.status_code == 200, tried.text
    assert tried.json().get("actions") is None

    # 今のバージョンで推論した結果とは比べず, 決め直すと正解率を外す
    new = predicted(client, tmp_path, bundle, rows_of(DIGITS),
                    decision=triage("2"))
    assert new["check"]["value"] == pytest.approx(0.9)
    compared = client.get(
        f"/api/results/compare?ids={old['id']},{new['id']}"
    ).json()
    assert "クラスの番号で保存した結果" in str(compared["reasons"])
    assert "として読みました" not in str(opened["brief"])

    # 同じ学習で作り直した推論パッケージの結果とも比べない
    rebuilt = add_kinds(client, tmp_path, "作り直し", rows_of(DIGITS, 0.01),
                        ENCODE, "0")
    again = predicted(client, tmp_path, rebuilt, rows_of(DIGITS))
    compared = client.get(
        f"/api/results/compare?ids={old['id']},{again['id']}"
    ).json()
    assert compared["basis"] == ["source"]
    assert len(compared["reasons"]) == 1
    assert "クラスの番号で保存した結果" in compared["reasons"][0]

    # 番号に変えずに学習したモデルの結果とも比べない
    plain = add_kinds(client, tmp_path, "そのまま", rows_of(DIGITS, 0.01), [],
                      "1")
    kept = predicted(client, tmp_path, plain, rows_of(DIGITS))
    for item, count in ((old, 1), (again, 0)):
        compared = client.get(
            f"/api/results/compare?ids={item['id']},{kept['id']}"
        ).json()
        assert len(compared["reasons"]) == count

    for item, path, body in (
        (old, "decide", {"decision": triage("1")}),
        (other, "conclude", {"rules": {}}),
    ):
        again = client.post(f"/api/results/{item['id']}/{path}",
                            json=body).json()
        assert again["check"] is None
        assert "クラスの番号で保存されていて" in again["brief"]["reason"]
        assert again["brief"]["next"].startswith("同じ表で推論し直すと")


def test_saved_codes_of_coded_table_still_count(
    client: TestClient, tmp_path: Path,  # noqa: F811
    numbered: pytest.MonkeyPatch, pathfinder_home: Path
) -> None:
    """
    番号の表を渡して番号で保存した前の結果は, 数え直しても同じ値になることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    numbered: pytest.MonkeyPatch
        前のバージョンと同じ結果を保存させる差し替え
    pathfinder_home: Path
        ML-Pathfinder の保存場所 (差し替えを戻した後も同じ場所にする)

    Returns
    ----------
    None
    """
    bundle = add_kinds(client, tmp_path, "番号", rows_of(DIGITS, 0.01),
                       ENCODE, "0")
    old = predicted(client, tmp_path, bundle, rows_of((0, 1)),
                    decision=triage("1"))
    numbered.undo()
    numbered.setenv("ML_PATHFINDER_HOME", str(pathfinder_home))
    place = f"/api/results/{old['id']}"
    for path, body in (("conclude", {"rules": {}}),
                       ("decide", {"decision": triage("1")})):
        again = client.post(f"{place}/{path}", json=body).json()
        assert again["check"]["value"] == pytest.approx(0.9)
    assert again["check"]["actions"] == old["check"]["actions"]
    for path in ("backtest", "remeasure"):
        answer = client.post(f"{place}/{path}", json={})
        assert answer.status_code == 200, answer.text


def test_plain_model_keeps_no_words(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    番号に変えずに学習したモデルの結果には, 番号の対応を残さず, 知らない値の
    行があっても今までどおり数えることを確かめる関数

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
    bundle = add_kinds(client, tmp_path, "そのまま", rows_of(DIGITS, 0.01),
                       [], "1")
    # 元の値で答える, 番号に変えたモデルの結果とは比べられる
    coded = add_kinds(client, tmp_path, "番号", rows_of(DIGITS, 0.01),
                      ENCODE, "0")
    both = [predicted(client, tmp_path, item, rows_of(DIGITS))["id"]
            for item in (bundle, coded)]
    compared = client.get(f"/api/results/compare?ids={','.join(both)}").json()
    assert compared["comparable"] is True
    view = predicted(client, tmp_path, bundle, rows_of((0, 1)))
    assert view["check"]["value"] < 0.5
    kept = yaml.safe_load(
        (tmp_path / "home" / "results" / view["id"] / "result.yaml")
        .read_text(encoding="utf-8")
    )
    assert not {"class_words", "truth_codes", "truth_unread"} & set(kept)


def write_run(
    place: Path, frame: pd.DataFrame, recipe: dict[str, Any],
    weight: list[list[float]], bias: list[float]
) -> dict[str, Any]:
    """
    学習のプロジェクトに, データセット, 定義, 決めた重みの実験を置く関数

    Parameters
    ----------
    place: Path
        学習のプロジェクト
    frame: pd.DataFrame
        学習用の表
    recipe: dict[str, Any]
        データセットのレシピ
    weight: list[list[float]]
        層の重み
    bias: list[float]
        層の切片

    Returns
    ----------
    paths: dict[str, Any]
        spec, dataset, weights の場所
    """
    run = place / "outputs" / "exp" / "2026-01-01" / "00-00-00"
    run.mkdir(parents=True)
    # (01 のような値を文字のまま持てる形)
    source = place / "train.parquet"
    frame.to_parquet(source, index=False)
    export_dataset(load_data(source), {
        "format_version": 1, "task": "classification", "split": ALL, **recipe
    }, place / "dataset")
    spec = place / "model.yaml"
    spec.write_text(yaml.safe_dump(linear_spec(len(weight[0]), len(weight))),
                    encoding="utf-8")
    torch.save({"nodes.head.weight": torch.tensor(weight),
                "nodes.head.bias": torch.tensor(bias)},
               run / "final_model.pt")
    paths = {"spec": str(spec), "dataset": str(place / "dataset"),
             "weights": str(run)}

    return paths


def write_stage(
    api: TestClient, place: Path, *run: Any, **more: Any
) -> str:
    """
    段の学習のプロジェクトと, 重みを決めた推論パッケージを作る関数

    Parameters
    ----------
    api: TestClient
        クライアント
    place: Path
        学習のプロジェクト
    run: Any
        write_run の残りの引数
    more: Any
        推論パッケージの既定の決め方 (conclusion)

    Returns
    ----------
    bundle: str
        推論パッケージの id
    """
    response = api.post("/api/bundles/create", json={
        "name": place.name, **write_run(place, *run), **more
    })
    assert response.status_code == 201, response.text
    bundle: str = response.json()["id"]

    return bundle


def save_chain(home: Path, names: dict[str, str], **answers: Any) -> None:
    """
    天気の分類の予測から傘が要るかを決める, 段が 2 つの問題を保存する関数

    Parameters
    ----------
    home: Path
        ML-Pathfinder の保存場所
    names: dict[str, str]
        段の目的の列 (sky と label) の当たりのクラス
    answers: Any
        意思決定 (decision)

    Returns
    ----------
    None
    """
    columns = ["x", "sky", "label"]
    problem = ml_quest.new_problem("傘を持っていくか")
    for key, value in {
        **COMMON, **WEATHER, "ml.parts.0.output": "class",
        "ml.parts.0.task": "classification",
        "ml.parts.0.target.column": "sky",
        "ml.parts.0.positive": names["sky"],
        "ml.parts.0.evaluation.metric": "accuracy",
        "information.columns": columns, "information.known": ["x"],
        "information.unknown": ["label"],
    }.items():
        problem = ml_quest.answer(problem, key, value)
    problem = ml_quest.add_part(problem, "傘")
    problem = ml_quest.answer(problem, "ml.parts.0.id", "天気")
    for key, value in {
        **UMBRELLA, "ml.parts.1.information.columns": columns,
        "ml.parts.1.information.known": ["sky"],
        "ml.parts.1.information.unknown": ["x"],
        "ml.parts.1.positive": names["label"],
        "ml.parts.1.from": [
            {"part": "天気", "output": "sky", "column": "sky"}
        ],
        **{f"action.{key}": value for key, value in answers.items()},
    }.items():
        problem = ml_quest.answer(problem, key, value)
    folder = home / "problems" / PROBLEM_ID
    folder.mkdir(parents=True)
    ml_quest.save_problem(problem, folder / "problem.yaml")


@pytest.mark.parametrize("coded_table", [False, True],
                         ids=["words", "codes"])
@pytest.mark.parametrize(("names", "learned", "steps", "weight", "bias"), [
    ((1, 2), "names", ONE_HOT, HOT, [0.0, 0.0]),
    ((1, 2), "codes", ONE_HOT, HOT, [0.0, 0.0]),
    (("晴", "雨"), "names", ONE_HOT, HOT, [0.0, 0.0]),
    # 数として学習した列には種類の一覧が残らないので, 元の値が数なら元の値を,
    # 文字なら番号を渡す
    ((1, 2), "names", SCALE, SLOPE, [0.0, 0.0]),
    ((10, 20), "names", SCALE, SLOPE, [0.0, 0.0]),
    ((1, 2), "names", [], SLOPE, [7.5, -7.5]),
    (("晴", "雨"), "codes", SCALE, SLOPE, [0.0, 0.0]),
    # 種類の一覧が無くても, 条件で比べる値から分かる
    (("晴", "雨"), "names", [{"op": "condition", "column": "sky",
                               "compare": "==", "value": "雨"}],
     SLOPE, [2.5, -2.5]),
    # 一覧がどちらの書き方とも違っても, 文字なら番号ではない
    (("ＮＯ", "ＹＥＳ"), "names",
     [{"op": "normalize_text", "columns": ["sky"]}, *ONE_HOT],
     HOT, [0.0, 0.0]),
], ids=["names", "codes", "words", "numbers", "tens", "plain", "word-codes",
        "condition", "normalize"])
def test_chain_follows_next_part(
    client: TestClient, tmp_path: Path, pathfinder_home: Path,  # noqa: F811
    names: tuple[Any, Any], learned: str, steps: list[dict[str, Any]],
    weight: list[list[float]], bias: list[float], coded_table: bool
) -> None:
    """
    前の段の予測を, 次の段が学習した書き方で渡すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    names: tuple[Any, Any]
        つなぎの列の元の値 (番号の順)
    learned: str
        次の段が学習した, つなぎの列の書き方 (names か codes)
    steps: list[dict[str, Any]]
        次の段の, つなぎの列の前処理
    weight: list[list[float]]
        次の段の重み (つなぎの列が 2 つ目の種類なら「要る」)
    bias: list[float]
        次の段の切片
    coded_table: bool
        ユーザーのファイルのつなぎの列が番号か

    Returns
    ----------
    None
    """
    # 天気の段は sky を番号に変えて学習し, 傘の段は sky から傘が要るかを学習
    x = np.linspace(0, 3, 40)
    above = (x > 1.5).astype(int)
    frame = pd.DataFrame({
        "x": x, "sky": [names[item] for item in above],
        "label": np.where(above == 1, "要る", "要らない"),
    })
    weather = write_stage(client, tmp_path / "weather", frame, {
        "target": "sky", "steps": [
            {"op": "drop_columns", "columns": ["label"]},
            {"op": "label_encode", "columns": ["sky"]},
        ],
    }, [[-4.0], [4.0]], [6.0, -6.0])
    own = frame if learned == "names" else frame.assign(sky=above)
    umbrella = write_stage(client, tmp_path / "umbrella", own, {
        "target": "label", "steps": [
            {"op": "drop_columns", "columns": ["x"]}, *steps,
        ],
    }, weight, bias)

    save_chain(pathfinder_home, {"sky": str(names[1]), "label": "要る"})

    # つないだ推論
    source = tmp_path / "given.csv"
    (frame.assign(sky=above) if coded_table else frame).to_csv(
        source, index=False
    )
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": weather, "傘": umbrella}, "source": str(source),
    })
    assert response.status_code == 201, response.text
    place = f"/api/results/{response.json()['id']}"
    rows = client.get(f"{place}/rows?limit=100").json()["rows"]
    written = {str(name) for name in names}
    assert {str(row["sky"]) for row in rows} == (
        {"0", "1"} if learned == "codes" else written
    )
    assert [row["prediction"] for row in rows] == list(frame["label"])

    # 途中の段の表は, ユーザーのファイルと同じ書き方
    first = client.get(f"{place}/chain").json()["parts"][0]["rows"]
    assert {str(row["prediction"]) for row in first} == (
        {"0", "1"} if coded_table else written
    )


@pytest.mark.parametrize(("given", "classes", "caught"), [
    (("要らない", "要る"), ["要らない", "要る"], 18),
    ((0, 1), ["0", "1"], 18),
    (("no", "yes"), ["要らない", "要る"], None),
], ids=["words", "codes", "unknown"])
def test_chain_last_part_in_written_values(
    client: TestClient, tmp_path: Path, pathfinder_home: Path,  # noqa: F811
    given: tuple[Any, Any], classes: list[str], caught: Optional[int]
) -> None:
    """
    番号に変えて学習した最後の段の答え, 結論, 行動が, 渡した表の書き方で
    そろうことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    given: tuple[Any, Any]
        渡す表の, 最後の段の正解の値
    classes: list[str]
        答えに使うはずのクラス
    caught: Optional[int]
        当てた件の数 (正解と比べないなら None)

    Returns
    ----------
    None
    """
    frame = rows_of(("要らない", "要る"), 0.01).rename(columns={"y": "label"})
    frame.insert(1, "sky", np.where(frame["x"] > 1.51, "雨", "晴"))
    drop = {"op": "drop_columns"}
    weather = write_stage(client, tmp_path / "weather", frame, {
        "target": "sky", "steps": [{**drop, "columns": ["label"]}],
    }, [[-4.0], [4.0]], [6.0, -6.0])
    umbrella = write_stage(client, tmp_path / "umbrella", frame, {
        "target": "label", "steps": [
            {**drop, "columns": ["x"]},
            {"op": "one_hot", "columns": ["sky"]},
            {"op": "label_encode", "columns": ["label"]},
        ],
    }, [[5.0, 0.0], [0.0, 5.0]], [0.0, 0.0],
        conclusion={"positive": "1", "threshold": 0.3})
    save_chain(pathfinder_home, {"sky": "雨", "label": "要る"}, decision={
        "type": "triage", "miss_cost": 3, "false_alarm_cost": 1,
    })
    source = tmp_path / "given.csv"
    rows_of(given).rename(columns={"y": "label"}).to_csv(source, index=False)
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": weather, "傘": umbrella}, "source": str(source),
    })
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["classes"] == classes
    assert view["rules"]["positive"] == classes[1]
    assert view["decision"]["decision"]["positive"] == classes[1]
    assert view["decision"]["summary"]["acting"] == 20
    if caught is None:
        assert view["check"] is None
        assert "学習のときのクラスのどれとも" in view["brief"]["reason"]
    else:
        assert view["has_target"] is True

    # 元の値の表の結果とは, 番号で答えたときだけ比べない
    source = tmp_path / "written.csv"
    frame.to_csv(source, index=False)
    other = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": weather, "傘": umbrella}, "source": str(source),
    }).json()
    compared = client.get(
        f"/api/results/compare?ids={view['id']},{other['id']}"
    ).json()
    assert compared["chain"] is True
    assert compared["comparable"] is (classes[0] != "0")
    assert ("クラスの番号で保存した結果" in str(compared["reasons"])) is (
        classes[0] == "0"
    )


def test_split_is_read_as_names(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    書き出したテスト用の分割は, 元の値と番号のどちらとも読める値だけでも, 元の
    値として数えることを確かめる関数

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
    # 後ろの 20 行 (テスト用) の正解は全て 1
    x = np.concatenate([np.linspace(0, 3, 60), np.linspace(0, 1, 20)])
    frame = pd.DataFrame({
        "date": pd.date_range("2026-01-01", periods=80).strftime("%Y-%m-%d"),
        "x": x, "y": np.where(x > 1.5, 2, 1),
    })
    place = tmp_path / "project"
    paths = write_run(place, frame, {
        "target": "y", "steps": [
            {"op": "drop_columns", "columns": ["date"]}, *ENCODE
        ],
        "split": {"method": "time", "column": "date", "valid": 0.0,
                  "test": 0.25},
    }, [[-4.0], [4.0]], [6.0, -6.0])
    run = Path(paths["weights"])
    write_evaluation(run, "trivial_test", [
        {**SCORES, "rows": 20, "correct": 20, "trivial_answer": "0"}
    ])
    (run / "run.json").write_text("{}", encoding="utf-8")
    (run / "config.yaml").write_text(yaml.safe_dump(
        {"data": {"dataset": paths["dataset"]}}
    ), encoding="utf-8")
    marker = place / "configs" / "default" / "train.yaml"
    marker.parent.mkdir(parents=True)
    marker.write_text("data: {}\n", encoding="utf-8")
    ml_inference.make_bundle(run / "inference", name="分割", **paths)
    added = client.post("/api/bundles",
                        json={"path": str(run / "inference")})
    assert added.status_code == 201, added.text
    response = client.post(
        f"/api/bundles/{added.json()['id']}/predict",
        json={"split": "test", "decision": triage("2")}
    )
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["check"]["value"] == 1.0
    assert view["classes"] == ["1", "2"]
    again = client.post(f"/api/results/{view['id']}/backtest")
    assert again.status_code == 200, again.text


def test_ahead_truth_before_condition_is_not_counted(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    3 日先を当てるモデルでも, 正解の列がクラスへ直す前の値なら, 答え合わせの
    数を出さないことを確かめる関数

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
    dates = pd.date_range("2026-01-01", periods=40).strftime("%Y-%m-%d")
    train = rows_of((100, 900), 0.01).assign(date=dates)
    bundle = add_kinds(client, tmp_path, "3 日先", train, [
        {"op": "lead", "horizon": 3, "time": "date", "freq": "1D"},
        {"op": "drop_missing"},
        {"op": "drop_columns", "columns": ["date"]},
        {"op": "condition", "column": "y", "compare": ">=", "value": 500,
         "positive": "b", "negative": "a"},
    ], "a")
    found = [
        predicted(client, tmp_path, bundle,
                  rows_of(given).assign(date=dates), decision=triage("b"))
        for given in (("a", "b"), (100, 900))
    ]
    assert found[0]["ahead_tally"]["rows"] == 37
    assert found[1]["ahead_tally"] is None
    assert "クラスへ直す前の値" in found[1]["brief"]["reason"]


def test_saved_ahead_codes_are_not_counted_again(
    client: TestClient, tmp_path: Path,  # noqa: F811
    numbered: pytest.MonkeyPatch, pathfinder_home: Path
) -> None:
    """
    3 日先を番号で答えた前の結果を決め直すと, 元の値の正解と合わせた前の数を
    残さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    numbered: pytest.MonkeyPatch
        前のバージョンと同じ結果を保存させる差し替え
    pathfinder_home: Path
        ML-Pathfinder の保存場所 (差し替えを戻した後も同じ場所にする)

    Returns
    ----------
    None
    """
    dates = pd.date_range("2026-01-01", periods=40).strftime("%Y-%m-%d")
    train = rows_of(DIGITS, 0.01).assign(date=dates)
    bundle = add_kinds(client, tmp_path, "3 日先", train, [
        {"op": "lead", "horizon": 3, "time": "date", "freq": "1D"},
        {"op": "drop_missing"},
        {"op": "drop_columns", "columns": ["date"]}, *ENCODE,
    ], "0")
    old = predicted(client, tmp_path, bundle,
                    rows_of(DIGITS).assign(date=dates), decision=triage("1"))
    assert old["ahead_tally"]["rows"] == 37
    numbered.undo()
    numbered.setenv("ML_PATHFINDER_HOME", str(pathfinder_home))
    again = client.post(f"/api/results/{old['id']}/decide",
                        json={"decision": triage("1")}).json()
    assert again["ahead_tally"] is None and again["check"] is None
    assert "クラスの番号で保存されていて" in again["brief"]["reason"]


@pytest.mark.parametrize(("values", "expected"), [
    (["1", "2"], NAMES), (["0", "1"], CODES), (["2"], NAMES),
    (["0"], CODES), (["1"], None), (["0", "2"], None), (["x"], None),
    (["1", "2", "x"], NAMES), ([], None),
], ids=["names", "codes", "name", "code", "both", "mixed", "unknown",
        "partly", "empty"])
def test_read_words(values: list[str], expected: Optional[str]) -> None:
    """
    値の並びから書き方を決め, どちらとも読めるときは決めないことを確かめる
    関数

    Parameters
    ----------
    values: list[str]
        正解の列の値
    expected: Optional[str]
        書き方

    Returns
    ----------
    None
    """
    readings = {NAMES: {"1": "0", "2": "1"}, CODES: {"0": "0", "1": "1"}}
    assert read_words(values, readings) == expected


@pytest.mark.parametrize(("others", "expected"), [
    ([{"classes": ["0", "1"]}], True),
    # 学習のデータに無い値の番号 (-1) があっても番号
    ([{"classes": ["-1", "0", "1"]}], True),
    ([{"classes": ["1", "2"]}], False),
    ([{"classes": ["1", "2", "3"]}], False),
    ([{"classes": ["1", "2"], "class_words": {"0": "1", "1": "2"}}], False),
    ([{"classes": []}, {}], False),
], ids=["codes", "unknown", "plain", "more", "words", "empty"])
def test_mixed_words(others: list[dict[str, Any]], expected: bool) -> None:
    """
    元の値で答えた結果に, 番号で答えた結果が混ざっているときだけ, 比べられ
    ないとすることを確かめる関数

    Parameters
    ----------
    others: list[dict[str, Any]]
        元の値 (1 と 2) で答えた結果と並べる結果
    expected: bool
        混ざっているか

    Returns
    ----------
    None
    """
    mine = {"classes": ["1", "2"], "class_words": {"0": "1", "1": "2"}}
    assert mixed_words([mine, *others]) is expected
    assert mixed_words([*others, mine]) is expected
    assert mixed_words(others) is False


@pytest.mark.parametrize(("one", "other", "expected"), [
    (["0", "1"], ["1", "2"], True),
    (["-1", "0", "1"], ["1", "2"], True),
    # -1 から 1 が元の値のモデルと, その番号
    (["-1", "0", "1"], ["0", "1", "2"], True),
    (["-1", "0", "1"], ["0", "1"], False),
    (["0", "1"], ["0", "1", "2"], False),
    (["1", "2"], ["1", "2", "3"], False),
    (["0", "1"], ["晴", "雨"], False),
    (["0", "1"], [], False),
], ids=["plain", "unknown", "minus", "blank", "more", "values", "words",
        "empty"])
def test_mixed_words_without_the_words(
    one: list[str], other: list[str], expected: bool
) -> None:
    """
    番号の対応がどちらの結果にも無くても, 番号で保存した前の結果と, 番号に
    変えずに学習したモデルの結果は比べられないとすることを確かめる関数

    Parameters
    ----------
    one: list[str]
        片方の結果のクラス
    other: list[str]
        もう片方の結果のクラス
    expected: bool
        混ざっているか

    Returns
    ----------
    None
    """
    metas = [{"classes": one}, {"classes": other}]
    assert mixed_words(metas) is expected
    assert mixed_words(metas[::-1]) is expected


def test_mixed_words_looks_at_the_order() -> None:
    """
    番号と元の値が同じ文字の集まりでも, 並びが違えば比べられないとすることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 0 から 10 は文字の順に番号が付くので, 番号の 2 は元の値の 10
    names = sorted(map(str, range(11)))
    codes = [str(number) for number in range(11)]
    mine = {"classes": names,
            "class_words": dict(zip(codes, names, strict=True))}
    assert mixed_words([mine, {"classes": codes}]) is True
    assert mixed_words([mine, {"classes": names}]) is False
    # どちらも元の値なら, クラスが違っても混ざっていない
    other = {"classes": ["1", "2"], "class_words": {"0": "1", "1": "2"}}
    assert mixed_words([mine, other]) is False


def test_codes_read_counts_the_rest() -> None:
    """
    クラスが多いときは, 書いた対応の残りの数を添えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    meta = {"has_target": True, "truth_codes": {
        str(number): name for number, name in enumerate("abcdefg")
    }}
    text = codes_read(meta)
    assert text is not None
    assert "4 を「e」として読みました (ほかに 2 クラス)。" in text
    assert codes_read({**meta, "has_target": False}) is None


def test_read_words_keeps_different_values() -> None:
    """
    値の違いが消える読み方より, 違いが残る読み方を選ぶことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 0 と 1 は「500 以上か」の元の数としても読めるが, 全て同じクラスになる
    readings = {NAMES: {"0": "0", "1": "1"}, BEFORE: {"0": "0", "1": "0"}}
    assert read_words(["0", "1"], readings) == NAMES
    # 1 だけなら, どちらの読み方でも値の違いは分からない
    assert read_words(["1"], readings) is None


def test_worded_renames_settings(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    推論パッケージの設定にあるクラスの番号を元の値に直し, 渡した推論パッケージ
    は変えないことを確かめる関数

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
    made = add_kinds(client, tmp_path, "番号", rows_of(WORDS, 0.01), ENCODE)
    listed = client.get("/api/bundles").json()
    bundle = load_bundle(next(
        item["path"] for item in listed if item["id"] == made
    ))
    bundle.info["conclusion"] = {"positive": "1", "threshold": 0.4}
    bundle.info["calibrate"] = {
        "method": "platt", "classes": {"0": {"a": 1}, "1": {"a": 2}}
    }
    named = worded(bundle)
    assert named.classes == ["継続", "解約"]
    assert named.info["conclusion"] == {"positive": "解約", "threshold": 0.4}
    assert named.info["calibrate"]["classes"] == {
        "継続": {"a": 1}, "解約": {"a": 2}
    }
    assert bundle.classes == ["0", "1"]
    assert bundle.info["conclusion"]["positive"] == "1"
    assert worded(named) is named


@pytest.mark.parametrize(("more", "names"), [
    ({"from_ready": True}, ["猫", "犬"]), ({"form": "column"}, ["猫", "犬"]),
    ({}, ["猫", "猫"]), ({}, ["0", "1"]),
], ids=["ready", "form", "twice", "same"])
def test_class_words_only_for_codes(
    monkeypatch: pytest.MonkeyPatch, more: dict[str, Any], names: list[str]
) -> None:
    """
    既製のモデル, 分類でない出力, 番号を名前で見分けられないモデルは, 渡した
    推論パッケージのまま使うことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    more: dict[str, Any]
        推論パッケージの種類
    names: list[str]
        番号ごとの名前

    Returns
    ----------
    None
    """
    bundle: Any = SimpleNamespace(**{
        "form": "class", "from_ready": False, "classes": ["0", "1"], **more
    })
    monkeypatch.setattr("ml_provide.class_words.class_names", lambda _: names)
    assert class_words(bundle) == {}
    assert worded(bundle) is bundle


def test_worded_rivals_keeps_shape() -> None:
    """
    相手の名前の番号だけを元の値に直し, 値の形とほかの文は変えないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    value = {"text": "常に「1」を返すモデル (35.0%) を上回りました。",
             "points": ["常に「10」を返すモデル", "「1」の件数", 1], "rows": 1}
    assert worded_rivals(value, {"0": "継続", "1": "解約"}) == {
        "text": "常に「解約」を返すモデル (35.0%) を上回りました。",
        "points": ["常に「10」を返すモデル", "「1」の件数", 1], "rows": 1,
    }
    assert worded_rivals(value, {}) is value
