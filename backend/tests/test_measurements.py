"""
決めた評価で測り, 問いに答える API のテスト
"""

import json
import math
import shutil
from pathlib import Path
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
from ml_quest import example_problem
from ml_quest.theme import theme_of, with_theme
from test_api import client, linear_spec  # noqa: F401
from test_bundle_v3 import register
from test_group_bundle import group_files  # noqa: F401
from test_progress import save
from verdict_helpers import write_evaluation

from ml_provide import measure as measure_module

# 学習に使わない行を作らない分け方 (評価は別の CSV で行う)
ALL = {"method": "random", "valid": 0.0, "test": 0.0, "seed": 0}

# 問題の識別子と, 作った時刻
PROBLEM = "aaaaaaaaaaaa"
CREATED = "2026-01-01T00:00:00+09:00"

# 使ってよいかの問いと, どれにするかの問い
USABLE = {"text": "この予測を発注に使ってよいか", "kind": "usable"}
CHOOSE = {"text": "前のモデルより良くなったか", "kind": "choose"}

# 量の実験の評価の表 (平均値と中央値)
AMOUNT_TABLE: list[dict[str, Any]] = [
    {"rows": 4, "better_rows": 3, "worse_rows": 1, "trivial_answer": 40.0,
     "trivial_name": "常に平均値 (40) を返すモデル"},
    {"rows": 4, "better_rows": 2, "worse_rows": 2, "trivial_answer": 12.5,
     "trivial_name": "常に中央値 (12.5) を返すモデル"},
]

# 分類の実験の評価の表 (一番多い種類)
CLASS_TABLE: list[dict[str, Any]] = [
    {"rows": 8, "correct": 6, "trivial_correct": 4, "trivial_answer": "no",
     "trivial_kind": "constant"},
]


def amount_rows(count: int = 40) -> pd.DataFrame:
    """
    量の評価の表を作る関数

    Parameters
    ----------
    count: int = 40
        行の数

    Returns
    ----------
    frame: pd.DataFrame
        x (入力), day (日付), member (人. 2 行ずつ), guess (今のやり方の
        値), y (正解. x に小さなずれを足したもの)
    """
    x = np.arange(count, dtype=float)
    frame = pd.DataFrame({
        "x": x,
        "day": pd.date_range("2026-01-01", periods=count).strftime("%Y-%m-%d"),
        "member": [f"m{place // 2:03d}" for place in range(count)],
        "guess": x + np.where(x % 2 == 0, 4.0, -2.0),
        "y": x + (x % 3) - 1.0,
    })

    return frame


def class_rows(count: int = 60) -> pd.DataFrame:
    """
    分類の評価の表を作る関数

    Parameters
    ----------
    count: int = 60
        行の数

    Returns
    ----------
    frame: pd.DataFrame
        x (入力), called (今のやり方で連絡したか), label (正解. x が 30
        以上なら yes. 7 行に 1 つは逆)
    """
    x = np.arange(count, dtype=float)
    truth = (x >= 30) ^ (x % 7 == 3)
    frame = pd.DataFrame({
        "x": x, "called": np.where(x % 2 == 0, "済", "未"),
        "label": np.where(truth, "yes", "no"),
    })

    return frame


def add_model(
    api: TestClient, root: Path, name: str, train: pd.DataFrame,
    recipe: dict[str, Any], weight: list[list[float]], bias: list[float],
    table: Optional[list[dict[str, Any]]] = None,
    problem: Optional[str] = None
) -> str:
    """
    重みを決めた 1 層のモデルの推論パッケージを登録する関数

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
    recipe: dict[str, Any]
        データセットのレシピ (分け方は省ける)
    weight: list[list[float]]
        層の重み
    bias: list[float]
        層の切片
    table: Optional[list[dict[str, Any]]] = None
        実験の評価の表の行 (無ければ書かない)
    problem: Optional[str] = None
        つなぐ問題の識別子

    Returns
    ----------
    bundle: str
        推論パッケージの id
    """
    place = root / name
    run = place / "run"
    run.mkdir(parents=True)
    csv = place / "train.csv"
    train.to_csv(csv, index=False)
    export_dataset(load_data(csv), {
        "format_version": 1, "steps": [], "split": ALL, **recipe
    }, place / "dataset")
    spec = place / "model.yaml"
    spec.write_text(yaml.safe_dump(linear_spec(len(weight[0]), len(weight))),
                    encoding="utf-8")
    torch.save({"nodes.head.weight": torch.tensor(weight),
                "nodes.head.bias": torch.tensor(bias)},
               run / "final_model.pt")
    (run / "run.json").write_text("{}", encoding="utf-8")
    if table is not None:
        write_evaluation(run, "trivial_test", table)
    response = api.post("/api/bundles/create", json={
        "name": name, "spec": str(spec), "dataset": str(place / "dataset"),
        "weights": str(run), "problem": problem,
    })
    assert response.status_code == 201, response.text
    assert response.json().get("problem_note") is None, response.text
    bundle: str = response.json()["id"]

    return bundle


def add_amount(
    api: TestClient, root: Path, name: str = "量", bias: float = 0.0,
    **more: Any
) -> str:
    """
    x に bias を足した値を答える, 量の推論パッケージを登録する関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        実験を置くディレクトリ
    name: str = "量"
        名前
    bias: float = 0.0
        足す値
    **more: Any
        recipe (レシピに足す項目) と, add_model の table と problem

    Returns
    ----------
    bundle: str
        推論パッケージの id
    """
    # 評価の行と重ならない学習用の行
    train = amount_rows(12)
    train["x"] += 1000.0
    train["y"] += 1000.0
    recipe = {
        "target": "y", "task": "regression",
        "steps": [{"op": "drop_columns", "columns": [
            "day", "member", "guess"
        ]}],
        **more.pop("recipe", {}),
    }
    options = {"table": AMOUNT_TABLE, **more}
    bundle = add_model(api, root, name, train, recipe, [[1.0]], [bias],
                       **options)

    return bundle


def add_class(
    api: TestClient, root: Path, name: str = "解約", line: float = 29.5,
    **more: Any
) -> str:
    """
    x が line より大きければ yes と答える, 分類の推論パッケージを登録する
    関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        実験を置くディレクトリ
    name: str = "解約"
        名前
    line: float = 29.5
        答えの境
    **more: Any
        recipe (レシピに足す項目) と, add_model の table と problem

    Returns
    ----------
    bundle: str
        推論パッケージの id
    """
    train = class_rows(20)
    train["x"] += 1000.0
    train["label"] = np.where(train["x"] % 3 == 0, "yes", "no")
    recipe = {
        "target": "label", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["called"]}],
        **more.pop("recipe", {}),
    }
    options = {"table": CLASS_TABLE, **more}
    bundle = add_model(api, root, name, train, recipe, [[0.0], [1.0]],
                       [0.0, -line], **options)

    return bundle


def amount_problem(
    tmp_path: Path, current: Optional[dict[str, Any]], **answers: Any
) -> str:
    """
    量を決める問題を保存する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    current: Optional[dict[str, Any]]
        今のやり方 (答えないなら None)
    **answers: Any
        段に足す答え

    Returns
    ----------
    problem_id: str
        識別子
    """
    problem = example_problem("総菜を作る量")
    part = problem["ml"]["parts"][0]
    part["target"]["column"] = "y"
    part.update(time_column="day", **answers)
    part.pop("series_by")
    problem["information"] = {
        "columns": ["x", "day", "member", "guess", "y", "past"],
        "known": ["x"], "unknown": [],
    }
    if current is not None:
        problem = ml_quest.answer(problem, "action.current", current)
    # 書き換えて保存し直しても同じ問題とみなされるように, 作った時刻を決める
    save(tmp_path, PROBLEM, {**problem, "created_at": CREATED})

    return PROBLEM


def class_problem(
    tmp_path: Path, current: Optional[dict[str, Any]],
    positive: Optional[str] = "yes"
) -> str:
    """
    対象を選ぶ問題を, 損得では決めない (確率の一番高い種類を答えとする) 形で
    保存する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    current: Optional[dict[str, Any]]
        今のやり方 (答えないなら None)
    positive: Optional[str] = "yes"
        当たりのクラス (答えないなら None)

    Returns
    ----------
    problem_id: str
        識別子
    """
    problem = example_problem("解約の引き止め")
    problem = ml_quest.answer(problem, "action.decision", {"type": "none"})
    problem["ml"]["parts"][0]["target"]["column"] = "label"
    # 「前の答え」の列は, 評価のデータには無い
    problem["information"] = {
        "columns": ["x", "called", "label", "past"], "known": ["x"],
        "unknown": []
    }
    if current is not None:
        problem = ml_quest.answer(problem, "action.current", current)
    problem["ml"]["parts"][0]["positive"] = positive
    # 書き換えて保存し直しても同じ問題とみなされるように, 作った時刻を決める
    save(tmp_path, PROBLEM, {**problem, "created_at": CREATED})

    return PROBLEM


def evaluation_of(
    source: Path, metric: str = "mae", better: str = "lower",
    guards: Optional[list[dict[str, Any]]] = None, **data: Any
) -> dict[str, Any]:
    """
    固定のデータで測る評価を作る関数

    Parameters
    ----------
    source: Path
        評価のデータの場所
    metric: str = "mae"
        主な項目
    better: str = "lower"
        主な項目の向き
    guards: Optional[list[dict[str, Any]]] = None
        守る線
    **data: Any
        データの読み方 (loader, options)

    Returns
    ----------
    evaluation: dict[str, Any]
        評価 (ML-Quest が問題の設定に写す形)
    """
    evaluation = {
        "id": "e1", "name": "先月の行", "method": "fixed",
        "metric": {"name": metric, "better": better},
        "guards": guards or [], "data": {"source": str(source), **data},
    }
    theme = theme_of(with_theme(
        ml_quest.new_problem("問題"), "t1", USABLE, evaluation
    ))
    assert theme is not None
    written: dict[str, Any] = theme["evaluation"]

    return written


def post(
    api: TestClient, bundle: str, evaluation: dict[str, Any], **more: Any
) -> dict[str, Any]:
    """
    測る API を呼び, 測れたことを確かめて中身を返す関数

    Parameters
    ----------
    api: TestClient
        クライアント
    bundle: str
        推論パッケージの id
    evaluation: dict[str, Any]
        評価
    **more: Any
        リクエストの他の項目

    Returns
    ----------
    view: dict[str, Any]
        返ってきた中身
    """
    response = api.post(f"/api/bundles/{bundle}/measure",
                        json={"evaluation": evaluation, **more})
    assert response.status_code == 201, response.text
    view: dict[str, Any] = response.json()

    return view


def refused(
    api: TestClient, bundle: str, evaluation: dict[str, Any], **more: Any
) -> str:
    """
    測る API が 400 で断ることと, 何も残さないことを確かめて, 理由を返す関数

    Parameters
    ----------
    api: TestClient
        クライアント
    bundle: str
        推論パッケージの id
    evaluation: dict[str, Any]
        評価
    **more: Any
        リクエストの他の項目

    Returns
    ----------
    detail: str
        理由の文
    """
    before = saved(api)
    response = api.post(f"/api/bundles/{bundle}/measure",
                        json={"evaluation": evaluation, **more})
    assert response.status_code == 400, response.text
    assert saved(api) == before
    detail: str = response.json()["detail"]

    return detail


def kept_in(api: TestClient) -> Path:
    """
    測った結果のファイルが入るディレクトリを返す関数

    Parameters
    ----------
    api: TestClient
        クライアント

    Returns
    ----------
    place: Path
        保存場所の measurements
    """
    # 画面と API を 1 つにしたアプリの, /api に載せた側が保存場所を持つ
    inner = next(route.app for route in api.app.routes  # type: ignore
                 if getattr(route, "path", None) == "/api")
    place: Path = inner.state.store.home / "measurements"

    return place


def saved(api: TestClient) -> list[str]:
    """
    残っている測った結果のファイルの名前を返す関数

    Parameters
    ----------
    api: TestClient
        クライアント

    Returns
    ----------
    names: list[str]
        ファイルの名前 (順をそろえたもの)
    """
    names = sorted(item.name for item in kept_in(api).glob("*"))

    return names


def paired_ends(
    first: np.ndarray, second: np.ndarray, groups: list[str], point: float
) -> tuple[float, float, float]:
    """
    件ごとの誤差の差の平均と 90% 信頼区間を, まとまりごとに足して求める関数

    まとまりの和が左右に偏っているときは, 外れる側の端を遠くする (Hall の
    変換). t 分布の点より近くはしない

    Parameters
    ----------
    first: np.ndarray
        1 つ目のモデルの件ごとの誤差
    second: np.ndarray
        2 つ目のモデルの件ごとの誤差
    groups: list[str]
        件ごとのまとまり
    point: float
        t 分布の片側 5% の点

    Returns
    ----------
    ends: tuple[float, float, float]
        差, 下の端, 上の端
    """
    gaps = first - second
    gap = float(gaps.mean())
    sums = pd.Series(gaps - gap).groupby(groups).sum()
    count = len(sums)
    error = math.sqrt(float((sums ** 2).sum()) * count / (count - 1)) / len(
        gaps
    )

    # 平均の偏りの分だけ, 端までの長さを動かす (歪度は 3 つ以上から)
    lean = float(sums.skew()) / math.sqrt(count) if count > 2 else 0.0
    down = up = point
    if lean:
        roots = [np.cbrt(1 + lean * (side - lean / 6))
                 for side in (point, -point)]
        # (3 乗根が 0.5 を下回る, 大きい偏りの決まりはここでは使わない)
        assert min(roots) > 0.5
        down = max(point, 3 * (roots[0] - 1) / lean)
        up = max(point, 3 * (1 - roots[1]) / lean)

    return gap, gap - down * error, gap + up * error


def test_amounts_by_hand(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    2 つの量のモデルと, 今のやり方と, 簡単なやり方を同じ行で測った値が,
    差の信頼区間も含めて手計算と合うことを確かめる関数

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
    frame = amount_rows()
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    problem = amount_problem(
        tmp_path, {"type": "column", "column": "guess"},
        group_column="member"
    )
    old = add_amount(client, tmp_path, "前", 3.0, problem=problem)
    new = add_amount(client, tmp_path, "後", 0.5, problem=problem)
    view = post(client, new, evaluation_of(csv), question=CHOOSE,
                other_bundle=old)

    # 値 (簡単なやり方は, 平均値より手強い中央値)
    truth = frame["y"].to_numpy()
    errors = {
        "new": np.abs(frame["x"] + 0.5 - truth),
        "old": np.abs(frame["x"] + 3.0 - truth),
        "current": np.abs(frame["guess"] - truth),
        "simple": np.abs(12.5 - truth),
    }
    assert np.abs(40.0 - truth).mean() > errors["simple"].mean()
    found = {
        "new": view["measurement"], "old": view["other"]["measurement"],
        "current": view["current"]["measurement"],
        "simple": view["simple"]["measurement"],
    }
    for name, item in found.items():
        main = item["metrics"][0]
        assert main["value"] == pytest.approx(errors[name].mean())
        assert (main["count"], main["groups"]) == (40, 20)
        assert item["left_out"] == {"failed": 0, "unlabeled": 0, "learned": 0}
    assert found["simple"]["subject"]["name"] == AMOUNT_TABLE[1][
        "trivial_name"
    ]
    assert found["current"]["subject"]["rule"] == {
        "type": "column", "column": "guess"
    }

    # 差 (今回 - 前) と信頼区間 (まとまりが 20 なので自由度 19)
    gap, low, high = paired_ends(
        errors["new"].to_numpy(), errors["old"].to_numpy(),
        frame["member"].tolist(), 1.729
    )
    answer = view["answer"]
    assert (answer["gap"]["value"], answer["gap"]["low"],
            answer["gap"]["high"]) == pytest.approx((gap, low, high))
    assert high < 0
    assert answer["answer"] == "first"

    # 向きを入れ替えると, 差の符号と答えが逆になる
    turned = post(client, old, evaluation_of(csv), question=CHOOSE,
                  other_bundle=new)["answer"]
    assert turned["gap"]["value"] == pytest.approx(-gap)
    assert turned["answer"] == "second"

    # 気にしない差の範囲に収まれば, 差は無いとみなす
    wide = post(client, new, evaluation_of(csv), other_bundle=old,
                question={**CHOOSE, "margin": 10.0})["answer"]
    assert wide["answer"] == "same"


def test_classes_by_hand(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    2 つの分類のモデルと, 今のやり方と, 簡単なやり方を測った値が手計算と
    合うことを確かめる関数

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
    frame = class_rows()
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    problem = class_problem(tmp_path, {"type": "column", "column": "called"})
    old = add_class(client, tmp_path, "前", 9.5, problem=problem)
    new = add_class(client, tmp_path, "後", 29.5, problem=problem)
    guards = [{"name": "recall", "better": "higher", "line": 0.5},
              {"name": "loss", "better": "lower", "line": 100.0}]
    view = post(client, new, evaluation_of(
        csv, "accuracy", "higher", guards
    ), question=CHOOSE, other_bundle=old)

    truth = frame["label"].to_numpy()
    answers = {
        "new": np.where(frame["x"] > 29.5, "yes", "no"),
        "old": np.where(frame["x"] > 9.5, "yes", "no"),
        "current": np.where(frame["called"] == "済", "yes", "no"),
        "simple": np.full(len(frame), "no"),
    }
    found = {
        "new": view["measurement"], "old": view["other"]["measurement"],
        "current": view["current"]["measurement"],
        "simple": view["simple"]["measurement"],
    }
    for name, item in found.items():
        hits = answers[name] == truth
        values = {entry["name"]: entry for entry in item["metrics"]}
        assert values["accuracy"]["value"] == pytest.approx(hits.mean())
        assert values["recall"]["value"] == pytest.approx(
            hits[truth == "yes"].mean()
        )
        # クラスだけの答えでは loss を測れず, 測ったことにしない
        assert (values["loss"]["value"] is None) == (
            name in ("current", "simple")
        )
        assert item["subject"]["reading"]["positive"] == "yes"
    gap = (answers["new"] == truth).mean() - (answers["old"] == truth).mean()
    assert view["answer"]["gap"]["value"] == pytest.approx(gap)
    assert view["answer"]["answer"] == "first"


def test_usable_answers(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    使ってよいかの答えが, 線があれば線で, 無ければ今のやり方で, それも
    無ければ簡単なやり方で決まることを確かめる関数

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
    amount_rows().to_csv(csv, index=False)
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    linked = add_amount(client, tmp_path, "ある", problem=problem)
    alone = add_amount(client, tmp_path, "無い")
    evaluation = evaluation_of(csv)

    # 今のやり方がある問題
    first = post(client, linked, evaluation, question=USABLE)
    assert first["current"]["reason"] is None
    assert first["answer"]["label"] == "使ってよい"
    assert "今のやり方より良い" in first["answer"]["reasons"][0]
    missed = post(client, linked, evaluation,
                  question={**USABLE, "line": 0.1})
    assert missed["answer"]["level"] == "bad"
    reached = post(client, linked, evaluation,
                   question={**USABLE, "line": 2.0})
    assert reached["answer"]["reasons"] == ["使ってよい線に届いています。"]

    # 今のやり方が分からない推論パッケージ
    second = post(client, alone, evaluation, question=USABLE)
    assert second["current"] == {
        "measurement": None, "reason": measure_module.NO_PROBLEM
    }
    assert second["answer"]["level"] == "unclear"
    assert "簡単なやり方より良い" in second["answer"]["reasons"][0]

    # 答えの無い問い方と, 問いの無い場合
    shown = post(client, alone, evaluation,
                 question={**USABLE, "kind": "describe"})
    assert shown["answer"] is None
    assert shown["answer_reason"] == measure_module.NO_ANSWER
    plain = post(client, alone, evaluation)
    assert plain["answer"] is None and plain["answer_reason"] is None
    assert plain["other"] is None


def test_reuses_same_measurement(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    同じ推論パッケージ, 評価, データの中身なら前の結果を返し, どれかが
    変われば測り直すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    bundle = add_amount(client, tmp_path, problem=problem)
    calls: list[str] = []

    def counted(name: str) -> Any:
        original = getattr(ml_inference, name)

        def run(*args: Any, **options: Any) -> Any:
            calls.append(name)
            return original(*args, **options)

        return run

    for name in ("measure_bundle", "measure_answers"):
        monkeypatch.setattr(ml_inference, name, counted(name))
    evaluation = evaluation_of(csv)
    first = post(client, bundle, evaluation)
    # (簡単なやり方の候補が 2 つと, 今のやり方)
    assert sorted(calls) == ["measure_answers"] * 3 + ["measure_bundle"]

    # 評価の名前と番号は, 中身が同じなら測り直さず, 結果にも残さない
    calls.clear()
    renamed = {**evaluation, "id": "e2", "name": "別の名前"}
    assert post(client, bundle, renamed) == first
    assert not calls
    kept = kept_in(client) / f"{first['measurement']['id']}.json"
    content = json.loads(kept.read_text(encoding="utf-8"))
    assert not {"id", "name"} & set(content["evaluation"])

    # データのファイルが書き換わっていれば測り直し, 戻せば前の結果に戻る
    before = csv.read_bytes()
    changed = amount_rows()
    changed.loc[0, "y"] += 5.0
    changed.to_csv(csv, index=False)
    again = post(client, bundle, evaluation)
    assert len(calls) == 4
    for name in ("measurement", "current", "simple"):
        old, new = first[name], again[name]
        if name != "measurement":
            old, new = old["measurement"], new["measurement"]
        assert old["id"] != new["id"]
        assert old["metrics"][0]["value"] != new["metrics"][0]["value"]
    csv.write_bytes(before)
    calls.clear()
    assert post(client, bundle, evaluation) == first

    # 守る線を変えた評価は別の評価
    guard = [{"name": "rmse", "better": "lower", "line": 5.0}]
    other = post(client, bundle, evaluation_of(csv, guards=guard))
    assert other["measurement"]["id"] != first["measurement"]["id"]

    # 同じ登録のまま推論パッケージが作り直されていれば測り直す
    calls.clear()
    path = Path(client.get(f"/api/bundles/{bundle}").json()["path"])
    weights = next(path.rglob("*.pt"))
    torch.save({"nodes.head.weight": torch.tensor([[1.0]]),
                "nodes.head.bias": torch.tensor([7.0])}, weights)
    remade = post(client, bundle, evaluation)
    assert calls == ["measure_bundle"]
    assert remade["measurement"]["id"] != first["measurement"]["id"]
    assert remade["measurement"]["metrics"][0]["value"] > 5
    assert remade["current"] == first["current"]

    # 重みを推論パッケージの外に置いていても, 書き換われば測り直す
    outside = tmp_path / "outside.pt"
    shutil.move(weights, outside)
    settings = path / "inference.yaml"
    info = yaml.safe_load(settings.read_text(encoding="utf-8"))
    info["model"]["weights"] = str(outside)
    settings.write_text(yaml.safe_dump(info, allow_unicode=True),
                        encoding="utf-8")
    moved = post(client, bundle, evaluation)["measurement"]
    assert moved["metrics"] == remade["measurement"]["metrics"]
    torch.save({"nodes.head.weight": torch.tensor([[1.0]]),
                "nodes.head.bias": torch.tensor([20.0])}, outside)
    calls.clear()
    heavy = post(client, bundle, evaluation)["measurement"]
    assert calls == ["measure_bundle"]
    assert heavy["metrics"][0]["value"] > 15


def test_result_of_old_counting_is_not_reused(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    予測と数え方が今と違う頃に測った結果を使い回さず, 測り直すことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        その頃のバージョンへの置き換え

    Returns
    ----------
    None
    """
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    bundle = add_amount(client, tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(measure_module, "COUNTING_VERSION", 1)
        old = post(client, bundle, evaluation_of(csv))["measurement"]
    new = post(client, bundle, evaluation_of(csv))["measurement"]
    assert new["id"] != old["id"]
    # 測り直した結果は, 次から使い回す
    assert post(client, bundle, evaluation_of(csv))["measurement"] == new


def test_kept_width_is_recounted(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    前の式で残した結果は, 測り直さずに, 全ての項目を今の式の値と幅にして返し,
    今の式で残した結果は, 出し直さずに返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え
    caplog: pytest.LogCaptureFixture
        ログ

    Returns
    ----------
    None
    """
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    bundle = add_amount(client, tmp_path)
    evaluation = evaluation_of(csv, guards=[
        {"name": "rmse", "better": "lower", "line": 5.0}
    ])
    options = {"group_column": "member"}
    first = post(client, bundle, evaluation, **options)["measurement"]
    assert [entry["groups"] for entry in first["metrics"]] == [20, 20]
    page = f"/api/measurements/{first['id']}"
    path = kept_in(client) / f"{first['id']}.json"
    kept = json.loads(path.read_text(encoding="utf-8"))
    mark = kept.pop("formula")
    assert client.get(page).json() == kept
    assert kept["metrics"] == first["metrics"]

    # 式の印が無いか違えば, 値と幅だけを出し直して書き直す. 測った日時などは残
    # したまま
    fake = {"value": 9.0, "low": 8.0, "high": 10.0, "count": 1, "groups": 1,
            "reason": "前の式"}
    old = {**kept, "metrics": [{**entry, **fake} for entry in kept["metrics"]]}
    for marked in (old, {**old, "formula": "前の印"}):
        path.write_text(json.dumps(marked), encoding="utf-8")
        assert client.get(page).json() == kept
        assert json.loads(path.read_text(encoding="utf-8")) == {
            **kept, "formula": mark
        }
    path.write_text(json.dumps({**old, "formula": mark}), encoding="utf-8")
    assert client.get(page).json() == old

    path.write_text(json.dumps(old), encoding="utf-8")
    calls: list[str] = []
    original = ml_inference.measure_bundle
    monkeypatch.setattr(
        ml_inference, "measure_bundle",
        lambda *args, **kwargs: calls.append("測った")
        or original(*args, **kwargs)
    )
    again = post(client, bundle, evaluation, **options)["measurement"]
    assert again == first and calls == []

    # 書き直せなくても, 出し直した値を返す. 途中のファイルは残さない
    path.write_text(json.dumps(old), encoding="utf-8")
    files = set(path.parent.iterdir())
    caplog.clear()
    with monkeypatch.context() as patch:
        def full(*args: Any) -> None:
            raise OSError("容量が足りない")

        patch.setattr(Path, "replace", full)
        assert client.get(page).json() == kept
    assert json.loads(path.read_text(encoding="utf-8")) == old
    assert set(path.parent.iterdir()) == files
    assert "書き直せません" in caplog.text

    # 出し直している間に, 消された結果は書き直して戻さず, 測り直された結果は前の
    # 結果に戻さない
    recounted = measure_module.recounted
    again = json.dumps({**kept, "measured_at": "後", "formula": mark})
    for left in (again, None):
        def changed(
            content: dict[str, Any], left: Optional[str] = left
        ) -> dict[str, Any]:
            assert client.delete(page).status_code == 204
            if left is not None:
                path.write_text(left, encoding="utf-8")
            return recounted(content)

        path.write_text(json.dumps(old), encoding="utf-8")
        with monkeypatch.context() as patch:
            patch.setattr(measure_module, "recounted", changed)
            assert client.get(page).json() == kept
        if left is not None:
            assert path.read_text(encoding="utf-8") == left
    assert set(path.parent.iterdir()) == files - {path}
    assert client.get(page).status_code == 404


def test_broken_file_is_measured_again(
    client: TestClient, tmp_path: Path,  # noqa: F811
    caplog: pytest.LogCaptureFixture
) -> None:
    """
    残した結果のファイルが壊れているか前の形なら, 番号で読むときは理由を
    返し, 測るときは測り直すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    caplog: pytest.LogCaptureFixture
        ログ

    Returns
    ----------
    None
    """
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    bundle = add_amount(client, tmp_path)
    first = post(client, bundle, evaluation_of(csv))["measurement"]
    path = kept_in(client) / f"{first['id']}.json"
    kept = json.loads(path.read_text(encoding="utf-8"))
    kept.pop("formula")

    def written(*values: list[Any]) -> str:
        """
        1 件ごとの数を書き換えたファイルの中身を返す関数

        Parameters
        ----------
        *values: list[Any]
            件に順に入れる分子と分母 (足りなければ繰り返す)

        Returns
        ----------
        text: str
            ファイルの中身
        """
        items = [
            {**item, "values": {
                name: values[place % len(values)] for name in item["values"]
            }} for place, item in enumerate(kept["items"])
        ]

        return json.dumps({**kept, "items": items})

    for text in (
        "{", '{"format_version": 0}', "[]",
        json.dumps({**kept, "items": None}),
        json.dumps({**kept, "items": [1]}),
        json.dumps({**kept, "metrics": [{}]}),
        json.dumps({**kept, "metrics": 1}),
        written([1]), written(["数", 1]), written([10 ** 400, 1]),
        written([1e308, 1]), written([1, 1], [1, -1])
    ):
        path.write_text(text, encoding="utf-8")
        response = client.get(f"/api/measurements/{first['id']}")
        assert response.status_code == 400
        assert "測り直してください。" in response.json()["detail"]
        again = post(client, bundle, evaluation_of(csv))["measurement"]
        assert again["id"] == first["id"]
        assert again["metrics"] == first["metrics"]

    # 出し直せない理由は, ログにだけ残す
    assert "出し直せません: ZeroDivisionError" in caplog.text

    # 壊れたファイルも消せる
    path.write_text("{", encoding="utf-8")
    assert client.delete(
        f"/api/measurements/{first['id']}"
    ).status_code == 204
    assert not path.exists()


def test_closed_folder_is_told(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    保存フォルダを開けなければ, 壊れたファイルと同じように理由を返すことを確か
    める関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    bundle = add_amount(client, tmp_path)
    first = post(client, bundle, evaluation_of(csv))["measurement"]

    def closed(path: Path) -> None:
        """開けないフォルダの中のファイルを見る関数"""
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr(measure_module, "file_mark", closed)
    found = client.get(f"/api/measurements/{first['id']}")
    assert found.status_code == 400
    assert "測り直してください" in found.json()["detail"]



def test_data_changed_while_measuring(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    測っている間に評価のデータが書き換わったら, 結果を残さずに断ることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    bundle = add_amount(client, tmp_path)
    original = ml_inference.measure_bundle

    def slow(*args: Any, **options: Any) -> Any:
        amount_rows(30).to_csv(csv, index=False)
        return original(*args, **options)

    monkeypatch.setattr(ml_inference, "measure_bundle", slow)
    assert refused(client, bundle, evaluation_of(csv)) == (
        measure_module.CHANGED
    )


def test_compares_by_number(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    前に測った結果の番号を渡すと, 推論パッケージが消えていても比べられる
    ことと, データが変わっていれば比べない理由を返すことを確かめる関数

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
    amount_rows().to_csv(csv, index=False)
    old = add_amount(client, tmp_path, "前", 3.0)
    new = add_amount(client, tmp_path, "後", 0.5)
    evaluation = evaluation_of(csv)
    direct = post(client, new, evaluation, question=CHOOSE, other_bundle=old)
    number = post(client, old, evaluation)["measurement"]["id"]
    assert client.delete(f"/api/bundles/{old}").status_code == 204
    view = post(client, new, evaluation, question=CHOOSE,
                other_measurement=number)
    assert view == direct

    # 番号だけでも, 同じ答えを求められる
    numbers = {"measurement": view["measurement"]["id"], "other": number}
    response = client.post("/api/measurements/answer",
                           json={"question": CHOOSE, **numbers})
    assert response.status_code == 200, response.text
    assert response.json() == {**view, "current": None, "simple": None}
    gap = view["answer"]["gap"]
    assert {key: view["gap"][key] for key in gap} == gap

    # 評価のデータの中身が変わると, 前の結果とは比べない
    amount_rows(30).to_csv(csv, index=False)
    changed = post(client, new, evaluation, question=CHOOSE,
                   other_measurement=number)
    for name in ("answer", "gap"):
        assert changed[name] is None
        assert "評価のデータの中身が変わっている" in changed[f"{name}_reason"]


def test_answer_from_numbers(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    測った結果の番号から求めた使ってよいかの答えが, 測ったときの答えと同じ
    で, 答えを残さないことを確かめる関数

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
    amount_rows().to_csv(csv, index=False)
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    bundle = add_amount(client, tmp_path, problem=problem)
    view = post(client, bundle, evaluation_of(csv), question=USABLE)
    numbers = {
        "measurement": view["measurement"]["id"],
        "current": view["current"]["measurement"]["id"],
        "simple": view["simple"]["candidates"],
    }
    before = saved(client)
    assert before == sorted(f"{name}.json" for name in (
        numbers["measurement"], numbers["current"], *numbers["simple"]
    ))
    assert view["simple"]["measurement"]["id"] in numbers["simple"]
    assert len(numbers["simple"]) == 2

    def ask(question: dict[str, Any], **given: Any) -> Any:
        return client.post("/api/measurements/answer",
                           json={"question": question, **given})

    assert ask(USABLE, **numbers).json() == view
    # 簡単なやり方の番号は, 1 つだけでも渡せる
    single = {**numbers, "simple": view["simple"]["measurement"]["id"]}
    assert ask(USABLE, **single).json()["simple"] == {
        **view["simple"], "candidates": [single["simple"]]
    }
    # 今のやり方を渡さなければ, 簡単なやり方と比べた答えになる
    numbers.pop("current")
    simple = ask(USABLE, **numbers).json()["answer"]
    assert "簡単なやり方より良い" in simple["reasons"][0]
    numbers.pop("simple")
    assert ask(USABLE, **numbers).json()["answer"]["level"] == "unknown"
    # 残した結果に答えは入っていない
    assert saved(client) == before
    for name in before:
        text = (kept_in(client) / name).read_text(encoding="utf-8")
        assert "使ってよい" not in text and "answer_reason" not in text

    # 形の違う問い, 比べる相手の無い問い, 無い番号
    main = numbers["measurement"]
    assert ask({"kind": "usable"}, measurement=main).status_code == 400
    assert ask(CHOOSE, measurement=main).status_code == 400
    assert ask(USABLE, measurement="0" * 32).status_code == 404
    assert ask(USABLE, measurement=main, simple="0" * 32).status_code == 404


def test_gap_for_any_question(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    比べる相手を渡すと, 問い方によらず, 問いが無くても, 手計算と合う差と
    信頼区間が返り, 使ってよいかの答えは変わらないことを確かめる関数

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
    frame = amount_rows()
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    problem = amount_problem(
        tmp_path, {"type": "column", "column": "guess"},
        group_column="member"
    )
    old = add_amount(client, tmp_path, "前", 3.0, problem=problem)
    new = add_amount(client, tmp_path, "後", 0.5, problem=problem)
    evaluation = evaluation_of(csv)
    truth = frame["y"]
    # まとまりが 20 なので自由度 19
    expected = paired_ends(
        (frame["x"] + 0.5 - truth).abs().to_numpy(),
        (frame["x"] + 3.0 - truth).abs().to_numpy(),
        frame["member"].tolist(), 1.729
    )
    number = post(client, old, evaluation)["measurement"]["id"]
    shown = {**USABLE, "kind": "describe"}
    for question in (None, USABLE, shown, CHOOSE):
        for other in ({"other_bundle": old}, {"other_measurement": number}):
            view = post(client, new, evaluation, question=question, **other)
            gap = view["gap"]
            assert (gap["value"], gap["low"], gap["high"]) == (
                pytest.approx(expected)
            )
            assert (gap["count"], gap["groups"]) == (40, 20)
            assert view["gap_reason"] is None
        # 番号からも同じ差を求められる
        response = client.post("/api/measurements/answer", json={
            "question": question, "other": number,
            "measurement": view["measurement"]["id"],
        })
        assert response.json()["gap"] == gap

    # 相手を渡さなければ差は無く, 使ってよいかの答えは渡したときと同じ
    plain = post(client, new, evaluation, question=USABLE)
    assert plain["gap"] is None and plain["gap_reason"] is None
    asked = post(client, new, evaluation, question=USABLE, other_bundle=old)
    assert asked["answer"] == plain["answer"]
    assert "今のやり方より良い" in asked["answer"]["reasons"][0]


def test_gap_that_cannot_be_made(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    測り方の違う結果と, 両方で測れた件の無い結果とは差を求めずに理由を返し,
    信頼区間だけを出せなければ差と理由を返すことを確かめる関数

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
    # 件を見分ける列が違う結果
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    bundle = add_amount(client, tmp_path)
    evaluation = evaluation_of(csv)
    number = post(client, bundle, evaluation, id_column="x")[
        "measurement"
    ]["id"]
    view = post(client, bundle, evaluation, question=USABLE,
                other_measurement=number)
    assert view["gap"] is None
    assert view["gap_reason"] == measure_module.OTHER_SETTING.format(
        name="件を見分ける列"
    )
    assert view["answer"]["level"] == "unclear"

    # 測り方の違う今のやり方や簡単なやり方の番号では, 使ってよいかも答えない
    for rival in ("current", "simple"):
        response = client.post("/api/measurements/answer", json={
            "question": USABLE, "measurement": view["measurement"]["id"],
            rival: number,
        })
        assert response.json()["answer"] is None
        assert "件を見分ける列が違う" in response.json()["answer_reason"]

    # 学習に使った件を外すと, 両方で測れた件が残らない 2 つのモデル
    trains = [amount_rows(12)[["x", "y"]] + shift
              for shift in (1000.0, 2000.0)]
    first, second = (
        add_model(client, tmp_path, f"学習 {place}", rows,
                  {"target": "y", "task": "regression"}, [[1.0]], [0.0],
                  AMOUNT_TABLE)
        for place, rows in enumerate(trains)
    )
    pd.concat(trains).to_csv(csv, index=False)
    apart = post(client, first, evaluation, other_bundle=second)
    assert apart["measurement"]["metrics"][0]["count"] == 12
    assert apart["other"]["measurement"]["metrics"][0]["count"] == 12
    assert apart["gap"] is None
    assert "共通して測れた件がありません。" in apart["gap_reason"]

    # 1 件だけでは, 差は分かっても信頼区間を出せない
    amount_rows(1).to_csv(csv, index=False)
    wide = add_amount(client, tmp_path, "ずれ", 3.0)
    single = post(client, bundle, evaluation, other_bundle=wide)
    gap = single["gap"]
    assert gap["value"] == pytest.approx(1.0 - 4.0)
    assert gap["low"] is None and gap["high"] is None and gap["reason"]
    assert single["gap_reason"] is None


def test_hardest_simple_when_higher_is_better(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    大きいほど良い指標では, 値の大きい方の簡単なやり方と比べることを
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
    frame = class_rows()
    frame["label"] = np.where(frame["x"] < 45, "no", "yes")
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    table = [{**CLASS_TABLE[0], "trivial_answer": answer}
             for answer in ("yes", "no")]
    bundle = add_class(client, tmp_path, table=table)
    view = post(client, bundle, evaluation_of(csv, "accuracy", "higher"))
    simple = view["simple"]["measurement"]
    assert simple["subject"]["answer"] == "no"
    assert simple["metrics"][0]["value"] == pytest.approx(0.75)


def test_reads_and_deletes_by_number(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    番号で読むと 1 件ごとの数も返り, 消すと無くなり, 推論の結果の一覧には
    出ないことを確かめる関数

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
    amount_rows().to_csv(csv, index=False)
    bundle = add_amount(client, tmp_path)
    view = post(client, bundle, evaluation_of(csv))["measurement"]
    assert "items" not in view
    content = client.get(f"/api/measurements/{view['id']}").json()
    items = content.pop("items")
    assert len(items) == 40
    # (x = 0 の正解は -1)
    assert items[0] == {"id": "0", "groups": {}, "at": None,
                        "values": {"mae": [1.0, 1.0]}}
    assert content == {key: value for key, value in view.items()
                       if key not in ("id", "notes")}
    assert client.get("/api/results").json() == []

    # 無い番号と, 番号の形でない名前と, 測った結果を置く場所の外を指す番号
    kept = kept_in(client)
    for place in (kept.parent / "secret.json", kept / "abc.json"):
        shutil.copy(kept / f"{view['id']}.json", place)
    for name in ("0" * 32, "abc", "..%2Fsecret", "..\\secret"):
        assert client.get(f"/api/measurements/{name}").status_code == 404
        assert client.delete(f"/api/measurements/{name}").status_code == 404
    for given in ({"measurement": "../secret"},
                  {"measurement": view["id"], "other": "../secret"}):
        response = client.post("/api/measurements/answer",
                               json={"question": USABLE, **given})
        assert response.status_code == 404
    assert client.delete(
        f"/api/measurements/{view['id']}"
    ).status_code == 204
    assert client.get(f"/api/measurements/{view['id']}").status_code == 404


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"method": "moving"}, "何期か先の数を予測する推論パッケージだけ"
         "です。"),
        ({"method": "human"}, "「人の目」です。今は「固定のデータ」か「時間"
         "とともに進むデータ」で測る評価だけ"),
        ({"method": None}, "評価の形が違います。"),
        ({"data": {}}, "データの場所 (data.source) がありません。"),
        ({"data": {"source": " "}}, "データの場所 (data.source) が"),
        ({"data": None}, "データの場所 (data.source) がありません。"),
        ({"data": {"source": "/無い/rows.csv"}}, "/無い/rows.csv がありま"
         "せん。"),
        ({"metric": {"name": "segment_error", "better": "lower"}},
         "代わりに mae、rmse を選んでください。"),
        ({"metric": {"name": "si_sdr", "better": "higher"}},
         "代わりに mae、rmse を選んでください。"),
        ({"guards": [{"name": "r2", "better": "higher", "line": 0.5}]},
         "代わりに rmse、mae を選んでください。"),
    ],
)
def test_refuses_evaluation(
    client: TestClient, tmp_path: Path,  # noqa: F811
    change: dict[str, Any], reason: str
) -> None:
    """
    測れない評価を, 理由を付けて断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    change: dict[str, Any]
        評価の変える項目
    reason: str
        理由に入る文

    Returns
    ----------
    None
    """
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    bundle = add_amount(client, tmp_path)
    evaluation = {**evaluation_of(csv), **change}
    assert reason in refused(client, bundle, evaluation)


def test_refuses_bundle_that_cannot_be_measured(
    client: TestClient, tmp_path: Path,  # noqa: F811
    group_files: tuple[Path, Path]  # noqa: F811
) -> None:
    """
    1 件に 1 つの正解が無い種類の推論パッケージを, 理由を付けて断ることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    group_files: tuple[Path, Path]
        群分けの推論パッケージと, 新しい行の表

    Returns
    ----------
    None
    """
    path, table = group_files
    bundle = register(client, path)["id"]
    assert "この種類の推論パッケージは、まだ評価で測れません。" in refused(
        client, bundle, evaluation_of(table)
    )


def test_refuses_options_that_are_not_names(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    読み込みの設定が名前と値の組でない評価を断り, 正しい設定は使うことを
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
    amount_rows().to_csv(csv, index=False, encoding="utf-16")
    problem = amount_problem(tmp_path, {"type": "column", "column": "guess"})
    bundle = add_amount(client, tmp_path, problem=problem)
    assert refused(client, bundle, evaluation_of(
        csv, options=["utf-16"]
    )) == measure_module.BAD_OPTIONS
    view = post(client, bundle, evaluation_of(
        csv, options={"encoding": "utf-16"}
    ))
    for name in ("current", "simple"):
        assert view[name]["reason"] is None


def test_refuses_question_before_measuring(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    問いの形が違うか, 比べる相手の渡し方が違うときは, 測る前に断ることを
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
    amount_rows().to_csv(csv, index=False)
    bundle = add_amount(client, tmp_path)
    evaluation = evaluation_of(csv)
    assert "問いの形が違います。" in refused(
        client, bundle, evaluation, question={**USABLE, "line": "3"}
    )
    assert "比べる相手の推論パッケージか" in refused(
        client, bundle, evaluation, question=CHOOSE
    )
    assert "どちらか 1 つにしてください。" in refused(
        client, bundle, evaluation, question=CHOOSE, other_bundle=bundle,
        other_measurement="0" * 32
    )
    for more in ({"other_bundle": "無い"}, {"other_measurement": "0" * 32}):
        response = client.post(
            f"/api/bundles/{bundle}/measure",
            json={"evaluation": evaluation, "question": CHOOSE, **more}
        )
        assert response.status_code == 404
    assert client.post(
        "/api/bundles/nothing/measure", json={"evaluation": evaluation}
    ).status_code == 404
    assert saved(client) == []


def test_other_bundle_that_cannot_be_measured(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    比べる推論パッケージを測れなくても, 測れた結果を返し, 相手は理由に
    することを確かめる関数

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
    amount_rows().to_csv(csv, index=False)
    amounts = add_amount(client, tmp_path)
    classes = add_class(client, tmp_path)
    view = post(client, amounts, evaluation_of(csv), question=CHOOSE,
                other_bundle=classes)
    assert view["measurement"]["metrics"][0]["value"] is not None
    assert view["other"]["measurement"] is None
    assert "代わりに accuracy" in view["other"]["reason"]
    assert view["answer"] is None
    assert view["answer_reason"] == (
        "比べる相手を測れなかったので、答えを出せません。"
    )
    assert view["gap"] is None
    assert view["gap_reason"] == (
        "比べる相手を測れなかったので、差を求められません。"
    )


@pytest.mark.parametrize(
    ("current", "set_aside", "reason"),
    [
        (None, False, "「今のやり方をデータでどう書きますか」に答えて"),
        ({"type": "column", "column": "past"}, False, "past"),
        ({"type": "lag", "periods": 1}, False, None),
        ({"type": "mean", "periods": 3}, False, None),
        ({"type": "lag", "periods": 1}, True, measure_module.ASIDE_CURRENT),
        ({"type": "mean", "periods": 3}, True, measure_module.ASIDE_CURRENT),
        ({"type": "column", "column": "guess"}, True, None),
        ({"type": "lag", "periods": 99}, False, ""),
    ],
)
def test_amount_current(
    client: TestClient, tmp_path: Path,  # noqa: F811
    current: Optional[dict[str, Any]], set_aside: bool,
    reason: Optional[str]
) -> None:
    """
    量の今のやり方を, 作れるときは測り, 作れないときは測ったことにせず理由を
    返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    current: Optional[dict[str, Any]]
        問題に書いた今のやり方
    set_aside: bool
        取り分けた評価の行か
    reason: Optional[str]
        理由に入る文 (測れるなら None)

    Returns
    ----------
    None
    """
    frame = amount_rows()
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    problem = amount_problem(tmp_path, current)
    bundle = add_amount(client, tmp_path, problem=problem)
    view = post(client, bundle, evaluation_of(csv), question=USABLE,
                set_aside=set_aside)
    found = view["current"]
    assert view["simple"]["reason"] is None
    if reason is not None:
        assert found["measurement"] is None
        assert found["reason"] and reason in found["reason"]
        assert found["reason"].endswith("。")
        # (モデルと, 簡単なやり方の 2 つの候補)
        assert len(saved(client)) == 3
        return

    # 前の期の値が無い最初の行は作れず, 比べていないことを知らせる
    assert found["reason"] is None
    kind = (current or {})["type"]
    expected = {
        "column": frame["guess"], "lag": frame["y"].shift(1),
        "mean": frame["y"].shift(1).rolling(3, min_periods=1).mean(),
    }[kind]
    main = found["measurement"]["metrics"][0]
    assert main["value"] == pytest.approx(
        (expected - frame["y"]).abs().mean()
    )
    lost = 0 if kind == "column" else 1
    assert found["measurement"]["left_out"]["failed"] == lost
    assert found["measurement"]["notes"] == ([
        "モデルが測れた 40 行のうち 1 行は、答えを作れなかったので比べていま"
        "せん。"
    ] if lost else [])


def test_lead_current_is_not_made(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    先の期を当てるモデルでは, 決める日に分からない値で今のやり方を作らない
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
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    problem = amount_problem(tmp_path, {"type": "lag", "periods": 1})
    bundle = add_amount(client, tmp_path, problem=problem, recipe={"steps": [
        {"op": "lead", "horizon": 2, "time": "day", "freq": "1D"},
        {"op": "drop_missing"},
        {"op": "drop_columns", "columns": ["day", "member", "guess"]},
    ]})
    view = post(client, bundle, evaluation_of(csv))
    assert view["current"] == {
        "measurement": None, "reason": measure_module.LEAD_CURRENT
    }
    assert view["simple"]["reason"] is None


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({}, None),
        ({"current": {"type": "column", "column": "past"}},
         "今のやり方の列「past」が評価のデータにありません。"),
        ({"positive": None}, measure_module.CLASS_CURRENT),
        ({"called": "たぶん"}, measure_module.NO_CURRENT_ROWS),
    ],
)
def test_class_current(
    client: TestClient, tmp_path: Path,  # noqa: F811
    change: dict[str, Any], reason: Optional[str]
) -> None:
    """
    分類の今のやり方を, 行動したかの列から作れるときだけ測ることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    change: dict[str, Any]
        問題と評価のデータの変える所
    reason: Optional[str]
        理由 (測れるなら None)

    Returns
    ----------
    None
    """
    frame = class_rows()
    frame["called"] = change.pop("called", frame["called"])
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    current = {"type": "column", "column": "called"}
    problem = class_problem(tmp_path, current)
    bundle = add_class(client, tmp_path, problem=problem)
    # 推論につないだ後に, 問題の答えが変わることもある
    class_problem(tmp_path, **{"current": current, **change})
    view = post(client, bundle, evaluation_of(csv, "accuracy", "higher"))
    assert view["current"]["reason"] == reason
    assert (view["current"]["measurement"] is None) == (reason is not None)
    # 使わない陽性のクラスは残さない
    assert view["measurement"]["subject"]["reading"]["positive"] is None


def test_simple_needs_training_table(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    いつも同じ答えを返すとしたら何を答えるかが分からないときは, 簡単な
    やり方を測ったことにせず理由を返すことを確かめる関数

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
    class_rows().to_csv(csv, index=False)
    evaluation = evaluation_of(csv, "accuracy", "higher")
    problem = class_problem(tmp_path, {"type": "column", "column": "called"})
    bare = add_class(client, tmp_path, "表なし", table=None, problem=problem)
    view = post(client, bare, evaluation, question=USABLE)
    assert view["simple"]["reason"] == measure_module.NO_SIMPLE
    assert view["current"]["reason"] is None
    # 形の崩れた表 (曲線) は, 学習の直後の判定と同じく使わない
    broken = add_class(client, tmp_path, "壊れた表", problem=problem)
    path = next((tmp_path / "壊れた表").rglob("trivial_test.json"))
    data = json.loads(path.read_text(encoding="utf-8"))
    curve = {**data, "kind": "curve", "x": data["columns"][0]}
    path.write_text(json.dumps(curve), encoding="utf-8")
    view = post(client, broken, evaluation, question=USABLE)
    missed = {"measurement": None, "reason": measure_module.BROKEN}
    assert view["simple"] == {**missed, "candidates": []}
    assert view["current"] == missed


def test_loss_needs_chances(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    主な項目が loss なら, クラスだけを答えるやり方は測れない理由を返し,
    モデルは測ることを確かめる関数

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
    class_rows().to_csv(csv, index=False)
    problem = class_problem(tmp_path, {"type": "column", "column": "called"})
    bundle = add_class(client, tmp_path, problem=problem)
    view = post(client, bundle, evaluation_of(csv, "loss"))
    assert view["measurement"]["metrics"][0]["value"] > 0
    for name in ("simple", "current"):
        assert view[name]["measurement"] is None
        assert "loss では測れません" in view[name]["reason"]


def test_positive_class(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    再現率の陽性のクラスを, 渡した値, 問題の当たりのクラス, 推論パッケージ
    の決め方の順に決め, 分からなければ断ることを確かめる関数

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
    class_rows().to_csv(csv, index=False)
    evaluation = evaluation_of(csv, "recall", "higher")
    alone = add_class(client, tmp_path, "問題なし")
    assert "陽性のクラス (positive)" in refused(client, alone, evaluation)
    problem = class_problem(tmp_path, None)
    linked = add_class(client, tmp_path, "問題あり", problem=problem)

    def positive(view: dict[str, Any]) -> str:
        found: str = view["measurement"]["subject"]["reading"]["positive"]
        return found

    first = post(client, linked, evaluation)
    assert positive(first) == "yes"
    second = post(client, linked, evaluation, positive="no")
    assert positive(second) == "no"
    # 要らない指標だけなら, 渡しても同じ測り方なので同じ結果になる
    plain = evaluation_of(csv, "accuracy", "higher")
    assert post(client, linked, plain, positive="no") == post(
        client, linked, plain
    )

    # 陽性のクラスが違う結果どうしは比べない. 推論パッケージを渡したときは,
    # 今回と同じ陽性のクラスで測る
    compared = post(client, linked, evaluation, question=CHOOSE,
                    other_measurement=second["measurement"]["id"])
    assert compared["answer"] is None
    assert compared["answer_reason"].startswith("陽性のクラスが違う")
    together = post(client, linked, evaluation, question=CHOOSE,
                    other_bundle=alone)
    assert positive(together["other"]) == "yes"
    assert together["answer"] is not None

    # 推論パッケージの結論の決め方
    path = Path(client.get(f"/api/bundles/{alone}").json()["path"])
    info = yaml.safe_load((path / "inference.yaml").read_text("utf-8"))
    info["conclusion"] = {"positive": "no", "threshold": 0.5}
    (path / "inference.yaml").write_text(
        yaml.safe_dump(info, allow_unicode=True), encoding="utf-8"
    )
    assert positive(post(client, alone, evaluation)) == "no"


def test_groups_come_from_training(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    まとまりの列を, 渡した値, 学習のときの分け方, 問題の答えの順に決め, 件を
    見分ける列が違う結果とは比べないことを確かめる関数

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
    frame = amount_rows()
    frame["shop"] = [f"s{place // 8}" for place in range(len(frame))]
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    evaluation = evaluation_of(csv)

    def counted(view: dict[str, Any]) -> tuple[str, int]:
        found = view["measurement"]
        return (found["subject"]["reading"]["group_column"],
                found["metrics"][0]["groups"])

    split = {"method": "group", "column": "member", "valid": 0.2, "seed": 0}
    grouped = add_amount(client, tmp_path, "分けた", recipe={"split": split})
    assert counted(post(client, grouped, evaluation)) == ("member", 20)
    plain = add_amount(client, tmp_path, "分けない")
    assert counted(post(client, plain, evaluation)) == (None, 40)
    problem = amount_problem(tmp_path, None, group_column="member")
    linked = add_amount(client, tmp_path, "問題", problem=problem)
    assert counted(post(client, linked, evaluation)) == ("member", 20)
    given = post(client, linked, evaluation, group_column="shop")
    assert counted(given) == ("shop", 5)
    assert given["simple"]["measurement"]["metrics"][0]["groups"] == 5

    # 件を見分ける列
    frame["code"] = [f"c{place}" for place in range(len(frame))]
    frame.to_csv(csv, index=False)
    first = post(client, plain, evaluation)["measurement"]["id"]
    named = post(client, plain, evaluation, id_column="code",
                 question=CHOOSE, other_measurement=first)
    content = client.get(
        f"/api/measurements/{named['measurement']['id']}"
    ).json()
    assert content["items"][3]["id"] == "c3"
    assert named["answer_reason"].startswith("件を見分ける列が違う")


def test_target_column(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    目的変数が 2 つのモデルは全てで測って比べる相手を作らず, 1 つ選べば
    相手も測ることと, 正解の列が違う結果を比べないことを確かめる関数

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
    frame = amount_rows().assign(z=lambda table: table["x"] * 2)
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    train = frame.assign(x=frame["x"] + 500.0)
    bundle = add_model(
        client, tmp_path, "2 つ", train, {
            "target": "y", "targets": ["y", "z"], "task": "regression",
            "steps": [{"op": "drop_columns", "columns": [
                "day", "member", "guess"
            ]}],
        }, [[1.0], [2.0]], [0.0, 1.0]
    )
    evaluation = evaluation_of(csv)
    both = post(client, bundle, evaluation)
    assert both["measurement"]["subject"]["reading"]["targets"] == ["y", "z"]
    errors = [(frame["x"] - frame["y"]).abs().mean(), 1.0]
    assert both["measurement"]["metrics"][0]["value"] == pytest.approx(
        np.mean(errors)
    )
    for name in ("current", "simple"):
        assert both[name]["reason"] == measure_module.MANY_TARGETS
    one = post(client, bundle, evaluation, target="z", question=CHOOSE,
               other_measurement=both["measurement"]["id"])
    assert one["measurement"]["metrics"][0]["value"] == pytest.approx(1.0)
    assert one["answer_reason"].startswith("正解の列が違う")
    assert "目的変数ではありません" in refused(
        client, bundle, evaluation, target="guess"
    )


def test_encoded_classes(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    クラスを番号に変えて学習した推論パッケージでも, 今のやり方と簡単な
    やり方を, 評価のデータに書いてある名前で測ることを確かめる関数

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
    frame = class_rows()
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    problem = class_problem(tmp_path, {"type": "column", "column": "called"},
                            "1")
    table = [{**CLASS_TABLE[0], "trivial_answer": "0"}]
    bundle = add_class(client, tmp_path, table=table, problem=problem,
                       recipe={"steps": [
                           {"op": "drop_columns", "columns": ["called"]},
                           {"op": "label_encode", "columns": ["label"]},
                       ]})
    view = post(client, bundle, evaluation_of(csv, "accuracy", "higher"))
    called = np.where(frame["called"] == "済", "yes", "no")
    for name, expected in (("current", called), ("simple", "no")):
        assert view[name]["reason"] is None
        value = view[name]["measurement"]["metrics"][0]["value"]
        assert value == pytest.approx((frame["label"] == expected).mean())


def add_split(
    api: TestClient, root: Path, csv: Path, problem: Optional[str] = None
) -> str:
    """
    0 と 1 の列を「0 なら 1」に分けて学習した推論パッケージを登録し, 分ける
    前の値とも分けた後の値とも読める評価のデータを書く関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        一時ディレクトリ
    csv: Path
        評価のデータの場所
    problem: Optional[str] = None
        つなぐ問題の識別子 (つながないなら None)

    Returns
    ----------
    bundle: str
        登録の識別子
    """
    frame = class_rows().assign(label=lambda table: (table["x"] < 30) * 1)
    frame.to_csv(csv, index=False)
    train = frame.assign(x=frame["x"] + 500.0)
    bundle = add_model(
        api, root, "分けた", train, {
            "target": "label", "task": "classification", "steps": [
                {"op": "drop_columns", "columns": ["called"]},
                {"op": "condition", "column": "label", "compare": "==",
                 "value": 0, "name": "label"},
            ],
        }, [[0.0], [1.0]], [0.0, -29.5], CLASS_TABLE, problem
    )

    return bundle


def test_limits_and_notes(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    学習に無い種類の正解と, 分けた後の値として読んだことと, 学習に使った件
    を知らせることを確かめる関数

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
    # 学習に無い種類は, 名前ごとの数を足して 1 つの数にする
    frame = class_rows()
    frame.loc[[0, 1], "label"] = "保留"
    frame.loc[2, "label"] = "不明"
    csv = tmp_path / "rows.csv"
    frame.to_csv(csv, index=False)
    bundle = add_class(client, tmp_path)
    view = post(client, bundle, evaluation_of(csv, "accuracy", "higher"),
                question=USABLE)
    assert view["measurement"]["unknown_labels"] == 3
    assert any("種類の件が 3 行" in text for text in view["answer"]["limits"])

    # 0 と 1 の列を「0 なら 1」に分けて学習した推論パッケージ
    split = add_split(client, tmp_path, csv)
    evaluation = evaluation_of(csv, "accuracy", "higher")
    told = post(client, split, evaluation)["measurement"]
    assert told["subject"]["split_target"] is True
    assert told["notes"] == [measure_module.SPLIT_NOTE.format(name="label")]
    # 取り分けた行は, 分けた後の値で書いてあると分かっている
    aside = post(client, split, evaluation, set_aside=True)["measurement"]
    assert aside == {**told, "notes": []}
    for flag, view in ((False, told), (True, aside)):
        response = client.post("/api/measurements/answer", json={
            "measurement": told["id"], "set_aside": flag
        })
        assert response.json()["measurement"] == view

    # モデルが予測できなかった件は, 今のやり方の文では知らせない
    rows = amount_rows()
    rows.loc[3, "x"] = np.nan
    rows.to_csv(csv, index=False)
    blank = post(client, add_amount(client, tmp_path), evaluation_of(csv),
                 question=USABLE)
    assert blank["measurement"]["left_out"]["failed"] == 1
    assert blank["measurement"]["notes"] == []


@pytest.mark.parametrize("set_aside, head", [
    (False, "正解の列「label」の値と当たりのクラス「1」は、"),
    # 取り分けた行の正解は分けた後の値でも, 答えたクラスがどちらの値かは
    # 分からない
    (True, "当たりのクラス「1」は、"),
])
def test_split_class_note(
    client: TestClient, tmp_path: Path,  # noqa: F811
    set_aside: bool, head: str
) -> None:
    """
    当たりのクラスを数える指標では, 答えたクラスが分ける前の値とも分けた後の
    値とも読めることと, 直し方を知らせることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    set_aside: bool
        問題のデータから取り分けた評価の行か
    head: str
        通知の文の始まり

    Returns
    ----------
    None
    """
    csv = tmp_path / "rows.csv"
    split = add_split(client, tmp_path, csv,
                      class_problem(tmp_path, None, "1"))
    view = post(client, split, evaluation_of(csv, "recall", "higher"),
                set_aside=set_aside)["measurement"]
    note, = view["notes"]
    assert note.startswith(head)
    assert "分ける前の「1」を当たりと答えていたら、逆のクラスを" in note


def test_learned_rows(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    学習に使った件を外して測ることと, 照らし合わせられなければ答えの限界に
    書くことを確かめる関数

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
    bundle = add_amount(client, tmp_path)
    learned = pd.read_csv(tmp_path / "量" / "train.csv")
    csv = tmp_path / "rows.csv"
    pd.concat([amount_rows(), learned]).to_csv(csv, index=False)
    evaluation = evaluation_of(csv)
    view = post(client, bundle, evaluation, question=USABLE)
    assert view["measurement"]["left_out"]["learned"] == len(learned)
    assert view["measurement"]["metrics"][0]["count"] == 40
    assert view["measurement"]["learned_checked"] is True
    # 学習しないやり方は全ての件で測って残し, モデルが測れた件で比べる. 照ら
    # し合わせは関係が無い
    simple = view["simple"]["measurement"]
    assert simple["metrics"][0]["count"] == 40
    assert simple["learned_checked"] is None
    kept = client.get(f"/api/measurements/{simple['id']}").json()
    assert kept["metrics"][0]["count"] == 40 + len(learned)

    path = Path(client.get(f"/api/bundles/{bundle}").json()["path"])
    for file in path.rglob("*learned*"):
        file.unlink()
    view = post(client, bundle, evaluation, question=USABLE)
    assert view["measurement"]["learned_checked"] is False
    assert any("学習に使った件が混ざっていないか" in text
               for text in view["answer"]["limits"])
