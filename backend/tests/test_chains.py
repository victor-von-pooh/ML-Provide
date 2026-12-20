import hashlib
import json
import os
import shutil
import time
from datetime import datetime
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
from ml_found import write_experiment_name
from ml_modelcontrol import build_model
from test_api import client, linear_spec  # noqa: F401
from verdict_helpers import BAD_ROW, write_evaluation

from ml_provide import aheads, api, chains

# 段に分けた問題の識別子
PROBLEM_ID = "0123456789ab"

# 課題に 1 つの答え
COMMON = {
    "issue.owner": "自分",
    "issue.pain": "傘を持っていくかを毎回迷う",
    "issue.current": "前の日の天気予報を見て決める",
    "issue.kpi.name": "傘の判断を外した日の割合",
    "issue.kpi.better": "lower",
    "decomposition": [{"cause": "先の天気が分からない",
                       "lever": "先の状態から傘が要るかを決める",
                       "ml": True}],
    "action.what": "折り畳み傘を持っていくか",
    "action.who": "自分",
    "action.when": "前の夜",
    "ml.use": True,
    "ml.reason": "先の降水を今のやり方で追えない",
    "verification.method": "backtest",
    "verification.backtest": "過去 1 年で外れの割合を比べる",
    "verification.success": "外れの割合が今のやり方より小さい",
    "operation.review": "月に 1 回",
    "operation.approver": "自分",
    "operation.stop": "外れが増えたら止める",
    "operation.remeasure": "月に 1 回",
}

# 1 段目 (雨の量の回帰) の答え
WEATHER = {
    "ml.parts.0.role": "predict", "ml.parts.0.unit": "row",
    "ml.parts.0.output": "value", "ml.parts.0.target.source": "column",
    "ml.parts.0.target.kind": "column", "ml.parts.0.method": "scratch",
    "information.columns": ["a", "b", "c", "rain", "label"],
    "ml.parts.0.task": "regression",
    "ml.parts.0.target.column": "rain",
    "information.known": ["a", "b"],
    "information.unknown": ["c", "label"],
    "ml.parts.0.what": "雨の量",
    "ml.parts.0.item": "日ごとの 1 行",
    "ml.parts.0.baseline": "前の日と同じ",
    "ml.parts.0.evaluation.metric": "mae",
    "ml.parts.0.evaluation.link": "雨の量の誤差が小さいほど判断が当たる",
}

# 2 段目 (傘が要るかの分類) の答え
UMBRELLA = {
    "ml.parts.1.role": "predict", "ml.parts.1.unit": "row",
    "ml.parts.1.output": "class", "ml.parts.1.target.source": "column",
    "ml.parts.1.target.kind": "column", "ml.parts.1.method": "scratch",
    "ml.parts.1.information.columns": ["a", "b", "c", "rain", "label"],
    "ml.parts.1.task": "classification",
    "ml.parts.1.target.column": "label",
    "ml.parts.1.positive": "要る",
    "ml.parts.1.information.known": ["rain", "c"],
    "ml.parts.1.information.unknown": ["a", "b"],
    "ml.parts.1.from": [{"part": "天気", "output": "rain", "column": "rain"}],
    "ml.parts.1.what": "傘が要るか",
    "ml.parts.1.item": "日ごとの 1 行",
    "ml.parts.1.baseline": "予報で雨なら持っていく",
    "ml.parts.1.evaluation.metric": "accuracy",
    "ml.parts.1.evaluation.link": "判断の外れが減る",
    "action.part": "傘",
    "action.decision": {"type": "none"},
}


def write_data(root: Path, dated: bool = False) -> Path:
    """
    2 つの段で使う表を書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    dated: bool = False
        日ごとの日付の列 (date) を先頭に足すか

    Returns
    ----------
    csv: Path
        表の CSV ((date,) a, b, c, rain, label)
    """
    # 雨の量は a と b から, 傘は雨の量と c から
    rng = np.random.default_rng(0)
    rows = 40
    a, b, c = (rng.normal(size=rows) for _ in range(3))
    rain = a + 0.5 * b
    frame = pd.DataFrame({
        "a": a, "b": b, "c": c, "rain": rain,
        "label": np.where(rain + 0.1 * c > 0, "要る", "要らない"),
    })
    if dated:
        frame.insert(0, "date", pd.date_range(
            "2026-01-01", periods=rows
        ).strftime("%Y-%m-%d"))
    root.mkdir(parents=True, exist_ok=True)
    csv = root / "data.csv"
    frame.to_csv(csv, index=False)

    return csv


def write_part(
    project: Path, csv: Path, recipe: dict[str, Any], width: int,
    outputs: int
) -> dict[str, Path]:
    """
    段の学習のプロジェクトに, データセット, 定義, 重みの実験を置く関数

    Parameters
    ----------
    project: Path
        段の学習のプロジェクト
    csv: Path
        表の CSV
    recipe: dict[str, Any]
        データセットのレシピ
    width: int
        入力の列の数
    outputs: int
        出力の幅

    Returns
    ----------
    paths: dict[str, Path]
        dataset, spec, run の場所 (run は出力先の下)
    """
    # 実験は ML-Found と同じ出力先の下 (outputs/<名前>/<日付>/<時刻>)
    dataset = project / "dataset"
    export_dataset(load_data(csv), recipe, dataset)
    spec = project / "model.yaml"
    spec.write_text(yaml.safe_dump(linear_spec(width, outputs)),
                    encoding="utf-8")
    run = project / "outputs" / "exp" / "2026-01-01" / "00-00-00"
    run.mkdir(parents=True)
    torch.save(
        build_model(linear_spec(width, outputs), seed=0).state_dict(),
        run / "final_model.pt"
    )
    paths = {"dataset": dataset, "spec": spec, "run": run}

    return paths


def chained_problem(
    pathfinder: Path, root: Path, dated: bool = False, twice: bool = False,
    lagged: bool = False, read_c: bool = False
) -> dict[str, Any]:
    """
    段が 2 つの問題を保存場所に書き, 段ごとの学習のプロジェクトを記録する
    関数

    Parameters
    ----------
    pathfinder: Path
        ML-Pathfinder の保存場所
    root: Path
        学習のプロジェクトを置くディレクトリ
    dated: bool = False
        表に日付の列を足し, 天気の段を 3 日先の雨の量を当てる段にするか
    twice: bool = False
        傘の段も 1 日先を当てる段にするか (dated のときだけ)
    lagged: bool = False
        天気の段を前の日の a と b だけで当てる段にし, 傘の段を雨の量だけで
        当てる段にするか (dated のときだけ)
    read_c: bool = False
        傘の段に, 前の日の c も読ませるか (lagged のときだけ. 2 段目だけが
        lag で読む列を作るため)

    Returns
    ----------
    places: dict[str, Any]
        csv, weather, umbrella (段の場所の paths), problem (問題の設定)
    """
    # 段ごとの答え
    csv = write_data(root, dated)
    problem = ml_quest.new_problem("傘を持っていくか")
    for key, value in {**COMMON, **WEATHER}.items():
        problem = ml_quest.answer(problem, key, value)
    problem = ml_quest.add_part(problem, "傘")
    problem = ml_quest.answer(problem, "ml.parts.0.id", "天気")
    for key, value in UMBRELLA.items():
        problem = ml_quest.answer(problem, key, value)
    errors = [item for item in ml_quest.check(problem)
              if item["level"] == "error"]
    assert not errors, errors

    # 段ごとの学習のプロジェクトを記録
    # (日付があれば, 天気の段は正解を日付で 3 日先へずらす)
    ahead = [
        {"op": "lead", "horizon": 3, "time": "date", "freq": "1D"},
        {"op": "drop_missing"},
    ] if dated else []
    dates = ["date"] if dated else []
    lags = [
        {"op": "lag", "columns": ["a", "b"], "lags": [1], "time": "date",
         "freq": "1D"},
    ] if dated and lagged else []
    raw = ["a", "b"] if lags else []
    weather = write_part(root / "weather", csv, {
        "format_version": 1, "target": "rain", "task": "regression",
        "steps": [*lags, *ahead, *([
            {"op": "drop_columns", "columns": raw}
        ] if raw else []),
                  {"op": "drop_columns", "columns": ["c", "label", *dates]},
                  {"op": "standardize", "columns": "auto"}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, 2, 1)
    own = [
        {"op": "lag", "columns": ["c"], "lags": [1], "time": "date",
         "freq": "1D"},
    ] if lags and read_c else []
    umbrella = write_part(root / "umbrella", csv, {
        "format_version": 1, "target": "label", "task": "classification",
        "steps": [*own, *([
            {"op": "lead", "horizon": 1, "time": "date", "freq": "1D"},
            {"op": "drop_missing"},
        ] if dated and twice else []),
                  {"op": "drop_columns",
                   "columns": ["a", "b", *dates, *(["c"] if raw else [])]},
                  {"op": "standardize", "columns": "auto"}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, 2 if own or not raw else 1, 2)
    # (雛形の config を書かないので, 記録の場所だけを段に書く)
    for part, place in zip(problem["ml"]["parts"],
                           (root / "weather", root / "umbrella"),
                           strict=True):
        part["project"] = {"path": str(place.resolve())}
    folder = pathfinder / "problems" / PROBLEM_ID
    folder.mkdir(parents=True)
    ml_quest.save_problem(problem, folder / "problem.yaml")
    places = {"csv": csv, "weather": weather, "umbrella": umbrella,
              "problem": problem}

    return places


def create_part(
    client: TestClient, name: str, paths: dict[str, Path]  # noqa: F811
) -> str:
    """
    段の重みの実験から推論パッケージを作る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str
        推論パッケージの名前
    paths: dict[str, Path]
        write_part の場所

    Returns
    ----------
    bundle_id: str
        作った推論パッケージの id
    """
    response = client.post("/api/bundles/create", json={
        "name": name, "spec": str(paths["spec"]),
        "dataset": str(paths["dataset"]), "weights": str(paths["run"]),
    })
    assert response.status_code == 201, response.text
    bundle_id = str(response.json()["id"])

    return bundle_id


@pytest.fixture
def chained(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> dict[str, Any]:
    """
    段に分けた問題と, 段ごとの推論パッケージを用意する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    setup: dict[str, Any]
        csv, weather と umbrella (推論パッケージの id), earlier (傘の段の学習の
        プロジェクトから先に作った推論パッケージの id)
    """
    places = chained_problem(pathfinder_home, tmp_path / "projects")
    earlier = create_part(client, "前の傘の推論パッケージ", places["umbrella"])
    weather = create_part(client, "天気の推論パッケージ", places["weather"])
    umbrella = create_part(client, "傘の推論パッケージ", places["umbrella"])
    setup = {"csv": places["csv"], "weather": weather,
             "umbrella": umbrella, "earlier": earlier}

    return setup


def test_chain_choices(
    client: TestClient, chained: dict[str, Any]  # noqa: F811
) -> None:
    """
    段ごとに, 段の学習のプロジェクトから作った推論パッケージを最後に登録したものから
    選んでおくことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ

    Returns
    ----------
    None
    """
    # 一覧と段のつなぎ
    listed = client.get("/api/chains").json()
    assert listed == [{"id": PROBLEM_ID, "name": "傘を持っていくか",
                       "parts": ["天気", "傘"]}]
    view = client.get(f"/api/chains/{PROBLEM_ID}").json()
    assert view["final"] == "傘"
    assert view["decision"] is None
    weather, umbrella = view["parts"]
    assert weather["outputs"] == ["rain"]
    assert umbrella["inputs"] == [
        {"part": "天気", "output": "rain", "column": "rain"}
    ]

    # 傘の段の学習のプロジェクトからは 2 つ. 後に登録したものが既定で先頭.
    # ほかの段 (天気) の推論パッケージは候補にしない (天気の段にも傘の段の
    # 推論パッケージは並べない)
    assert weather["selected"] == chained["weather"]
    assert umbrella["selected"] == chained["umbrella"]
    assert [c["from_part"] for c in umbrella["choices"]] == [True, True]
    assert chained["weather"] not in [c["id"] for c in umbrella["choices"]]
    assert [c["id"] for c in weather["choices"]] == [chained["weather"]]

    # どの段のプロジェクトのものでもない推論パッケージ (他の場所にコピーして
    # 登録したもの) は, どちらの段にも「ほかの推論パッケージ」として並べる
    made = client.get("/api/bundles").json()
    place = next(e["path"] for e in made if e["id"] == chained["weather"])
    loose = Path(place).parent.parent / "elsewhere" / "inference"
    shutil.copytree(place, loose)
    added = client.post("/api/bundles", json={"path": str(loose)})
    assert added.status_code == 201, added.text
    view = client.get(f"/api/chains/{PROBLEM_ID}").json()
    for part in view["parts"]:
        assert part["choices"][-1] == {
            "id": added.json()["id"], "name": added.json()["name"],
            "from_part": False,
        }
    assert client.get("/api/chains/zzzz").status_code == 404


def test_single_part_is_not_chain(
    client: TestClient, pathfinder_home: Path  # noqa: F811
) -> None:
    """
    段が 1 つの問題は段をつないだ推論に使えないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    folder = pathfinder_home / "problems" / PROBLEM_ID
    folder.mkdir(parents=True)
    ml_quest.save_problem(ml_quest.new_problem("1 段"),
                          folder / "problem.yaml")
    assert client.get("/api/chains").json() == []
    response = client.get(f"/api/chains/{PROBLEM_ID}")
    assert response.status_code == 422
    assert "段に分けた問題ではありません" in response.json()["detail"]


def test_predict_chain(
    client: TestClient, chained: dict[str, Any], tmp_path: Path  # noqa: F811
) -> None:
    """
    前の段の予測を次の段の入力に入れて, 最後の段の結果を残すことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # ユーザーのファイルの rain は観測の値 (使われないこと)
    source = tmp_path / "new.csv"
    frame = pd.read_csv(chained["csv"]).head(5)
    frame["rain"] = 1000.0
    frame.loc[0, "a"] = np.nan
    frame["memo"] = "メモ"
    frame.to_csv(source, index=False)
    bundles = {"天気": chained["weather"], "傘": chained["umbrella"]}
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": bundles, "source": str(source),
    })
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["bundle_id"] == chained["umbrella"]
    assert view["chain"]["final"] == "傘"
    assert [p["bundle_id"] for p in view["chain"]["parts"]] == [
        chained["weather"], chained["umbrella"]
    ]
    # どの段でも使わなかった列のうち, 学習のデータに無かった列だけ (a と b
    # は 1 段目で, c は 2 段目で使う. 学習のデータに無い memo は残す)
    assert view["unused_columns"] == ["memo"]
    assert view["unused_checked"] is True
    # (既製の重みを使わない段だけなので, 重みのライセンスは空)
    assert view["licenses"] == []

    # 途中の段の表と, 最終の答え
    detail = client.get(f"/api/results/{view['id']}/chain").json()
    weather = detail["parts"][0]
    assert weather["id"] == "天気" and weather["total"] == 5
    predicted = [row["prediction"] for row in weather["rows"]]
    rows = client.get(f"/api/results/{view['id']}/rows").json()["rows"]
    assert [str(row["rain"]) != "1000.0" for row in rows[1:]] == [True] * 4
    assert float(rows[1]["rain"]) == pytest.approx(float(predicted[1]))
    # 前の段で予測できなかった行は, 確信度とクラスごとの確率も空
    assert rows[0]["status"] == "skipped"
    for column in ("confidence", "p:要る", "p:要らない"):
        assert rows[0][column] is None and rows[1][column] is not None
    answers = detail["answers"]
    assert [a["status"] for a in answers] == ["skipped"] + ["ok"] * 4
    assert answers[0]["reason"].startswith(
        "1 段目「天気」で予測できなかった行です。その段の理由: "
    )
    assert answers[0]["answer"] is None
    assert {a["answer"] for a in answers[1:]} <= {"要る", "要らない"}
    assert answers[1]["time"] is None

    # 入力のファイルを読み直す操作は断る
    for path in ("backtest", "explain", "remeasure"):
        refused = client.post(f"/api/results/{view['id']}/{path}", json={})
        assert refused.status_code == 400
        assert "段をつないだ結果" in refused.json()["detail"]


def test_list_results_chain(
    client: TestClient, chained: dict[str, Any], tmp_path: Path  # noqa: F811
) -> None:
    """
    結果の一覧が, 段をつないだ結果では詳細と同じ chain を返し, 最後の段の
    推論パッケージを単独で使った結果では null を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    source = tmp_path / "new.csv"
    pd.read_csv(chained["csv"]).head(5).to_csv(source, index=False)
    bundles = {"天気": chained["weather"], "傘": chained["umbrella"]}
    chain = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": bundles, "source": str(source),
    })
    assert chain.status_code == 201, chain.text
    single = client.post(
        f"/api/bundles/{chained['umbrella']}/predict",
        json={"source": str(source)},
    )
    assert single.status_code == 201, single.text

    # 同じ推論パッケージで絞っても, 段をつないだ結果を見分けられる
    listed = client.get(
        "/api/results", params={"bundle": chained["umbrella"]}
    ).json()
    by_id = {item["id"]: item for item in listed}
    assert set(by_id) == {chain.json()["id"], single.json()["id"]}
    detail = client.get(f"/api/results/{chain.json()['id']}").json()
    assert by_id[chain.json()["id"]]["chain"] == detail["chain"]
    assert detail["chain"]["final"] == "傘"
    assert by_id[single.json()["id"]]["chain"] is None
    # 手元の場所は入れない
    assert str(tmp_path) not in json.dumps(by_id[chain.json()["id"]]["chain"])


def test_list_results_problem(
    client: TestClient, chained: dict[str, Any], tmp_path: Path,  # noqa: F811
    pathfinder_home: Path
) -> None:
    """
    結果の一覧を問題で絞り込むと, 問題の結果だけを返し, 推論パッケージを
    作った段の名前を part に, 推論パッケージの種類を kind に入れることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    pathfinder_home: Path
        ML-Pathfinder の保存場所

    Returns
    ----------
    None
    """
    # 段をつないだ結果と, 段の推論パッケージを単独で使った結果
    source = tmp_path / "new.csv"
    pd.read_csv(chained["csv"]).head(5).to_csv(source, index=False)
    chain = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": chained["weather"], "傘": chained["umbrella"]},
        "source": str(source),
    })
    assert chain.status_code == 201, chain.text
    singles = {}
    for key in ("weather", "umbrella", "earlier"):
        made = client.post(
            f"/api/bundles/{chained[key]}/predict",
            json={"source": str(source)},
        )
        assert made.status_code == 201, made.text
        singles[key] = made.json()["id"]

    # 段をつないだ結果は null, 段の推論パッケージの結果はその段の名前
    # (同じ段の前の推論パッケージも)
    listed = client.get(
        "/api/results", params={"problem": PROBLEM_ID}
    ).json()
    parts = {item["id"]: item["part"] for item in listed}
    assert parts == {
        chain.json()["id"]: None, singles["weather"]: "天気",
        singles["umbrella"]: "傘", singles["earlier"]: "傘",
    }
    # kind は推論パッケージの一覧の description.kind と同じ
    kinds = {
        row["id"]: (row["description"] or {}).get("kind")
        for row in client.get("/api/bundles").json()
    }
    assert all(
        item["kind"] == kinds[item["bundle_id"]] for item in listed
    )
    assert any(item["kind"] is not None for item in listed)
    # 新しい順は絞り込まないときと同じ
    every = client.get("/api/results").json()
    assert [item["id"] for item in listed] == [
        item["id"] for item in every if item["id"] in parts
    ]
    # 問題を渡さなければ part は null
    assert all(item["part"] is None for item in every)

    # 推論パッケージでも絞り込める
    narrowed = client.get("/api/results", params={
        "problem": PROBLEM_ID, "bundle": chained["weather"]
    }).json()
    assert [item["id"] for item in narrowed] == [singles["weather"]]

    # 別の問題の段をつないだ結果は, 最後の段の推論パッケージがこの問題の
    # ものでも返さない. 方策パッケージの結果も返さない
    results_dir = tmp_path / "home" / "results"
    meta = yaml.safe_load(
        (results_dir / chain.json()["id"] / "result.yaml").read_text(
            encoding="utf-8"
        )
    )
    meta["chain"]["problem_id"] = "fedcba987654"
    (results_dir / "zz-other").mkdir()
    (results_dir / "zz-other" / "result.yaml").write_text(
        yaml.safe_dump(meta, allow_unicode=True), encoding="utf-8"
    )
    policy = tmp_path / "home" / "policy_results" / "zz-policy"
    policy.mkdir(parents=True)
    (policy / "policy_result.yaml").write_text(json.dumps({
        "format_version": 1, "policy_id": chained["weather"],
    }), encoding="utf-8")
    again = client.get(
        "/api/results", params={"problem": PROBLEM_ID}
    ).json()
    assert [item["id"] for item in again] == [item["id"] for item in listed]

    # 別の問題で絞り込むと, その問題の段をつないだ結果だけを返す. 形の
    # 違う識別子は 404
    other = client.get("/api/results", params={"problem": "fedcba987654"})
    assert other.status_code == 200
    assert [item["id"] for item in other.json()] == ["zz-other"]
    wrong = client.get("/api/results", params={"problem": "../x"})
    assert wrong.status_code == 404

    # 1 つの推論パッケージが 2 つの段に該当するときは, 後の段の名前
    file = pathfinder_home / "problems" / PROBLEM_ID / "problem.yaml"
    problem = ml_quest.load_problem(file)
    weather_project = problem["ml"]["parts"][0]["project"]
    problem["ml"]["parts"][1]["project"] = dict(weather_project)
    ml_quest.save_problem(problem, file)
    shared = {
        item["id"]: item["part"] for item in client.get(
            "/api/results", params={"problem": PROBLEM_ID}
        ).json()
    }
    assert shared[singles["weather"]] == "傘"


def test_predict_chain_missing(
    client: TestClient, chained: dict[str, Any], tmp_path: Path  # noqa: F811
) -> None:
    """
    足りない列と選んでいない段を, 段の名前を添えて断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 2 段目の c が無いファイル
    source = tmp_path / "new.csv"
    pd.read_csv(chained["csv"]).drop(columns=["c"]).to_csv(
        source, index=False
    )
    bundles = {"天気": chained["weather"], "傘": chained["umbrella"]}
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": bundles, "source": str(source),
    })
    assert response.status_code == 400
    assert response.json()["detail"].startswith(
        "2 段目「傘」の入力の列 c がありません"
    )

    # 選んでいない段と, つなぎの出力を予測しない推論パッケージ
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": chained["weather"]}, "source": str(chained["csv"]),
    })
    assert response.status_code == 400
    assert "2 段目「傘」の推論パッケージを選んでください" in response.json()["detail"]
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": chained["umbrella"], "傘": chained["umbrella"]},
        "source": str(chained["csv"]),
    })
    assert response.status_code == 400
    assert "1 段目「天気」の推論パッケージは rain を予測しません" in (
        response.json()["detail"]
    )


def test_experiments_of_parts(
    client: TestClient, chained: dict[str, Any]  # noqa: F811
) -> None:
    """
    段ごとの学習のプロジェクトの実験も, 問題の実験として絞れることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ

    Returns
    ----------
    None
    """
    # 推論パッケージの一覧の問題の識別子 (出どころで合う)
    rows = {row["id"]: row for row in client.get("/api/bundles").json()}
    for key in ("weather", "umbrella", "earlier"):
        assert rows[chained[key]]["problem_ids"] == [PROBLEM_ID]


def test_chain_progress(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    段に分けた問題の推論の進みを, 全ての段に推論パッケージがあるかで決める
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # どの段も学習していない間は, 前提が不足で最初の段の学習へ
    places = chained_problem(pathfinder_home, tmp_path / "projects")
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "blocked" and body["back"] == "train"
    assert body["next"] is None
    assert body["summary"].startswith("1 段目「天気」、2 段目「傘」の学習がまだ")

    # 天気の段を学習した後, 傘の段を学習していない間は, 前提が不足でなく
    # 未着手で, 推論でなく傘の段の学習へ (ML-Studio が渡す part は見ない)
    weather = create_part(client, "天気の推論パッケージ", places["weather"])
    body = client.get("/api/progress", params={
        "problem": PROBLEM_ID, "part": "天気"
    }).json()
    assert body["state"] == "none" and body["back"] is None
    assert body["next"] is None
    assert body["summary"] == (
        "2 段目「傘」の学習がまだ済んでいません。2 段目「傘」に切り替えて、学習"
        "してください。全ての段の学習が済むと、段をつないで推論できます。"
    )
    # 学習の残る段があるうちは, 自動の登録は何もしない
    again = client.post(f"/api/problems/{PROBLEM_ID}/bundle").json()
    assert again["created"] is False and again["bundle"] is None

    # 傘の段の実験が完了すれば, 推論パッケージがまだ無くても登録へ (天気
    # の段は書かない)
    (places["umbrella"]["run"] / "run.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "none" and "「傘」" in body["summary"]
    # 推論パッケージを持つ実験が無いので自動では登録できず, 推論パッケージの
    # 一覧で実験の一覧のダイアログを開く (段をつなぐ画面にボタンは無い)
    assert body["next"] == {
        "label": "実験の一覧から登録",
        "detail": "2 段目「傘」の学習の結果から推論パッケージを作ります。",
        "path": "/?add=experiments",
    }

    # 出力先に循環したリンクがあっても, ほかの実験は数える
    loop = places["umbrella"]["run"].parent / "loop"
    loop.symlink_to(loop)
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "none", body
    loop.unlink()

    # 完了の記録が無くても, 推論パッケージを持つ実験があれば登録へ
    (places["umbrella"]["run"] / "run.json").unlink()
    made = create_part(client, "傘の元", places["umbrella"])
    entry = client.get(f"/api/bundles/{made}").json()
    shutil.copytree(entry["path"], places["umbrella"]["run"] / "inference")
    assert client.delete(f"/api/bundles/{made}").status_code in (200, 204)
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "none" and "「傘」" in body["summary"]
    assert "「天気」" not in body["summary"]
    # 判定が赤でない実験は, 段階の頭を開くと自動で登録して段をつなぐ画面へ
    # 移るので, 行き先は段階の頭
    assert body["next"]["label"] == "段をつないで推論する"
    assert body["next"]["path"] is None

    # 赤の実験しか無ければ自動では登録せず, 判定を確認して選ぶよう実験の
    # 一覧のダイアログを指す
    bad = write_evaluation(
        places["umbrella"]["run"], "trivial_test", [BAD_ROW]
    )
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "none"
    assert body["next"] == {
        "label": "実験の一覧から登録",
        "detail": (
            "2 段目「傘」の学習した実験はどれも比べる相手を明らかに下回り"
            "ました。推論パッケージの一覧の「実験の一覧から登録」で判定を"
            "確認してから選びます。"
        ),
        "path": "/?add=experiments",
    }
    again = client.post(f"/api/problems/{PROBLEM_ID}/bundle").json()
    assert again["created"] is False and again["bundle"] is None
    bad.unlink()

    # 全ての段にあっても, 段をつないだ結果が無いうちは未着手で, 段を
    # つなぐ画面へ
    umbrella = create_part(client, "傘の推論パッケージ", places["umbrella"])
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "none" and body["back"] is None
    assert body["summary"] == (
        "全ての段に推論パッケージがありますが、まだ段をつないで推論して"
        "いません。"
    )
    assert body["next"]["label"] == "段をつないで推論する"
    assert body["next"]["path"] == f"/chains/{PROBLEM_ID}"

    # 段の推論パッケージを単独で使った結果は最終の答えでないので, まだ
    # 段をつなぐ画面を案内する
    source = tmp_path / "new.csv"
    pd.read_csv(places["csv"]).head(5).to_csv(source, index=False)
    single = client.post(
        f"/api/bundles/{umbrella}/predict", json={"source": str(source)}
    )
    assert single.status_code == 201, single.text
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "none"
    assert body["next"]["path"] == f"/chains/{PROBLEM_ID}"
    # 結果の無い none では, 自動の登録は何もしない
    again = client.post(f"/api/problems/{PROBLEM_ID}/bundle").json()
    assert again["created"] is False and again["bundle"] is None

    # 段をつないで推論すると, 最も新しい結果の画面 (結論の画面) を案内
    # する (文は要約で決まるので, 文は下の test_chain_progress_result で
    # 確認する)
    chain = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": weather, "傘": umbrella}, "source": str(source),
    })
    assert chain.status_code == 201, chain.text
    result_id = chain.json()["id"]
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "done"
    assert body["next"]["path"] == f"/results/{result_id}"


def test_chain_progress_retired_part(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    段に分けた問題で, 選べなくなった作り方 (既製のモデルをそのまま) の答えが
    残る段があれば, 問題の設定へ戻す blocked になり, 自動の登録も何もしない
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 傘の段 (2 段目) の作り方を古い値にする (答える関数は選べない作り方を
    # 断るので, 値を直接書く)
    places = chained_problem(pathfinder_home, tmp_path / "projects")
    problem = places["problem"]
    problem["ml"]["parts"][1]["method"] = "pretrained"
    ml_quest.save_problem(
        problem, pathfinder_home / "problems" / PROBLEM_ID / "problem.yaml"
    )

    # 天気の段に推論パッケージがあっても, 問題の設定を仕上げるよう案内する
    create_part(client, "天気の推論パッケージ", places["weather"])
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "blocked" and body["back"] == "problem"
    assert body["next"] is None
    assert "仕上" in body["summary"]
    again = client.post(f"/api/problems/{PROBLEM_ID}/bundle").json()
    assert again["created"] is False and again["bundle"] is None


def write_chain_result(
    tmp_path: Path, name: str, bundle_id: str, problem_id: Optional[str],
    value: Optional[float]
) -> None:
    """
    保存先に, 段をつないだ結果か推論パッケージを単独で使った結果の記録を
    置く関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        結果の識別子 (名前の大きい順が新しい順)
    bundle_id: str
        推論パッケージの識別子
    problem_id: Optional[str]
        段をつないだ問題の識別子 (None なら単独で使った結果)
    value: Optional[float]
        正解の列と比べた MAE (基準の 1.0 以上なら当てにならない.
        None なら要約を作れない結果)

    Returns
    ----------
    None
    """
    meta: dict[str, Any] = {"format_version": 1, "bundle_id": bundle_id}
    if problem_id is not None:
        meta["chain"] = {"problem_id": problem_id}
    if value is not None:
        meta.update({
            "task": "regression", "summary": {"predicted": 12},
            # (行ごとの差の標準偏差は 0.1. 差の平均の検定で判定する)
            "check": {"metric": "mae", "value": value, "baseline": 1.0,
                      "rows": 12, "diff_mean": value - 1.0, "diff_sd": 0.1},
        })
    place = tmp_path / "home" / "results" / name
    place.mkdir(parents=True)
    (place / "result.yaml").write_text(json.dumps(meta), encoding="utf-8")


def test_chain_progress_result(
    client: TestClient, chained: dict[str, Any], tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    段に分けた問題の進みが, 段をつないだ結果の要約で次にすることの文を
    決め, 数えない結果と読めない保存先では段をつなぐ画面を案内することを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    def progress() -> Any:
        return client.get(
            "/api/progress", params={"problem": PROBLEM_ID}
        ).json()

    umbrella = chained["umbrella"]
    joined = {
        "label": "段をつないで推論する",
        "detail": "段の順に推論し、最後の段の出力から最終の答えを出します。",
        "path": f"/chains/{PROBLEM_ID}",
    }
    plain = "全ての段に推論パッケージがあります。"

    # 当てになる結果は「結論を見る」を案内する
    write_chain_result(tmp_path, "r1", umbrella, PROBLEM_ID, 0.5)
    body = progress()
    assert body["state"] == "done" and body["summary"] == plain
    assert body["next"] == {
        "label": "結論を見る",
        "detail": "最も新しい推論の結果の結論と根拠を見ます。",
        "path": "/results/r1",
    }

    # 当てにならない結果は「当てにならない結果を確認する」を案内し, 短い
    # 文にも書く
    write_chain_result(tmp_path, "r2", umbrella, PROBLEM_ID, 2.0)
    body = progress()
    assert body["state"] == "done"
    assert body["summary"] == (
        "全ての段に推論パッケージがあります"
        " (最も新しい推論の結果は当てにならない)。"
    )
    assert body["next"] == {
        "label": "当てにならない結果を確認する",
        "detail": "最も新しい推論の結果は当てにならない。"
        "結果の画面で理由と次にすることを確認します。",
        "path": "/results/r2",
    }

    # 別の問題の段をつないだ結果と, 単独で使った結果は数えない
    write_chain_result(tmp_path, "r3", umbrella, "fedcba987654", 0.5)
    write_chain_result(tmp_path, "r4", umbrella, None, 0.5)
    assert progress()["next"]["path"] == "/results/r2"

    # 最も新しい結果の要約を作れなければ, 段をつなぐ画面を案内する
    write_chain_result(tmp_path, "r5", umbrella, PROBLEM_ID, None)
    body = progress()
    assert body["summary"] == plain and body["next"] == joined

    # 結果の保存先を読めないときも, 段をつなぐ画面を案内する
    shutil.rmtree(tmp_path / "home" / "results" / "r5")
    assert progress()["next"]["path"] == "/results/r2"

    def unreadable(*args: Any) -> None:
        raise OSError("読めない")

    monkeypatch.setattr("ml_provide.progress.latest_result", unreadable)
    body = progress()
    assert body["state"] == "done"
    assert body["summary"] == plain and body["next"] == joined

    # 段をつないだ結果があるかを決められないときは, 済みと言えないので
    # 未着手にし, 段をつなぐ画面を案内する
    monkeypatch.setattr("ml_provide.progress.defaults_used", unreadable)
    body = progress()
    assert body["state"] == "none" and body["back"] is None
    assert body["summary"] == (
        "推論の結果の保存先を読めません (権限を確認してください)。"
    )
    assert body["next"] == joined


def write_source(run: Path, dataset: Path, spec: Path) -> None:
    """
    実験に, ML-Found と同じ形の起動のしかた (source.yaml) を書く関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    dataset: Path
        データセットのディレクトリ (中の dataset.yaml の sha256 を残す)
    spec: Path
        モデルの定義のファイル

    Returns
    ----------
    None
    """
    def digest(path: Path) -> str:
        return hashlib.sha256(path.read_bytes()).hexdigest()

    (run / "source.yaml").write_text(yaml.safe_dump({
        "format_version": 1,
        "model_spec": {"path": spec.name, "status": "copied",
                       "sha256": digest(spec)},
        "dataset": {"path": dataset.name, "status": "hashed",
                    "sha256": digest(dataset / "dataset.yaml")},
    }), encoding="utf-8")


def test_chain_progress_stale(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    段に分けた問題で, 段の最も新しい実験より後にデータセットかモデルの
    定義が変わったら, 推論でなくその段の学習し直しへ案内することを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 段ごとの実験の出力先に推論パッケージと目印を置き, 登録する
    places = chained_problem(pathfinder_home, tmp_path / "projects")
    for key in ("weather", "umbrella"):
        made = create_part(client, f"{key} の元", places[key])
        entry = client.get(f"/api/bundles/{made}").json()
        shutil.copytree(entry["path"], places[key]["run"] / "inference")
        write_source(places[key]["run"], places[key]["dataset"],
                     places[key]["spec"])
        (places[key]["run"] / "run.json").write_text(
            json.dumps({"status": "completed"}), encoding="utf-8"
        )
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "none", body

    # 傘の段のデータセットを書き出し直すと, 傘の段の学習し直しへ
    dataset_file = places["umbrella"]["dataset"] / "dataset.yaml"
    dataset_file.write_text(
        dataset_file.read_text(encoding="utf-8") + "\n# 書き出し直し\n",
        encoding="utf-8"
    )
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "stale" and body["back"] == "train"
    assert body["next"] is None
    assert body["summary"] == (
        "2 段目「傘」の学習の結果が古くなっています。2 段目「傘」に切り替えて、"
        "学習し直してください。全ての段の学習が済むと、段をつないで推論"
        "できます。"
    )

    # 天気の段のモデルの定義も変えると, 段の順で天気の段から
    spec = places["weather"]["spec"]
    spec.write_text(spec.read_text(encoding="utf-8") + "\n",
                    encoding="utf-8")
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["summary"].startswith(
        "1 段目「天気」、2 段目「傘」の学習の結果が古くなっています。1 段目「天気」に"
        "切り替えて、学習し直してください。"
    )

    # 天気の段の目印の場所が読めない書き方 (知らないユーザーの ~) でも,
    # 比べずに進む (500 にしない)
    source = places["weather"]["run"] / "source.yaml"
    record = yaml.safe_load(source.read_text(encoding="utf-8"))
    record["model_spec"]["path"] = "~no-such-user-for-test/model.yaml"
    source.write_text(yaml.safe_dump(record), encoding="utf-8")
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["summary"].startswith("2 段目「傘」の学習の結果が古く")

    # 傘の段を学び直して新しい実験が完了すれば, 古くない (古い実験の
    # 目印は見ない)
    newer = places["umbrella"]["run"].parent / "00-00-01"
    newer.mkdir()
    write_source(newer, places["umbrella"]["dataset"],
                 places["umbrella"]["spec"])
    (newer / "run.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "none", body
    shutil.rmtree(newer)

    # 目印の無い実験は, 新しさが分からないので古いとしない
    for key in ("weather", "umbrella"):
        (places[key]["run"] / "source.yaml").unlink()
    body = client.get("/api/progress", params={"problem": PROBLEM_ID}).json()
    assert body["state"] == "none"


def test_auto_register_parts(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    段に分けた問題の自動の登録が, 段ごとの実験の推論パッケージを登録し,
    推論パッケージを作った段で問題につなぐことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 段ごとの実験の出力先に推論パッケージを置く (作った登録は外す)
    places = chained_problem(pathfinder_home, tmp_path / "projects")
    runs = {}
    for key in ("weather", "umbrella"):
        made = create_part(client, f"{key} の元", places[key])
        entry = client.get(f"/api/bundles/{made}").json()
        runs[key] = places[key]["run"] / "inference"
        shutil.copytree(entry["path"], runs[key])
        assert client.delete(f"/api/bundles/{made}").status_code in (
            200, 204
        )

    # 両方の段を登録し, それぞれ問題につなぐ (段の答えで読む)
    body = client.post(f"/api/problems/{PROBLEM_ID}/bundle").json()
    assert body["created"] is True and body["reason"] is None
    rows = {row["path"]: row for row in client.get("/api/bundles").json()}
    for key in ("weather", "umbrella"):
        row = rows[str(runs[key].resolve())]
        assert row["problem_id"] == PROBLEM_ID
        state = client.get(f"/api/bundles/{row['id']}/problem").json()
        assert state["error"] is None, state["error"]
        assert state["linked"]["role"]
    progress = client.get("/api/progress", params={
        "problem": PROBLEM_ID
    }).json()
    # まだ段をつないで推論していないので, 済みでなく未着手
    assert progress["state"] == "none"
    assert progress["next"]["label"] == "段をつないで推論する"

    # 2 度目は何もしない
    again = client.post(f"/api/problems/{PROBLEM_ID}/bundle").json()
    assert again["created"] is False


def test_chain_red_part_after_auto(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    段に分けた問題で, 赤の実験しか無い段があっても, 自動で登録できるもの
    (ほかの段の赤でない実験と新しい実験) を先に登録し, それが無くなってから
    実験の一覧のダイアログを指すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    def progress() -> Any:
        return client.get(
            "/api/progress", params={"problem": PROBLEM_ID}
        ).json()

    # 段ごとの実験の出力先に推論パッケージを置き, 天気の段の実験だけを赤に
    places = chained_problem(pathfinder_home, tmp_path / "projects")
    runs = {}
    for key in ("weather", "umbrella"):
        made = create_part(client, f"{key} の元", places[key])
        entry = client.get(f"/api/bundles/{made}").json()
        runs[key] = places[key]["run"] / "inference"
        shutil.copytree(entry["path"], runs[key])
        assert client.delete(f"/api/bundles/{made}").status_code in (
            200, 204
        )
    write_evaluation(places["weather"]["run"], "trivial_test", [BAD_ROW])
    to_dialog = {
        "label": "実験の一覧から登録",
        "detail": (
            "1 段目「天気」の学習した実験はどれも比べる相手を明らかに下回り"
            "ました。推論パッケージの一覧の「実験の一覧から登録」で判定を"
            "確認してから選びます。"
        ),
        "path": "/?add=experiments",
    }

    # 1 段だけ赤で, ほかの段に赤でない実験がある間は, 行き先を段階の頭に
    # して, 開いたときの自動の登録を先に済ませる
    body = progress()
    assert body["state"] == "none"
    assert body["next"]["label"] == "段をつないで推論する"
    assert body["next"]["path"] is None
    body = client.post(f"/api/problems/{PROBLEM_ID}/bundle").json()
    assert body["created"] is True and body["chained"] is True
    assert body["bundle"]["path"] == str(runs["umbrella"].resolve())

    # 赤の段だけが残れば, 実験の一覧のダイアログを指す
    body = progress()
    assert body["state"] == "none" and "「天気」" in body["summary"]
    assert body["next"] == to_dialog

    # 傘の段を学習し直した新しい実験がある間も, 先に自動で登録する
    # (秒を変えてから実験を置く)
    time.sleep(1.1)
    newer = places["umbrella"]["run"].parent / "00-00-01" / "inference"
    shutil.copytree(runs["umbrella"], newer)
    time.sleep(0.01)
    stamp = time.time()
    os.utime(newer / "inference.yaml", (stamp, stamp))
    body = progress()
    assert body["state"] == "none"
    assert body["next"]["label"] == "段をつないで推論する"
    assert body["next"]["path"] is None
    body = client.post(f"/api/problems/{PROBLEM_ID}/bundle").json()
    assert body["created"] is True
    assert body["bundle"]["path"] == str(newer.resolve())
    assert progress()["next"] == to_dialog


@pytest.mark.usefixtures("legacy_rivals")
def test_chain_ahead_not_checked(
    client: TestClient, chained: dict[str, Any], tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    前の段が何期先を当てる段のつなぎでは, 答えを同じ行の正解と比べず,
    意思決定があれば答えを行動にして予測を並べることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        天気の段を 3 期先の予測にする差し替え

    Returns
    ----------
    None
    """
    # 天気の段を 3 期先を当てる段として残す
    original = chains.chain_meta

    def ahead(*args: Any) -> dict[str, Any]:
        meta = original(*args)
        meta["parts"][0]["horizon"] = 3
        return meta

    monkeypatch.setattr(chains, "chain_meta", ahead)
    source = tmp_path / "new.csv"
    pd.read_csv(chained["csv"]).head(8).to_csv(source, index=False)
    bundles = {"天気": chained["weather"], "傘": chained["umbrella"]}
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": bundles, "source": str(source),
    })
    assert response.status_code == 201, response.text
    view = response.json()

    # 正解の列 (label) があっても確認を数えず, 要約は判定できない
    assert view["has_target"] is True
    assert view["check"] is None
    assert view["brief"]["verdict"] == "unknown"
    assert "3 期先についての答え" in view["brief"]["reason"]

    # 結論を出し直しても数えない
    again = client.post(
        f"/api/results/{view['id']}/conclude", json={"rules": {}}
    ).json()
    assert again["check"] is None

    # 意思決定が無ければ答えは予測
    answers = client.get(f"/api/results/{view['id']}/chain").json()[
        "answers"
    ]
    assert {a["answer"] for a in answers} <= {"要る", "要らない"}
    assert all(a["prediction"] is None for a in answers)

    # 振り分けで決め直すと, 答えは行動で, 予測が並ぶ
    triage = {"type": "triage", "positive": "要る", "miss_cost": 5,
              "false_alarm_cost": 1}
    decided = client.post(f"/api/results/{view['id']}/decide",
                          json={"decision": triage})
    assert decided.status_code == 200, decided.text
    acting = decided.json()["decision"]["summary"]["acting"]
    answers = client.get(f"/api/results/{view['id']}/chain").json()[
        "answers"
    ]
    assert {a["answer"] for a in answers} <= {"回す", "回さない"}
    assert sum(a["answer"] == "回す" for a in answers) == acting
    assert {a["prediction"] for a in answers} <= {"要る", "要らない"}

    # 意思決定を外すと, 答えは予測に戻る
    client.post(f"/api/results/{view['id']}/decide",
                json={"decision": None})
    answers = client.get(f"/api/results/{view['id']}/chain").json()[
        "answers"
    ]
    assert {a["answer"] for a in answers} <= {"要る", "要らない"}


def test_chain_terms(
    client: TestClient, chained: dict[str, Any], pathfinder_home: Path,  # noqa: F811
    tmp_path: Path
) -> None:
    """
    最終の答えを決める段の行動の言い方で, 最終の答えの表の行動を書くことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 振り分ける意思決定と言葉を問題に書く (最終の答えの段の答え)
    triage = {"type": "triage", "miss_cost": 5, "false_alarm_cost": 1}
    file = pathfinder_home / "problems" / PROBLEM_ID / "problem.yaml"
    problem = ml_quest.answer(
        ml_quest.load_problem(file), "action.decision", triage
    )
    problem = ml_quest.answer(problem, "action.terms.action", "に傘を持っていく")
    problem = ml_quest.answer(problem, "action.terms.unit", "日")
    ml_quest.save_problem(problem, file)
    source = tmp_path / "new.csv"
    pd.read_csv(chained["csv"]).head(8).to_csv(source, index=False)
    bundles = {"天気": chained["weather"], "傘": chained["umbrella"]}
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": bundles, "source": str(source),
    })
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["problem_terms"] == {
        "action": "に傘を持っていく", "unit": "日", "loss_unit": None,
        "verb": "傘を持っていく", "negative": "傘を持っていかない",
    }
    acting = view["decision"]["summary"]["acting"]

    # 行動の言い方が答えになり, 結果を読み直しても同じ言葉
    answers = client.get(f"/api/results/{view['id']}/chain").json()[
        "answers"
    ]
    assert {a["answer"] for a in answers} <= {"傘を持っていく", "傘を持っていかない",
                                              None}
    assert sum(a["answer"] == "傘を持っていく" for a in answers) == acting
    reread = client.get(f"/api/results/{view['id']}").json()
    assert reread["problem_terms"] == view["problem_terms"]
    # 問題の名前, 課題の 1 文, 識別子の保存
    assert view["problem_info"] == {
        "id": PROBLEM_ID, "name": "傘を持っていくか",
        "pain": "傘を持っていくかを毎回迷う", "what": "折り畳み傘を持っていくか",
        # 段をつないだ問題の比べる相手は段ごとなので出さない
        "success": "外れの割合が今のやり方より小さい", "baseline": None,
        # 意思決定の型 (結果の画面の「何をするか」の出し分けに使う)
        "decision": "triage",
        # その他の指標を選んだ段は無い
        "others": [],
    }
    assert reread["problem_info"] == view["problem_info"]


def saved_verdict(tmp_path: Path, result_id: str) -> Any:
    """
    結果の result.yaml に残した結論の判定のコピー (chain_verdict) を読む関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ (保存場所は home)
    result_id: str
        結果の id

    Returns
    ----------
    stored: Any
        chain_verdict (無ければ None)
    """
    place = tmp_path / "home" / "results" / result_id
    meta = yaml.safe_load((place / "result.yaml").read_text(encoding="utf-8"))
    stored = meta.get("chain_verdict")

    return stored


def test_chain_answer_check(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    前の段が日付で 3 日先を当てる段のつなぎで, 答えを 3 日後の行の正解と
    比べ (答え合わせ), 振り分けの行動を当たり, 見逃し, 空振り, 見送りに
    分けることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日付のある表で, 天気の段を 3 日先の雨の量を当てる段にする
    places = chained_problem(pathfinder_home, tmp_path / "projects", True)
    weather = create_part(client, "天気の推論パッケージ", places["weather"])
    umbrella = create_part(client, "傘の推論パッケージ", places["umbrella"])
    triage = {"type": "triage", "miss_cost": 5, "false_alarm_cost": 1}
    file = pathfinder_home / "problems" / PROBLEM_ID / "problem.yaml"
    problem = ml_quest.answer(
        ml_quest.load_problem(file), "action.decision", triage
    )
    problem = ml_quest.answer(problem, "action.terms.action", "に傘を持っていく")
    problem = ml_quest.answer(problem, "action.terms.unit", "日")
    ml_quest.save_problem(problem, file)
    # (13 日のうち 7 日目を抜き, その日を答えの日にする行は実際の値が無い)
    table = pd.read_csv(places["csv"]).head(13).drop(index=6)
    table = table.reset_index(drop=True)
    source = tmp_path / "new.csv"
    table.to_csv(source, index=False)
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": weather, "傘": umbrella}, "source": str(source),
    })
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["ahead"] == {
        "horizon": 3, "part": "天気", "time": "date", "freq": "1D",
        "target": "label", "others": [], "lag": 0, "lag_freq": None,
        "added": 0,
    }

    # 行ごとの答えと, 答えの日の行の正解の突き合わせ
    answers = client.get(f"/api/results/{view['id']}/chain").json()[
        "answers"
    ]
    labels = dict(zip(table["date"], table["label"], strict=True))
    last = table["date"].iloc[-1]
    expected: dict[str, int] = {}
    for answer in answers:
        if answer["answer"] is None:
            assert answer["outcome"] is None
            continue
        day = answer["time"][:10]
        assert 0.0 <= answer["chance"] <= 1.0
        if day > last:
            assert answer["outcome"] == "pending"
            continue
        if day not in labels:
            # 抜けた日は実際の値が無い (「nan」の文字にしない)
            assert answer["outcome"] == "missing"
            assert answer["actual"] is None
            expected["missing"] = expected.get("missing", 0) + 1
            continue
        need = labels[day] == "要る"
        act = answer["answer"] == "傘を持っていく"
        outcome = ("hit" if act else "miss") if need else (
            "false_alarm" if act else "pass"
        )
        assert answer["outcome"] == outcome
        assert answer["actual"] == labels[day]
        expected[outcome] = expected.get(outcome, 0) + 1
    assert expected.pop("missing") == 1

    # 数えた答え合わせと, 損で決めた要約 (クラスの値を出さない)
    tally = view["ahead_tally"]
    assert tally["pending"] == 3
    assert tally["outcomes"] == {
        name: expected.get(name, 0)
        for name in ("hit", "miss", "false_alarm", "pass")
    }
    assert tally["rows"] == sum(expected.values())
    loss = tally["loss"]
    assert loss["actual"] == 5 * expected.get("miss", 0) + expected.get(
        "false_alarm", 0
    )
    assert tally["missing"] == 1
    # (8 日では偶然の範囲の差なので, 差があるとは言えない)
    assert view["brief"]["verdict"] == "unknown"
    assert "差があるとは言えません" in view["brief"]["reason"]
    assert "答え合わせできた" in view["brief"]["reason"]
    assert "要る" not in view["brief"]["reason"]
    assert view["check"] is not None

    # result.yaml に残した結論の判定のコピー (学習・評価の段階が読む. 書いた
    # 時刻を添える)
    stored = dict(saved_verdict(tmp_path, view["id"]))
    written = stored.pop("written_at")
    assert datetime.fromisoformat(written).tzinfo is not None
    assert stored == {
        "level": view["brief"]["level"], "verdict": "unknown",
        "label": (
            "差がはっきりしない" if view["brief"]["level"] == "unclear"
            else "判定できない"
        ),
        "heading": (
            "差がはっきりしない理由" if view["brief"]["level"] == "unclear"
            else "なぜ判定できないか"
        ),
        "reason": view["brief"]["reason"],
    }
    # (画面と API が読まないコピー)
    assert "chain_verdict" not in view

    # 要約の決めたことは最後の段のクラスの内訳でなく, 結果の画面の結論と
    # 同じ最終の答えの文にし, 答え合わせの数を添える (一覧も同じ)
    counts = view["decision"]["summary"]
    sentence = (
        f"{counts['rows']} 日のうち {counts['acting']} 日に傘を持っていく"
    )
    assert view["brief"]["headline"] == sentence
    assert view["brief"]["decided"] == f"{sentence}。"
    assert view["brief"]["headline_note"] is None
    hits = expected.get("hit", 0) + expected.get("pass", 0)
    assert view["brief"]["answer_check"] == (
        f"答え合わせできた {tally['rows']} 日のうち、当たり {hits} 日、"
        f"見逃し {expected.get('miss', 0)} 日、"
        f"空振り {expected.get('false_alarm', 0)} 日です。"
    )
    listed = client.get(f"/api/results?problem={PROBLEM_ID}").json()
    assert [item["brief"] for item in listed] == [view["brief"]]

    # 予測の表に実際の値の列と答えの日付が残る
    csv = client.get(f"/api/results/{view['id']}/download")
    assert csv.status_code == 200, csv.text
    head = csv.text.splitlines()[0]
    assert "actual" in head and "target_time" in head

    # 前提を変えて試すと, 結果を書き換えずに試した前提の行動で数え直す.
    # 境目は ML-Quest の decision_threshold (空振りの損が重いと, どれも
    # 回さないので空振りが無い)
    tried = client.post(f"/api/results/{view['id']}/decide-trial", json={
        "decision": {**triage, "positive": "要る", "miss_cost": 1,
                     "false_alarm_cost": 1000},
    })
    assert tried.status_code == 200, tried.text
    trial = tried.json()
    assert trial["threshold"]["value"] == pytest.approx(1000 / 1001)
    assert trial["threshold"]["inclusive"] is True
    assert trial["ahead_tally"]["outcomes"]["hit"] == 0
    assert trial["ahead_tally"]["outcomes"]["false_alarm"] == 0
    # 見逃しと空振りに数える日は前提で変わらない
    assert trial["ahead_tally"]["rows"] == tally["rows"]
    assert trial["ahead_tally"]["outcomes"]["miss"] == (
        expected.get("hit", 0) + expected.get("miss", 0)
    )
    assert client.get(f"/api/results/{view['id']}").json()[
        "ahead_tally"
    ] == tally

    # 意思決定を決め直すと数え直す (どれも回さないなら空振りが無い)
    again = client.post(f"/api/results/{view['id']}/decide", json={
        "decision": {**triage, "positive": "要る", "miss_cost": 0.001,
                     "false_alarm_cost": 1000},
    })
    assert again.status_code == 200, again.text
    redone = again.json()["ahead_tally"]
    assert redone["outcomes"]["hit"] == 0
    assert redone["outcomes"]["false_alarm"] == 0
    assert again.json()["brief"]["decided"] == (
        f"{counts['rows']} 日のうち 0 日に傘を持っていく。"
    )
    # 決め直した後のコピーも, 数え直した判定 (書いた時刻も新しくする)
    redecided = saved_verdict(tmp_path, view["id"])
    assert redecided["reason"] == again.json()["brief"]["reason"]
    assert datetime.fromisoformat(
        redecided["written_at"]
    ) > datetime.fromisoformat(written)
    # コピーの無い前の結果は, 読むとコピーが入る. 結論の決め方を出し直した
    # ときもコピーを書く
    place = tmp_path / "home" / "results" / view["id"]
    meta = yaml.safe_load((place / "result.yaml").read_text(encoding="utf-8"))
    meta.pop("chain_verdict")
    (place / "result.yaml").write_text(
        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )
    old = client.get(f"/api/results/{view['id']}")
    assert old.status_code == 200, old.text
    assert old.json()["brief"] == again.json()["brief"]
    assert saved_verdict(tmp_path, view["id"])["reason"] == (
        again.json()["brief"]["reason"]
    )
    concluded = client.post(
        f"/api/results/{view['id']}/conclude", json={"rules": {}}
    )
    assert concluded.status_code == 200, concluded.text
    assert saved_verdict(tmp_path, view["id"])["reason"] == (
        concluded.json()["brief"]["reason"]
    )


def test_chain_latest(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    1 段目が時系列の予測の段に分けた問題 (傘の課題) で, 結論の頭を最新の
    日の答えにし, 推論した全ての日の集計を理由に回すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 天気の段を日付の列で 3 日先を予測する段にし, 振り分けの損と言葉を書く
    places = chained_problem(pathfinder_home, tmp_path / "projects", True)
    weather = create_part(client, "天気の推論パッケージ", places["weather"])
    umbrella = create_part(client, "傘の推論パッケージ", places["umbrella"])
    file = pathfinder_home / "problems" / PROBLEM_ID / "problem.yaml"
    problem = ml_quest.load_problem(file)
    triage = {"type": "triage", "miss_cost": 5, "false_alarm_cost": 1}
    for key, value in (
        ("ml.parts.0.information.columns",
         ["date", "a", "b", "c", "rain", "label"]),
        ("ml.parts.0.task", "forecasting"),
        ("ml.parts.0.time_column", "date"),
        ("ml.parts.0.horizon", 3),
        ("ml.parts.0.available_lag", 1),
        ("action.decision", triage),
        ("action.terms.action", "に傘を持っていく"),
        ("action.terms.unit", "日"),
    ):
        problem = ml_quest.answer(problem, key, value)
    ml_quest.save_problem(problem, file)
    source = tmp_path / "new.csv"
    pd.read_csv(places["csv"]).head(10).to_csv(source, index=False)
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": weather, "傘": umbrella}, "source": str(source),
    })
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["conclusion_scope"] == {
        "scope": "latest", "name": "最新の答え", "time_column": "date",
        "series_by": [], "part": 0,
    }

    # 結論の頭は, 最終の答えの最も新しい日の答え
    answers = client.get(f"/api/results/{view['id']}/chain").json()[
        "answers"
    ]
    dated = [a for a in answers if a["answer"] is not None and a["time"]]
    newest = max(dated, key=lambda a: a["time"])
    day = newest["time"][:10]
    brief = view["brief"]
    assert brief["headline"] == f"{day} は{newest['answer']}"
    assert brief["decided"] == f"{day} は{newest['answer']}。"
    assert brief["latest"]["time"] == day
    assert brief["latest"]["answer"] == newest["answer"]
    # (その日の a と b から答えるので, 答えの 3 日前までの値)
    basis = (pd.Timestamp(day) - pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    # (前の段で予測できなかった行があれば, 表の行の数と答えが出た数を書く)
    counted = (
        f"推論した {len(dated)} 日のうち、日付が最も新しい答え。"
        if len(answers) == len(dated) else
        f"推論した {len(answers)} 日のうち、答えが出たのは {len(dated)} 日。"
        "その中で日付が最も新しい答え。"
    )
    assert brief["headline_note"] == f"{basis} までの値から出した答え。{counted}"
    # 推論した全ての日の集計は理由の箇条の先頭に回す
    counts = view["decision"]["summary"]
    # (答えが出なかった日があれば, 頭を「答えが出た」にして補足と数を合わせる)
    head = "推論した全体では、" if len(answers) == len(dated) else "答えが出た "
    assert brief["points"][0] == (
        f"{head}{counts['rows']} 日のうち {counts['acting']} "
        "日に傘を持っていく。"
    )
    # 答え合わせの損の比べと, まだ分からない日の断りは, 集計を足しても
    # 落とさない (集計を足すと 5 つになる入力)
    assert len(brief["points"]) >= 5
    assert any(
        point.startswith("まだ分からない") for point in brief["points"]
    )
    assert any(
        point.startswith("見逃しと空振りの損は") for point in brief["points"]
    )
    # 結果の一覧 (ML-Studio の問題のページが読む R30) も同じ要約
    listed = client.get(f"/api/results?problem={PROBLEM_ID}").json()
    assert [item["brief"] for item in listed] == [brief]
    # R30 は意思決定の後の答えの数も返す (予測のクラスの数でなく)
    assert listed[0]["decision_counts"] == {
        "rows": counts["rows"], "acting": counts["acting"]
    }

    # 境目は ML-Quest の decision_threshold で返す (画面で式を持たない)
    assert view["decision_threshold"]["value"] == pytest.approx(1 / 6)
    assert view["decision_threshold"]["inclusive"] is True

    # 損を変えて試すと, 試した決め方での最新の答えと境目を返す (どの日も
    # 持っていかない損にする)
    tried = client.post(f"/api/results/{view['id']}/decide-trial", json={
        "decision": {**triage, "positive": "要る", "miss_cost": 0.001,
                     "false_alarm_cost": 1000},
    })
    assert tried.status_code == 200, tried.text
    body = tried.json()
    assert body["latest"]["text"] == f"{day} は傘を持っていかない"
    assert body["threshold"]["value"] == pytest.approx(1000 / 1000.001)
    # 試しても結果は変わらない
    again = client.get(f"/api/results/{view['id']}").json()
    assert again["brief"] == brief


def test_chain_future_rows(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    1 段目が前の日の値で当てる段のとき, 先の行を足して手元の値で出せる
    一番先の日の答えまで出し, 何日までの値から出したかを書くことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 天気の段は前の日の a と b で 3 日先の雨の量を当て, 傘の段は雨の量だけ
    places = chained_problem(
        pathfinder_home, tmp_path / "projects", True, lagged=True
    )
    weather = create_part(client, "天気の推論パッケージ", places["weather"])
    umbrella = create_part(client, "傘の推論パッケージ", places["umbrella"])
    file = pathfinder_home / "problems" / PROBLEM_ID / "problem.yaml"
    problem = ml_quest.load_problem(file)
    for key, value in (
        ("ml.parts.0.information.columns",
         ["date", "a", "b", "c", "rain", "label"]),
        ("ml.parts.0.task", "forecasting"),
        ("ml.parts.0.time_column", "date"),
        ("ml.parts.0.horizon", 3),
        ("ml.parts.0.available_lag", 1),
        ("action.decision",
         {"type": "triage", "miss_cost": 5, "false_alarm_cost": 1}),
        ("action.terms.action", "に傘を持っていく"),
        ("action.terms.unit", "日"),
    ):
        problem = ml_quest.answer(problem, key, value)
    ml_quest.save_problem(problem, file)

    # 1/10 までのファイルで, 1/11 の行を足して 1/14 の答えまで出す
    source = tmp_path / "new.csv"
    pd.read_csv(places["csv"]).head(10).to_csv(source, index=False)
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": weather, "傘": umbrella}, "source": str(source),
    })
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["ahead"]["lag"] == 1
    assert view["ahead"]["lag_freq"] == "1D"
    assert view["ahead"]["added"] == 1
    # 足した行は答え合わせでは「まだ分からない」. 答えの日が足した行の日
    # (1/11) に当たる元の行も「実際の値が空」でなく「まだ分からない」
    # (1/10 まで 10 行のうち, 1 行目は前の日が無く, 後ろの 3 行と足した行)
    tally = view["ahead_tally"]
    assert tally["pending"] == 4
    assert tally["missing"] == 0
    brief = view["brief"]
    assert brief["latest"]["time"] == "2026-01-14"
    assert brief["headline_note"].startswith(
        "2026-01-10 までの値から出した答え。"
    )

    # 足した行の入力は空 (日付と, 前の段から受け取る雨の量は残す)
    table = pd.read_csv(
        tmp_path / "home" / "results" / view["id"] / "predictions.csv",
        encoding="utf-8-sig"
    )
    last = table.iloc[-1]
    assert last["date"] == "2026-01-11"
    assert pd.isna(last["c"]) and pd.isna(last["label"])
    assert not pd.isna(last["rain"])
    assert last["status"] == "ok"

    # 最後の行で, 天気の段が前の日の値として読む a が空なら足さない
    blank = pd.read_csv(places["csv"]).head(10)
    blank.loc[9, "a"] = None
    blank.to_csv(source, index=False)
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": weather, "傘": umbrella}, "source": str(source),
    })
    assert response.status_code == 201, response.text
    assert response.json()["ahead"]["added"] == 0


def test_newest_basis_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    コピーした値を読みうる段があれば, 先の行を足さないことを確かめる関数
    (段をつないだ推論と推論パッケージ 1 つの推論で同じ判定)

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        ML-Inference の関数の差し替え

    Returns
    ----------
    None
    """
    def check(values: dict[str, tuple], parts: list[tuple]) -> tuple:
        """段の名前から (newest_lag, given ありの値, 時刻の列) で数える"""
        monkeypatch.setattr(
            ml_inference, "newest_lag",
            lambda bundle, given=(): values[bundle][1 if given else 0]
        )
        monkeypatch.setattr(
            ml_inference, "time_keys", lambda bundle: values[bundle][2]
        )
        return aheads.newest_basis(parts)

    # 傘の課題の形: 1 段目は前の日の値, 2 段目は受け取る列だけ
    chained = [("天気", []), ("傘", ["rain"])]
    assert check(
        {"天気": (1, 1, ["date"]), "傘": (0, None, [])}, chained
    ) == (1, "天気")
    # 学習に使う列が分からない段があれば足さない
    assert check(
        {"天気": (1, 1, ["date"]), "傘": (None, None, [])}, chained
    ) == (None, None)
    # 1 期前以上なのに時刻の進め方が決まらない段 (間隔の違う lag) も
    assert check(
        {"天気": (1, 1, ["date"]), "傘": (2, 2, [])}, chained
    ) == (None, None)

    # 推論パッケージ 1 つの推論は, 受け取る列の無い段が 1 つ
    alone = [("天気", [])]
    assert check({"天気": (1, 1, ["date"])}, alone) == (1, "天気")
    # その行の自分の値を読むなら 0 (足さないが, 何日までの値かは書ける)
    assert check({"天気": (0, 0, [])}, alone) == (0, None)
    assert check({"天気": (None, None, [])}, alone) == (None, None)
    assert check({"天気": (1, 1, [])}, alone) == (None, None)


def test_lag_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    先の行を足す前に見る列を, 全ての段の lag で読む元の列から集めることを
    確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        ML-Inference の関数の差し替え

    Returns
    ----------
    None
    """
    # 段ごとに lag で読む元の列 (前の段から受け取る列は除く)
    read = {"天気": ["a", "b"], "傘": ["c", "rain"]}
    asked = []

    def columns(
        bundle: str, given: Any = (), within: Optional[int] = None
    ) -> list[str]:
        """段の名前から列を返し, 渡された within を残す"""
        asked.append(within)
        return [c for c in read[bundle] if c not in given]

    monkeypatch.setattr(ml_inference, "lag_columns", columns)
    parts = [("天気", []), ("傘", ["rain"])]
    assert aheads.lag_columns(
        parts, 1  # type: ignore[arg-type]
    ) == ["a", "b", "c"]
    # (足す行の数を within に渡し, 足した行が最後の行を読む列だけにする)
    assert asked == [1, 1]


def test_chain_second_lag_blank(
    client: TestClient, pathfinder_home: Path, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    2 段目だけが lag で読む列が最後の行で空なら, 段をつないだ推論で先の行
    を足さないことと, 集めた列が future_rows に渡ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        future_rows に渡した列を残す差し替え

    Returns
    ----------
    None
    """
    # 天気の段は前の日の a と b, 傘の段は雨の量と前の日の c を読む
    places = chained_problem(
        pathfinder_home, tmp_path / "projects", True, lagged=True,
        read_c=True
    )
    weather = create_part(client, "天気の推論パッケージ", places["weather"])
    umbrella = create_part(client, "傘の推論パッケージ", places["umbrella"])
    passed = []
    original = ml_inference.future_rows

    def recorded(*args: Any, **kwargs: Any) -> pd.DataFrame:
        """渡した見る列を残してから足す"""
        passed.append(kwargs.get("columns"))
        return original(*args, **kwargs)

    monkeypatch.setattr(ml_inference, "future_rows", recorded)
    source = tmp_path / "new.csv"
    frame = pd.read_csv(places["csv"]).head(10)
    frame.to_csv(source, index=False)
    body = {"bundles": {"天気": weather, "傘": umbrella},
            "source": str(source)}
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json=body)
    assert response.status_code == 201, response.text
    assert response.json()["ahead"]["added"] == 1
    assert passed and all(item == ["a", "b", "c"] for item in passed)

    # 最後の行の c が空なら足さない (天気の段は c を読まない)
    frame.loc[9, "c"] = None
    frame.to_csv(source, index=False)
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json=body)
    assert response.status_code == 201, response.text
    assert response.json()["ahead"]["added"] == 0


@pytest.mark.usefixtures("legacy_rivals")
def test_single_answer_check(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    日付で 3 日先を当てる推論パッケージを単独で使った結果も, 答えを 3 日
    後の行の正解と比べることを確かめる関数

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
    # 3 日先の雨の量を当てる推論パッケージ
    csv = write_data(tmp_path / "data", True)
    paths = write_part(tmp_path / "rain", csv, {
        "format_version": 1, "target": "rain", "task": "regression",
        "steps": [
            {"op": "lead", "horizon": 3, "time": "date", "freq": "1D"},
            {"op": "drop_missing"},
            {"op": "drop_columns", "columns": ["c", "label", "date"]},
            {"op": "standardize", "columns": "auto"},
        ],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, 2, 1)
    bundle = create_part(client, "雨の推論パッケージ", paths)
    # (学習で削除する列 c だけを替え, 学習に使った行の指紋と合わない行に
    # する. 予測は同じ)
    source = tmp_path / "new.csv"
    fresh = pd.read_csv(csv).head(10)
    fresh["c"] = fresh["c"] + 1000
    fresh.to_csv(source, index=False)
    response = client.post(f"/api/bundles/{bundle}/predict",
                           json={"source": str(source)})
    assert response.status_code == 201, response.text
    view = response.json()

    # 10 行のうち, 最後の 3 行はまだ分からない
    assert view["ahead"] == {
        "horizon": 3, "part": None, "time": "date", "freq": "1D",
        "target": "rain", "others": [], "lag": 0, "lag_freq": None,
        "added": 0,
    }
    assert view["ahead_tally"]["rows"] == 7
    assert view["ahead_tally"]["pending"] == 3
    assert view["check"]["rows"] == 7
    assert "rain を 3 日後の実際の値と比べた 7 件で、MAE は" in (
        view["brief"]["reason"]
    )


@pytest.mark.usefixtures("legacy_rivals")
def test_single_future_rows(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    前の日の値で当てる推論パッケージを単独で使っても, 段をつないだ推論と
    同じく先の行を足し, 何日までの値から出したかを書くことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 傘の課題の 1 段目 (前の日の a と b で 3 日先の雨の量を当てる)
    places = chained_problem(
        pathfinder_home, tmp_path / "projects", True, lagged=True
    )
    weather = create_part(client, "天気の推論パッケージ", places["weather"])
    file = pathfinder_home / "problems" / PROBLEM_ID / "problem.yaml"
    problem = ml_quest.load_problem(file)
    for key, value in (
        ("ml.parts.0.information.columns",
         ["date", "a", "b", "c", "rain", "label"]),
        ("ml.parts.0.task", "forecasting"),
        ("ml.parts.0.time_column", "date"),
        ("ml.parts.0.horizon", 3),
        ("ml.parts.0.available_lag", 1),
        ("action.terms.unit", "日"),
    ):
        problem = ml_quest.answer(problem, key, value)
    ml_quest.save_problem(problem, file)
    # (推論パッケージを問題につなぎ, 最新の答えを結論にする)
    linked = client.put(f"/api/bundles/{weather}/problem",
                        json={"path": str(file)})
    assert linked.status_code == 200, linked.text

    # 1/10 までのファイル (1/6 の雨の量は空) で, 1/11 の行を足して 1/14 の
    # 答えまで出す
    source = tmp_path / "new.csv"
    # (学習で削除する列 c だけを替え, 学習に使った行の指紋と合わない行に
    # する. 予測は同じ)
    frame = pd.read_csv(places["csv"]).head(10)
    frame.loc[frame["date"] == "2026-01-06", "rain"] = None
    frame["c"] = frame["c"] + 1000
    frame.to_csv(source, index=False)
    response = client.post(f"/api/bundles/{weather}/predict",
                           json={"source": str(source)})
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["ahead"]["lag"] == 1
    assert view["ahead"]["lag_freq"] == "1D"
    assert view["ahead"]["added"] == 1
    # 1 行目は前の日が無い. 答えの日が 1/11 から 1/14 の 4 行 (足した行を
    # 含む) は「まだ分からない」, 答えの日が 1/6 の行は「実際の値が空」.
    # 答えの日が 1/5 から 1/10 の残りの 5 行と比べる
    tally = view["ahead_tally"]
    assert tally["pending"] == 4
    assert tally["missing"] == 1
    assert tally["rows"] == 5
    brief = view["brief"]
    assert brief["latest"]["time"] == "2026-01-14"
    assert brief["headline_note"].startswith(
        "2026-01-10 までの値から出した答え。"
    )

    # 足した行の入力は空 (日付は残す)
    table = pd.read_csv(
        tmp_path / "home" / "results" / view["id"] / "predictions.csv",
        encoding="utf-8-sig"
    )
    last = table.iloc[-1]
    assert last["date"] == "2026-01-11"
    assert pd.isna(last["a"]) and pd.isna(last["rain"])
    assert last["status"] == "ok"

    # 最後の行で前の日の値として読む a が空なら足さない (自分で先の日の行
    # を書き足したファイルなど)
    frame.loc[frame["date"] == "2026-01-10", "a"] = None
    frame.to_csv(source, index=False)
    response = client.post(f"/api/bundles/{weather}/predict",
                           json={"source": str(source)})
    assert response.status_code == 201, response.text
    assert response.json()["ahead"]["added"] == 0


def test_chain_two_leads_not_checked(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    2 段目も何期先を当てる段のつなぎでは, 答えの日が決まらないので答え
    合わせをしないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    places = chained_problem(
        pathfinder_home, tmp_path / "projects", True, True
    )
    weather = create_part(client, "天気の推論パッケージ", places["weather"])
    umbrella = create_part(client, "傘の推論パッケージ", places["umbrella"])
    source = tmp_path / "new.csv"
    pd.read_csv(places["csv"]).head(12).to_csv(source, index=False)
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {"天気": weather, "傘": umbrella}, "source": str(source),
    })
    assert response.status_code == 201, response.text
    view = response.json()
    assert view["ahead"] is None
    assert view["ahead_tally"] is None
    assert view["brief"]["verdict"] == "unknown"


def test_chain_titles_and_compare(
    client: TestClient, pathfinder_home: Path, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    段をつないだ結果に, 段ごとの元の実験と使った列が残り, 名前の案が前の
    結果との違いから出て, 名前を付けられ, 同じ問題の結果どうしを答え合わせ
    の数で比べられることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        結果の読み込みの差し替え

    Returns
    ----------
    None
    """
    # 傘の段を c の列ありとなしで学習し, 同じ入力で 2 回つなぐ
    # (天気の段の実験は ML-Found の実験と同じく run.json を持ち, 元の実験を
    # たどれる)
    places = chained_problem(pathfinder_home, tmp_path / "projects", True)
    (places["weather"]["run"] / "run.json").write_text("{}", encoding="utf-8")
    weather = create_part(client, "天気の推論パッケージ", places["weather"])
    umbrella = create_part(client, "傘の推論パッケージ", places["umbrella"])
    narrow = write_part(tmp_path / "narrow", places["csv"], {
        "format_version": 1, "target": "label", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["a", "b", "c", "date"]},
                  {"op": "standardize", "columns": "auto"}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }, 1, 2)
    rain_only = create_part(client, "雨だけの傘の推論パッケージ", narrow)
    file = pathfinder_home / "problems" / PROBLEM_ID / "problem.yaml"
    problem = ml_quest.answer(
        ml_quest.load_problem(file), "action.decision",
        {"type": "triage", "miss_cost": 5, "false_alarm_cost": 1},
    )
    ml_quest.save_problem(problem, file)
    source = tmp_path / "new.csv"
    pd.read_csv(places["csv"]).head(20).to_csv(source, index=False)
    ids = []
    for part in (umbrella, rain_only):
        response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
            "bundles": {"天気": weather, "傘": part}, "source": str(source),
        })
        assert response.status_code == 201, response.text
        ids.append(response.json()["id"])
    first, second = ids

    # 段ごとの元の実験 (出力先からの場所) と使った列
    view = client.get(f"/api/results/{first}").json()
    parts = view["chain"]["parts"]
    assert parts[0]["experiment"] == "exp/2026-01-01/00-00-00"
    assert sorted(parts[1]["columns"]) == ["c", "rain"]
    # 学習したときの目的変数と学習のデータ (読み方は記録していない)
    assert parts[1]["trained"]["target"] == ["label"]
    assert parts[1]["trained"]["data"]["rows"] > 0
    assert view["title"] is None and view["title_hint"] is None
    later = client.get(f"/api/results/{second}").json()
    assert later["chain"]["parts"][1]["columns"] == ["rain"]
    assert later["title_hint"] == "2 段目「傘」から c の列を外した"
    listed = {item["id"]: item for item in client.get("/api/results").json()}
    assert listed[second]["title_hint"] == "2 段目「傘」から c の列を外した"
    assert listed[second]["title_hint_source"] == "changes"
    assert listed[first]["title_hint"] is None

    # 段の元の実験に学習・評価の段階で名前を付けても, 前の結果との違いの
    # 案は残す (条件を変えた結果を見分けるため). 違いの案が無い最初の結果
    # だけ, 段の実験の名前が案になる
    weather_run = places["weather"]["run"]
    umbrella_run = places["umbrella"]["run"]
    write_experiment_name(weather_run, "rain の列を足した")
    one = client.get(f"/api/results/{first}").json()
    assert one["title_hint"] == "rain の列を足した"
    assert one["title_hint_source"] == "experiment"
    later = client.get(f"/api/results/{second}").json()
    assert later["title_hint"] == "2 段目「傘」から c の列を外した"
    assert later["title_hint_source"] == "changes"
    listed = {item["id"]: item for item in client.get("/api/results").json()}
    assert listed[first]["title_hint_source"] == "experiment"
    assert listed[second]["title_hint_source"] == "changes"

    # 2 つの段に別の名前を付けると段の順に「、」でつなぎ, 同じ名前は 1 つ
    # にする (傘の段の実験も run.json を置いて元の実験をたどれるようにする)
    (umbrella_run / "run.json").write_text("{}", encoding="utf-8")
    write_experiment_name(umbrella_run, "1 mm 以上を雨にした")
    assert client.get(f"/api/results/{first}").json()["title_hint"] == (
        "rain の列を足した、1 mm 以上を雨にした"
    )
    write_experiment_name(umbrella_run, "rain の列を足した")
    assert client.get(f"/api/results/{first}").json()["title_hint"] == (
        "rain の列を足した"
    )

    # 名前を外すと案は無くなる (後の確認のため傘の段の run.json も消す)
    write_experiment_name(weather_run, None)
    write_experiment_name(umbrella_run, None)
    (umbrella_run / "run.json").unlink()
    assert client.get(f"/api/results/{first}").json()["title_hint"] is None

    # 名前を付ける (空白は整え, 長すぎる名前は断り, 空で消す)
    saved = client.put(f"/api/results/{second}/title",
                       json={"title": "  雨だけ   で決める "})
    assert saved.status_code == 200, saved.text
    assert saved.json()["title"] == "雨だけ で決める"
    named = client.get(f"/api/results/{second}").json()
    assert named["title"] == "雨だけ で決める"
    assert named["title_hint"] is None
    assert client.put(f"/api/results/{second}/title",
                      json={"title": "あ" * 61}).status_code == 400
    # 長さは文字 (コードポイント) で数える (画面の [...title].length と同じ)
    emoji = client.put(f"/api/results/{second}/title",
                       json={"title": "☔" * 60})
    assert emoji.status_code == 200, emoji.text
    assert client.put(f"/api/results/{second}/title",
                      json={"title": "☔" * 61}).status_code == 400
    assert client.put(f"/api/results/{second}/title",
                      json={"title": "雨だけ で決める"}).status_code == 200
    assert client.put(f"/api/results/{first}/title",
                      json={"title": "c あり"}).json()["title"] == "c あり"
    assert client.put(f"/api/results/{first}/title",
                      json={"title": " "}).json()["title"] is None

    # 同じ問題の結果どうしは比べられる (選んだ順によらず推論した順の違い)
    compare = client.get(
        f"/api/results/compare?ids={second},{first}"
    ).json()
    assert compare["comparable"] is True
    assert compare["chain"] is True
    assert compare["basis"] == ["problem"]
    assert compare["changes"] == [{
        "from": first, "to": second,
        "items": ["2 段目「傘」から c の列を外した"],
    }]
    assert [r["title"] for r in compare["results"]] == ["雨だけ で決める", None]
    # 目的変数は同じ. 表に出す説明を段ごとに足す
    assert compare["same_target"] is True
    shown = compare["results"][0]["chain"]["parts"][1]
    assert shown["target_text"] == "label"
    assert shown["data_text"].endswith(" 行)")
    # 学習のときの記録を残していない前の結果は, 今の登録からたどる
    saved_file = tmp_path / "home" / "results" / first / "result.yaml"
    saved_meta = yaml.safe_load(saved_file.read_text(encoding="utf-8"))
    for item in saved_meta["chain"]["parts"]:
        item.pop("trained")
    saved_file.write_text(
        yaml.safe_dump(saved_meta, allow_unicode=True), encoding="utf-8"
    )
    refilled = client.get(
        f"/api/results/compare?ids={second},{first}"
    ).json()
    assert refilled["same_target"] is True
    assert refilled["results"][1]["chain"]["parts"][1]["trained"][
        "target"
    ] == ["label"]
    assert compare["results"][0]["ahead_tally"]["outcomes"] is not None

    # 推論パッケージ 1 つの結果と混ぜた組は比べない
    single = client.post(f"/api/bundles/{umbrella}/predict",
                         json={"source": str(source)})
    assert single.status_code == 201, single.text
    mixed = client.get(
        f"/api/results/compare?ids={first},{single.json()['id']}"
    ).json()
    assert mixed["comparable"] is False
    assert "段をつないだ結果" in mixed["reasons"][0]
    assert mixed["changes"] == []

    # 鍵を待つ間に結果を消された場合は 404 (結果を探すときは読め, 鍵を
    # 取った後の読み込みで無くなっている)
    calls: list[Path] = []
    real = api.read_meta

    def gone(place: Path) -> dict[str, Any]:
        calls.append(place)
        if len(calls) > 1:
            raise FileNotFoundError(place)
        return real(place)

    monkeypatch.setattr(api, "read_meta", gone)
    missing = client.put(f"/api/results/{first}/title", json={"title": "x"})
    assert missing.status_code == 404, missing.text


def test_chain_fresh_experiment(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    段に分けた問題で, 段を学習し直した新しい実験を自動で登録し, 段をつなぐ
    推論へ案内し, 段をつなぐ画面の推論するデータの既定が前に推論した
    ファイルになることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    def progress() -> Any:
        return client.get(
            "/api/progress", params={"problem": PROBLEM_ID}
        ).json()

    # 段ごとの実験の出力先に推論パッケージを置き, 自動で登録する
    places = chained_problem(pathfinder_home, tmp_path / "projects")
    runs = {}
    for key in ("weather", "umbrella"):
        made = create_part(client, f"{key} の元", places[key])
        entry = client.get(f"/api/bundles/{made}").json()
        runs[key] = places[key]["run"] / "inference"
        shutil.copytree(entry["path"], runs[key])
        assert client.delete(f"/api/bundles/{made}").status_code in (
            200, 204
        )
    body = client.post(f"/api/problems/{PROBLEM_ID}/bundle").json()
    assert body["created"] is True and body["chained"] is True
    view = client.get(f"/api/chains/{PROBLEM_ID}").json()
    assert view["source"] is None
    chosen = {part["id"]: part["selected"] for part in view["parts"]}

    # 段をつないで推論すると, 結論の画面へ案内し, 推論したファイルが段を
    # つなぐ画面の既定になる
    source = tmp_path / "new.csv"
    pd.read_csv(places["csv"]).head(5).to_csv(source, index=False)
    first = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": chosen, "source": str(source),
    })
    assert first.status_code == 201, first.text
    assert progress()["next"]["path"] == f"/results/{first.json()['id']}"
    view = client.get(f"/api/chains/{PROBLEM_ID}").json()
    assert view["source"] == str(source.resolve())

    # 傘の段を学習し直すと, 推論の段階は stale で, 開くと登録して段を
    # つなぐ推論へ案内する (古い結果の結論へは案内しない. 結果の時刻は
    # 秒の単位なので, 秒を変えてから登録する)
    time.sleep(1.1)
    newer = places["umbrella"]["run"].parent / "00-00-01" / "inference"
    shutil.copytree(runs["umbrella"], newer)
    time.sleep(0.01)
    stamp = time.time()
    os.utime(newer / "inference.yaml", (stamp, stamp))
    body = progress()
    assert body["state"] == "stale" and body["back"] == "train"
    assert body["summary"] == (
        "2 段目「傘」に、まだ推論パッケージを登録していない新しい実験が"
        "あります。"
    )
    assert body["next"]["label"] == "段をつないで推論する"
    assert body["next"]["path"] is None

    # 自動の登録は傘の段の新しい実験だけを登録し, 段の既定にする
    body = client.post(f"/api/problems/{PROBLEM_ID}/bundle").json()
    assert body["created"] is True and body["chained"] is True
    assert body["bundle"]["path"] == str(newer.resolve())
    view = client.get(f"/api/chains/{PROBLEM_ID}").json()
    selected = {part["id"]: part["selected"] for part in view["parts"]}
    assert selected["天気"] == chosen["天気"]
    assert selected["傘"] == body["bundle"]["id"]

    # 新しい推論パッケージで推論するまでは, 前の結果があっても済みにせず
    # 古いにし, 段をつなぐ画面へ案内する
    body = progress()
    assert body["state"] == "stale" and body["back"] == "train"
    assert body["summary"] == (
        "新しい推論パッケージで、まだ段をつないで推論していません。"
    )
    assert body["next"]["label"] == "段をつないで推論する"
    assert body["next"]["path"] == f"/chains/{PROBLEM_ID}"

    # 推論すると, その結果の結論へ案内する (結果の識別子は秒の単位で
    # 並ぶので, 秒を変えてから推論する)
    time.sleep(1.1)
    second = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": selected, "source": str(source),
    })
    assert second.status_code == 201, second.text
    body = progress()
    assert body["state"] == "done"
    assert body["next"]["path"] == f"/results/{second.json()['id']}"

    # 登録した後に前の推論パッケージを選び直して推論した結果も, ユーザーが
    # 選んだものとして結論を指す
    time.sleep(1.1)
    third = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": chosen, "source": str(source),
    })
    assert third.status_code == 201, third.text
    assert progress()["next"]["path"] == f"/results/{third.json()['id']}"

    # 推論したファイルが無くなれば, 既定は空
    source.unlink()
    assert client.get(f"/api/chains/{PROBLEM_ID}").json()["source"] is None


def test_predict_chain_user_code_error(
    client: TestClient, chained: dict[str, Any], tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    段をつないだ推論で, 推論パッケージのモデル (ユーザーのコード) が投げた
    組み込みの例外が, 固定の文に替わらず種類と文のまま出ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        推論を差し替える pytest の fixture

    Returns
    ----------
    None
    """
    source = tmp_path / "new.csv"
    pd.read_csv(chained["csv"]).head(5).to_csv(source, index=False)

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("mat1 and mat2 shapes cannot be multiplied")

    monkeypatch.setattr(ml_inference, "infer", broken)
    bundles = {"天気": chained["weather"], "傘": chained["umbrella"]}
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": bundles, "source": str(source),
    })
    assert response.status_code == 400, response.text
    detail = response.json()["detail"]
    assert "で推論できません: RuntimeError: mat1 and mat2 shapes" in detail
