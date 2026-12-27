import os
import shutil
from pathlib import Path
from typing import Any, Optional
from unittest import mock

import ml_inference
import ml_quest
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model
from samples import CLASSIFICATION_SAMPLE

from ml_provide.app import create_app
from ml_provide.member_ids import id_candidates, restore_ids
from ml_provide.splits import find_test_split

# テストで使うトークン
TOKEN = "test-token"

# 実験の場所 (出力先からの名前/日付/時刻)
RUN = Path("outputs") / "churn" / "2026-11-28" / "10-00-00"


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """
    一時ディレクトリを保存場所にしたアプリのクライアントを作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    client: TestClient
        トークン付きのクライアント
    """
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    )
    client = TestClient(app, headers={"x-provide-token": TOKEN})

    return client


def linear_spec(width: int, outputs: int) -> dict[str, Any]:
    """
    全結合の 1 層のモデルの定義を返す関数

    Parameters
    ----------
    width: int
        入力の列の数
    outputs: int
        出力の幅

    Returns
    ----------
    spec: dict[str, Any]
        ML-ModelControl の定義
    """
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, width]}},
        "nodes": {
            "head": {
                "unit": "nn.Linear",
                "params": {"in_features": width, "out_features": outputs},
                "inputs": "x",
            }
        },
        "outputs": {"logits": "head"},
    }

    return spec


def write_experiment(
    project: Path, dataset: str = "data/dataset",
    task: str = "classification", members: bool = False
) -> Path:
    """
    学習のプロジェクト, 書き出したデータセット, 実験と実験の中の推論パッケージを
    作る関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    dataset: str = "data/dataset"
        実験の config.yaml の data.dataset に書く場所
    task: str = "classification"
        classification (解約の 2 クラス) か regression (目的の列 label を
        対数と標準化で変換した数)
    members: bool = False
        真なら会員の ID の列 member_id を元のデータに持たせ (目的の列は
        ID から決まる), 前処理で落とす

    Returns
    ----------
    bundle: Path
        実験の中の推論パッケージ (inference)
    """
    # ML-Found のプロジェクトの目印と, ワンホットと標準化のデータセット
    # (分割のファイルは前処理の後の列なので, 前処理を 2 度かけると止まる)
    (project / "configs" / "default").mkdir(parents=True)
    (project / "configs" / "default" / "train.yaml").write_text(
        "data: {}\n", encoding="utf-8"
    )
    rng = np.random.default_rng(0)
    frame = pd.DataFrame({
        "plan": rng.choice(["月", "年"], size=120),
        "a": rng.normal(size=120),
        "label": rng.choice(["続く", "解約"], size=120)
        if task == "classification" else rng.uniform(10, 100, size=120),
    })
    if members:
        # 目的の列は ID の番号から決まる (戻した ID が行と合うかを見る)
        frame.insert(0, "member_id", [f"M{i:03d}" for i in range(120)])
        frame.insert(1, "code", [f"C{i:03d}" for i in range(120)])
        frame["label"] = (
            ["解約" if i % 3 == 0 else "続く" for i in range(120)]
            if task == "classification"
            else [float(i + 1) for i in range(120)]
        )
    (project / "data").mkdir()
    frame.to_csv(project / "data" / "churn.csv", index=False)
    recipe = {
        "format_version": 1, "target": "label", "task": task,
        "steps": [*([{"op": "drop_columns", "columns": ["member_id", "code"]}]
                    if members else []),
                  {"op": "one_hot", "columns": ["plan"]},
                  *([{"op": "log", "columns": ["label"]}]
                    if task == "regression" else []),
                  {"op": "standardize", "columns": "auto"}],
        "split": {"method": "random", "valid": 0.2, "test": 0.25,
                  "seed": 0},
    }
    export_dataset(
        load_data(project / "data" / "churn.csv"), recipe,
        project / "data" / "dataset"
    )

    # 実験の記録と, 実験の中の推論パッケージ
    run = project / RUN
    run.mkdir(parents=True)
    (run / "run.json").write_text("{}", encoding="utf-8")
    (run / "config.yaml").write_text(
        yaml.safe_dump({"data": {"dataset": dataset}}), encoding="utf-8"
    )
    spec = linear_spec(3, 2 if task == "classification" else 1)
    torch.save(build_model(spec, seed=0).state_dict(), run / "w.pt")
    bundle = run / "inference"
    ml_inference.make_bundle(
        bundle, spec, project / "data" / "dataset", run / "w.pt",
        name="解約"
    )

    return bundle


def register(client: TestClient, bundle: Path) -> dict[str, Any]:
    """
    場所を指定して推論パッケージを登録する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    bundle: Path
        推論パッケージのディレクトリ

    Returns
    ----------
    entry: dict[str, Any]
        登録と説明
    """
    response = client.post("/api/bundles", json={"path": str(bundle)})
    assert response.status_code == 201, response.text
    entry: dict[str, Any] = response.json()

    return entry


def test_predict_test_split(client: TestClient, tmp_path: Path) -> None:
    """
    実験から登録した推論パッケージで, 元のデータセットのテスト用の分割を見つけて
    推論し, 結果から測り直せることを確かめる関数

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
    # 推論パッケージから実験, config の data.dataset, dataset.yaml の順に見つける
    project = tmp_path / "project"
    entry = register(client, write_experiment(project))
    found = client.get(f"/api/bundles/{entry['id']}/test-split").json()
    dataset = (project / "data" / "dataset").resolve()
    assert found["split"] == "test" and found["reason"] is None
    assert found["dataset"] == str(dataset)
    assert found["experiment"] == str((project / RUN).resolve())
    assert found["rows"] == 30

    # 名前だけを渡して推論する (前処理を 2 度かけない)
    response = client.post(
        f"/api/bundles/{entry['id']}/predict",
        json={"split": "test", "decision": {}},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["summary"]["rows"] == 30
    assert result["source"] == (
        f"元のデータセットのテスト用の分割 ({dataset} の test)"
    )
    meta = yaml.safe_load(
        (tmp_path / "home" / "results" / result["id"] / "result.yaml")
        .read_text(encoding="utf-8")
    )
    assert meta["format_version"] == 5
    assert meta["split"] == {"dataset": str(dataset), "name": "test"}
    assert meta["source_path"] is None
    rows = client.get(f"/api/results/{result['id']}/rows",
                      params={"offset": 0, "limit": 50}).json()
    assert set(r["label"] for r in rows["rows"]) <= {"続く", "解約"}

    # 結果の分割で測り直せ, 列の重要度と 1 行の理由は理由付きで断る
    measured = client.post(f"/api/results/{result['id']}/remeasure",
                           json={"write": False})
    assert measured.status_code == 200, measured.text
    assert measured.json()["rows"] == 30
    explained = client.post(f"/api/results/{result['id']}/explain")
    assert explained.status_code == 400
    assert "前処理の前の列" in explained.json()["detail"]
    reason = client.post(f"/api/results/{result['id']}/rows/0/reason")
    assert reason.status_code == 400

    # 同じ分割の結果どうしは同じ入力として比べる
    again = client.post(
        f"/api/bundles/{entry['id']}/predict",
        json={"split": "test", "decision": {}},
    ).json()
    compared = client.get("/api/results/compare",
                          params={"ids": f"{result['id']},{again['id']}"})
    assert "source" in compared.json()["basis"]

    # 記録の分割のデータセットを書き換えた結果は, 見つけ直した分割と違う
    # ので読まない (プロジェクトの外の同じ中身のコピーも)
    place = tmp_path / "home" / "results" / result["id"] / "result.yaml"
    recorded = place.read_text(encoding="utf-8")
    copy = tmp_path / "copy"
    shutil.copytree(dataset, copy)
    changed = yaml.safe_load(recorded)
    changed["split"]["dataset"] = str(copy)
    place.write_text(yaml.safe_dump(changed, allow_unicode=True),
                     encoding="utf-8")
    response = client.post(f"/api/results/{result['id']}/remeasure",
                           json={"write": False})
    assert response.status_code == 400
    assert "推論したときの分割のデータセットと違います" in (
        response.json()["detail"]
    )
    place.write_text(recorded, encoding="utf-8")

    # データセットが消えた分割の結果は, その理由で断る
    moved = dataset.with_name("moved")
    dataset.rename(moved)
    response = client.post(f"/api/results/{result['id']}/remeasure",
                           json={"write": False})
    assert response.status_code == 400
    assert "記録した分割のデータセットを推論パッケージの実験から見つけられません" in (
        response.json()["detail"]
    )
    moved.rename(dataset)

    # 反映して保存場所にコピーした推論パッケージも, コピー元の実験から見つける
    saved = client.post(f"/api/results/{result['id']}/remeasure",
                        json={"write": True}).json()
    assert saved["copied_to"]
    moved = client.get(f"/api/bundles/{entry['id']}/test-split").json()
    assert moved["dataset"] == str(dataset)


def test_split_request_errors(client: TestClient, tmp_path: Path) -> None:
    """
    選べない分割の名前と, 分割と他の入力を一緒に渡す要求を断ることを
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
    # 画面からは test の名前だけ (場所は受け取らない)
    project = tmp_path / "project"
    entry = register(client, write_experiment(project))
    url = f"/api/bundles/{entry['id']}/predict"
    response = client.post(url, json={"split": "train"})
    assert response.status_code == 400
    assert "test だけ" in response.json()["detail"]
    response = client.post(
        url, json={"split": "test", "source": str(project / "data")}
    )
    assert response.status_code == 400
    response = client.post(url, json={"split": "../x"})
    assert response.status_code == 400
    response = client.post(url, json={"split": "test", "texts": ["a"]})
    assert response.status_code == 400
    response = client.post(url, json={"split": "test", "forecast": True})
    assert response.status_code == 400


def test_split_not_found(client: TestClient, tmp_path: Path) -> None:
    """
    実験の外の推論パッケージ, データセットの記録の無い実験, プロジェクトの外を指す
    データセットでは, 理由を返して推論もしないことを確かめる関数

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
    # .. でプロジェクトの外 (同じ中身のコピー) を指すデータセット
    project = tmp_path / "project"
    bundle = write_experiment(project, dataset="../outside")
    outside = tmp_path / "outside"
    shutil.copytree(project / "data" / "dataset", outside)
    entry = register(client, bundle)
    found = client.get(f"/api/bundles/{entry['id']}/test-split").json()
    assert found["split"] is None
    assert "プロジェクトの外" in found["reason"]
    response = client.post(f"/api/bundles/{entry['id']}/predict",
                           json={"split": "test"})
    assert response.status_code == 400
    assert "プロジェクトの外" in response.json()["detail"]

    # リンクで外を指すデータセットと, 絶対パスで外を指すデータセット
    run = project / RUN
    (project / "data" / "link").symlink_to(outside)
    for place in ("data/link", str(outside)):
        (run / "config.yaml").write_text(
            yaml.safe_dump({"data": {"dataset": place}}), encoding="utf-8"
        )
        assert "プロジェクトの外" in str(find_test_split(entry)["reason"])

    # たどれない場所 (無いユーザーの ~, リンクの輪) は 500 でなく理由
    (project / "data" / "loop").symlink_to(project / "data" / "loop")
    for place in ("~nosuchuser-for-test/x", "data/loop"):
        (run / "config.yaml").write_text(
            yaml.safe_dump({"data": {"dataset": place}}), encoding="utf-8"
        )
        response = client.get(f"/api/bundles/{entry['id']}/test-split")
        assert response.status_code == 200
        assert response.json()["split"] is None
        assert response.json()["reason"]

    # リンクの dataset.yaml は読まない
    linked = project / "data" / "linked"
    linked.mkdir()
    (linked / "dataset.yaml").symlink_to(
        project / "data" / "dataset" / "dataset.yaml"
    )
    (run / "config.yaml").write_text(
        yaml.safe_dump({"data": {"dataset": "data/linked"}}),
        encoding="utf-8"
    )
    assert "読めません" in str(find_test_split(entry)["reason"])

    # 記録の無い実験 (task.yaml の dataset.path も無い)
    (run / "config.yaml").write_text("data: {}\n", encoding="utf-8")
    assert "data.dataset" in str(find_test_split(entry)["reason"])

    # task.yaml の dataset.path で見つける
    (run / "task.yaml").write_text(
        yaml.safe_dump({"dataset": {"path": "data/dataset"}}),
        encoding="utf-8"
    )
    assert find_test_split(entry)["split"] == "test"

    # テスト用の分割の無いデータセットと, 分割のファイルが外を指す説明
    info_file = project / "data" / "dataset" / "dataset.yaml"
    info = yaml.safe_load(info_file.read_text(encoding="utf-8"))
    info_file.write_text(yaml.safe_dump({**info, "splits": {
        k: v for k, v in info["splits"].items() if k != "test"
    }}), encoding="utf-8")
    assert "テスト用の分割がありません" in str(
        find_test_split(entry)["reason"]
    )
    info_file.write_text(yaml.safe_dump({**info, "splits": {
        **info["splits"], "test": {"file": "../churn.csv", "rows": 30}
    }}), encoding="utf-8")
    assert "読めません" in str(find_test_split(entry)["reason"])


def test_split_outside_experiment(
    client: TestClient, tmp_path: Path
) -> None:
    """
    実験の外 (run.json の無い場所) の推論パッケージでは, テスト用の分割を選べない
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
    # 実験の run.json を消した推論パッケージ
    project = tmp_path / "project"
    bundle = write_experiment(project)
    (project / RUN / "run.json").unlink()
    entry = register(client, bundle)
    found = client.get(f"/api/bundles/{entry['id']}/test-split").json()
    assert found["split"] is None
    assert "実験" in found["reason"]


def test_regression_split_backtest(
    client: TestClient, tmp_path: Path
) -> None:
    """
    目的の列を変換した回帰の推論パッケージで, テスト用の分割を推論し, 元の値に
    戻った目的の列でたどり直せることを確かめる関数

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
    # 量を決める意思決定で分割を推論し, 結果からたどり直す
    project = tmp_path / "project"
    entry = register(
        client, write_experiment(project, task="regression")
    )
    decision = {"type": "quantity", "under_cost": 9, "over_cost": 1}
    response = client.post(
        f"/api/bundles/{entry['id']}/predict",
        json={"split": "test", "decision": decision},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    rows = client.get(f"/api/results/{result['id']}/rows",
                      params={"offset": 0, "limit": 50}).json()
    assert all(10 <= r["label"] <= 100 for r in rows["rows"])
    traced = client.post(f"/api/results/{result['id']}/backtest")
    assert traced.status_code == 200, traced.text
    assert traced.json()["backtest"]["rows"] == 30



def link_members(
    client: TestClient, entry: dict[str, Any], project: Path,
    forbidden: Optional[list[str]] = None, source: Optional[Path] = None,
    options: Optional[dict[str, Any]] = None
) -> None:
    """
    会員の元のデータを持つ問題の設定を書き, 推論パッケージにつなぐ関数

    Parameters
    ----------
    client: TestClient
        クライアント
    entry: dict[str, Any]
        登録した推論パッケージ
    project: Path
        プロジェクトのディレクトリ
    forbidden: Optional[list[str]] = None
        使ってはいけない列の答え (省くと member_id)
    source: Optional[Path] = None
        問題の設定のデータの場所 (省くとプロジェクトの元のデータ)
    options: Optional[dict[str, Any]] = None
        問題の設定のデータの読み方の設定

    Returns
    ----------
    None
    """
    # 元のデータの場所と使ってはいけない列だけを持つ問題の設定
    problem = ml_quest.example_problem(CLASSIFICATION_SAMPLE)
    problem = ml_quest.attach_data(
        problem, source or project / "data" / "churn.csv", options=options
    )
    for key, value in (
        ("information.columns",
         ["member_id", "code", "plan", "a", "label"]),
        (f"{ml_quest.PART}.target.column", "label"),
        (f"{ml_quest.PART}.positive", "解約"),
        ("information.known", ["plan", "a"]),
        ("information.forbidden", ["member_id"] if forbidden is None else forbidden),
    ):
        problem = ml_quest.answer(problem, key, value)
    ml_quest.save_problem(problem, project)
    response = client.put(
        f"/api/bundles/{entry['id']}/problem",
        json={"path": str(project / "problem.yaml")},
    )
    assert response.status_code == 200, response.text


def test_split_restores_member_ids(
    client: TestClient, tmp_path: Path
) -> None:
    """
    テスト用の分割の結果の表に, 前処理で落ちた会員の ID の列が戻り,
    意思決定で選んだ行が ID で分かることを確かめる関数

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
    # 問題の設定の元のデータから, 分割の行の並びで ID を戻す
    project = tmp_path / "project"
    entry = register(client, write_experiment(project, members=True))
    link_members(client, entry, project)
    decision = {"type": "select", "positive": "解約", "value": 100,
                "cost": 10, "effect": 1.0}
    response = client.post(
        f"/api/bundles/{entry['id']}/predict",
        json={"split": "test", "decision": decision},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["ids"] == {"columns": ["member_id"], "note": None}
    assert "member_id" in result["columns"]
    rows = client.get(f"/api/results/{result['id']}/rows",
                      params={"limit": 50}).json()
    assert rows["total"] == 30
    assert rows["columns"].index("member_id") < rows["columns"].index("status")
    ids = [r["member_id"] for r in rows["rows"]]
    assert len(set(ids)) == 30

    # 元の値に戻した目的の列は ID から決まる値と合う (行と ID が対応)
    for row in rows["rows"]:
        number = int(row["member_id"][1:])
        assert row["label"] == ("解約" if number % 3 == 0 else "続く")

    # 意思決定で選んだ行 (action が真) が, ID で分かる
    chosen = [r for r in rows["rows"] if r["action"] is True]
    assert chosen
    assert all(r["member_id"] for r in chosen)
    assert {r["member_id"] for r in chosen} <= set(ids)

    # CSV にも ID の列が入る (CSV は行の位置の列を持たず ID が先頭)
    csv = client.get(f"/api/results/{result['id']}/download")
    assert csv.status_code == 200
    assert csv.text.lstrip("\ufeff").splitlines()[0].split(",")[0] == "member_id"


def test_split_ids_not_restored(client: TestClient, tmp_path: Path) -> None:
    """
    ID の列を戻せない場合 (問題の設定が無い, ID の列が答えに無い, 元の
    データが無い, 元のデータが変わった) は表をそのまま出し, 理由を残す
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
    # 問題の設定をつないでいない
    project = tmp_path / "project"
    entry = register(client, write_experiment(project, members=True))
    url = f"/api/bundles/{entry['id']}/predict"
    body = {"split": "test", "decision": {}}
    result = client.post(url, json=body).json()
    assert result["ids"]["columns"] == []
    assert "問題の設定をつないでいません" in result["ids"]["note"]
    assert "member_id" not in result["columns"]

    # ID の列が答えに無い
    link_members(client, entry, project, forbidden=[])
    result = client.post(url, json=body).json()
    assert "問題の設定に ID の列がありません" in result["ids"]["note"]

    # 元のデータが学習のときと違う (大きさが変わった)
    link_members(client, entry, project)
    data = project / "data" / "churn.csv"
    original = data.read_text(encoding="utf-8")
    data.write_text(original + "M999,月,0.0,続く\n", encoding="utf-8")
    result = client.post(url, json=body).json()
    assert "元のデータが学習のときから変わっています" in (
        result["ids"]["note"]
    )

    # 元のデータが無い
    data.unlink()
    result = client.post(url, json=body).json()
    assert "元のデータがありません" in result["ids"]["note"]
    assert result["summary"]["rows"] == 30


def test_file_predict_keeps_ids(client: TestClient, tmp_path: Path) -> None:
    """
    手元のファイルを選んだ推論は, 元から入っている ID の列を変えず,
    ID を戻す処理も動かないことを確かめる関数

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
    # 前処理の前の列 (ID も) を持つファイルは, 推論パッケージの前処理が ID を落とす
    # が, 結果の表の元の列には残る
    project = tmp_path / "project"
    entry = register(client, write_experiment(project, members=True))
    source = project / "data" / "churn.csv"
    response = client.post(
        f"/api/bundles/{entry['id']}/predict",
        json={"source": str(source), "decision": {}},
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["ids"] is None
    rows = client.get(f"/api/results/{result['id']}/rows",
                      params={"limit": 200}).json()
    assert rows["total"] == 120
    assert [r["member_id"] for r in rows["rows"]] == [
        f"M{i:03d}" for i in range(120)
    ]


def test_id_candidates() -> None:
    """
    使ってはいけない列のうち, 値が揃って重ならない列だけを ID にする
    ことを確かめる関数

    Returns
    ----------
    None
    """
    # 連絡したかのような重なる列と, 欠けのある列と, 元のデータに無い列は除く
    problem = {"information": {
        "forbidden": ["member_id", "contacted", "code", "missing"]
    }}
    raw = pd.DataFrame({
        "member_id": ["a", "b", "c"], "contacted": ["yes", "no", "yes"],
        "code": ["x", None, "z"],
    })
    assert id_candidates(problem, raw) == ["member_id"]


def test_split_ids_other_cases(client: TestClient, tmp_path: Path) -> None:
    """
    元のデータの読み方が学習のときの記録から決まること, 同じ大きさで
    中身が違うデータと, 複数の ID の候補を戻さないこと, 回帰の分割でも
    ID が行と対応することを確かめる関数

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
    # 回帰の分割: 目的の列は ID の番号 + 1. 問題の設定の読み方の設定が
    # 違っても, 学習のときの記録の読み方で読むので戻る
    project = tmp_path / "project"
    entry = register(
        client, write_experiment(project, task="regression", members=True)
    )
    link_members(client, entry, project, options={"sep": ";"})
    url = f"/api/bundles/{entry['id']}/predict"
    body = {"split": "test", "decision": {}}
    result = client.post(url, json=body).json()
    assert result["ids"] == {"columns": ["member_id"], "note": None}
    rows = client.get(f"/api/results/{result['id']}/rows",
                      params={"limit": 50}).json()
    assert len(rows["rows"]) == 30
    for row in rows["rows"]:
        assert row["label"] == pytest.approx(int(row["member_id"][1:]) + 1)

    # 同じ大きさで中身が違う元のデータは戻さない (更新時刻が違う)
    data = project / "data" / "churn.csv"
    text = data.read_text(encoding="utf-8")
    data.write_text(text.replace("M000", "X000"), encoding="utf-8")
    stat = data.stat()
    os.utime(data, (stat.st_atime, stat.st_mtime + 100))
    result = client.post(url, json=body).json()
    assert "元のデータが学習のときから変わっています" in (
        result["ids"]["note"]
    )

    # 一意な文字の列が 2 つあれば候補が複数で戻さない
    data.write_text(text, encoding="utf-8")
    link_members(client, entry, project, forbidden=["member_id", "code"])
    # 更新時刻を学習のときの記録に戻す
    info = yaml.safe_load(
        (project / "data" / "dataset" / "dataset.yaml").read_text("utf-8")
    )
    os.utime(data, (0, info["source"]["modified"]))
    result = client.post(url, json=body).json()
    assert "ID の列の候補が複数あります (member_id、code)" in (
        result["ids"]["note"]
    )


def test_restore_ids_failures(tmp_path: Path) -> None:
    """
    データセットの説明が壊れている, 行の数が合わない, 表に同じ名前の
    列がある, 想定外の失敗のどれでも例外にせず理由を返すことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    write_experiment(project, members=True)
    dataset = project / "data" / "dataset"
    problem = ml_quest.example_problem(CLASSIFICATION_SAMPLE)
    problem = ml_quest.attach_data(problem, project / "data" / "churn.csv")
    problem["information"]["forbidden"] = ["member_id"]
    ml_quest.save_problem(problem, project)
    entry = {"problem": str(project / "problem.yaml")}
    frame = pd.DataFrame({"a": range(30)})

    # 戻る
    restored = restore_ids(entry, str(dataset), frame.copy())
    assert restored["note"] is None and restored["columns"] == ["member_id"]

    # 行の数が合わない
    failed = restore_ids(entry, str(dataset), frame.iloc[:29].copy())
    assert "行の数が合いません" in failed["note"]

    # 表に同じ名前の列がある (表は変えない)
    clash = frame.assign(member_id="x")
    failed = restore_ids(entry, str(dataset), clash)
    assert "同じ名前の列があります" in failed["note"]
    assert list(clash.columns) == ["a", "member_id"]

    # 想定外の失敗は例外にせず理由だけ
    with mock.patch(
        "ml_provide.member_ids.read_rows", side_effect=RuntimeError("x")
    ):
        failed = restore_ids(entry, str(dataset), frame.copy())
    assert failed["columns"] == [] and "想定していない" in failed["note"]

    # dataset.yaml が壊れている
    (dataset / "dataset.yaml").write_text("{: [", encoding="utf-8")
    failed = restore_ids(entry, str(dataset), frame.copy())
    assert "学習のデータセットの説明を読めません" in failed["note"]


def test_id_candidates_types() -> None:
    """
    一意でも小数の列は ID にせず, 整数の列は ID にすることを確かめる関数

    Returns
    ----------
    None
    """
    problem = {"information": {"forbidden": ["income", "number"]}}
    raw = pd.DataFrame({"income": [1.5, 2.5, 3.5], "number": [10, 11, 12]})
    assert id_candidates(problem, raw) == ["number"]
