"""
列でない出力 (時間の区間) の推論パッケージを, 出力の形が同じ問題の設定に
つなぎ, 食い違いを出力の形と目的の列で出すことのテスト
"""
import shutil
from pathlib import Path
from typing import Any

import ml_quest
import pytest
from fastapi.testclient import TestClient
from ml_quest import answer, example_problem, get_value
from ml_quest.problem import set_value
from test_segments_bundle import segments_bundle

from ml_provide.app import create_app

# テストで使うトークン
TOKEN = "test-token"

# 段が 1 つの問題の設定の役割の鍵
PART = "ml.parts.0"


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


def output_problem(kind: str) -> dict[str, Any]:
    """
    見本の課題を, 音声のフォルダから正解の種類と出力の形が kind の問題に
    した問題の設定を作る関数

    Parameters
    ----------
    kind: str
        正解の種類と出力の形 (segments か text)

    Returns
    ----------
    problem: dict[str, Any]
        後ろの段階に渡せる問題の設定 (目的の列は segments)
    """
    metrics = {"segments": "segment_error", "text": "cer"}
    problem = example_problem("総菜を作る量")
    columns = [*get_value(problem, "information.columns"), "segments"]
    for key, value in (("information.columns", columns),
                       (f"{PART}.target.kind", kind),
                       (f"{PART}.output", kind),
                       (f"{PART}.evaluation.metric", metrics[kind])):
        problem = answer(problem, key, value)
    set_value(problem, "data.loader", "audio_folder")
    problem = answer(problem, f"{PART}.target.column", "segments")

    return problem


def test_link_segments_problem(client: TestClient, tmp_path: Path) -> None:
    """
    時間の区間の推論パッケージが, 出力の形が同じ問題につながり, 出力の形
    ごとの結論を作ることを文で出し, 出力の形が違う問題とは食い違いを出す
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
    # 推論パッケージの上の問題の設定は, 出力の形が同じなら候補になる
    project = tmp_path / "project"
    problem = output_problem("segments")
    ml_quest.save_problem(problem, project)
    place = segments_bundle(tmp_path / "work")
    copy = project / "experiments" / "run" / "bundle"
    shutil.copytree(place, copy)
    bundle = client.post("/api/bundles", json={"path": str(copy)}).json()
    url = f"/api/bundles/{bundle['id']}/problem"
    state = client.get(url).json()
    assert state["hint"] == str(project / "problem.yaml")

    # つなぐと, 意思決定は付けず, 出力の形ごとの結論を作ることを言う.
    # 出力の形と目的の列が同じなので食い違いは無い
    state = client.put(url, json={"path": str(project)})
    assert state.status_code == 200, state.text
    linked = state.json()["linked"]
    assert linked["handled"] is False and linked["decision"] is None
    assert linked["output"] == "時間の区間"
    assert linked["text"] == (
        "この問題の出力は時間の区間です。意思決定は付けず、結論は出力の形"
        "ごとの決め方で出します。"
    )
    assert linked["issues"] == []

    # 同じ問題の出力の形を文に替えると, 食い違いを出す
    ml_quest.save_problem(
        {**output_problem("text"), "created_at": problem["created_at"]},
        project
    )
    linked = client.get(url).json()["linked"]
    assert linked["issues"] == [
        "問題の出力の形 文 と、推論パッケージの出力の形 時間の区間 が違います "
        "(別の問題かもしれません)。"
    ]

    # 出力の形の違う問題は, 推論パッケージの上にあっても候補にしない
    client.put(url, json={"path": ""})
    assert client.get(url).json()["hint"] is None


def test_register_links_segments_problem(
    client: TestClient, tmp_path: Path
) -> None:
    """
    ML-Studio で選んだ問題の識別子を付けて時間の区間の推論パッケージを
    登録すると, 出力の形が同じ問題ならつなぎ, 違えば理由を言ってつながない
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
    problems = tmp_path / "pathfinder" / "problems"
    ml_quest.save_problem(output_problem("segments"), problems / "seg")
    ml_quest.save_problem(output_problem("text"), problems / "speech")
    place = segments_bundle(tmp_path / "work")

    # 出力の形が同じ問題はつなぐ
    response = client.post(
        "/api/bundles", json={"path": str(place), "problem": "seg"}
    )
    assert response.status_code == 201, response.text
    linked = response.json()
    assert linked["problem"] == str(
        (problems / "seg" / "problem.yaml").resolve()
    )
    assert linked["problem_note"] is None

    # 出力の形が違う問題は, 列の予測でないことでなく出力の形の違いを言う
    other = tmp_path / "other"
    shutil.copytree(place, other)
    response = client.post(
        "/api/bundles", json={"path": str(other), "problem": "speech"}
    )
    assert response.status_code == 201, response.text
    found = response.json()
    assert found.get("problem") is None
    assert found["problem_note"].startswith(
        "問題 speech は推論に渡せません (問題の出力の形が推論パッケージの"
        "出力の形 (時間の区間) と違うか、問題の設定の段階で直すところが"
        "あります)。"
    )


def test_link_region_problem(client: TestClient, tmp_path: Path) -> None:
    """
    画像の領域の推論パッケージ (出力の形 mask) が, 問題の設定の出力の形
    region (呼び方の違う領域) の問題につながり, 列の予測の問題とは出力の
    形の食い違いを出すことを確かめる関数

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
    # 図形の写真の見本の正解を領域にした問題
    problem = example_problem("図形の写真の仕分け (自前の学習)")
    for key, value in ((f"{PART}.target.kind", "mask"),
                       (f"{PART}.output", "region"),
                       (f"{PART}.evaluation.metric", "miou")):
        problem = answer(problem, key, value)
    place = tmp_path / "region"
    ml_quest.save_problem(problem, place)
    added = client.post("/api/samples").json()
    mask = next(b for b in added if "図形の領域" in b["name"])
    url = f"/api/bundles/{mask['id']}/problem"
    state = client.put(url, json={"path": str(place)})
    assert state.status_code == 200, state.text
    linked = state.json()["linked"]
    assert linked["output"] == "領域" and linked["issues"] == []

    # 列の予測の問題は, つなげても出力の形の違いを言う
    other = tmp_path / "shop"
    ml_quest.save_problem(example_problem("総菜を作る量"), other)
    client.put(url, json={"path": ""})
    linked = client.put(url, json={"path": str(other)}).json()["linked"]
    assert "問題の出力の形 値 と、推論パッケージの出力の形 領域 が違います" in (
        linked["issues"][-1]
    )
