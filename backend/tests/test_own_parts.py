"""
合うテンプレートの無い段と, 段の間で表の列でないものを渡す問題を, 推論の段階が
どう扱うかを確認するテスト
"""

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import ml_quest
import pytest
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_chains import (
    COMMON,
    PROBLEM_ID,
    chained_problem,
    create_part,
)
from test_progress import POLICIES, make_run, write_result

from ml_provide.progress import packages_text

# 合うテンプレートの無い段の答え (表現を学ぶ段)
OWN_PART = {
    "role": "own", "keeps": ["representation"],
    "what": "気温と湿度から、天気の表現を学ぶ",
    "baseline": "乱数で初期化した表現",
}

# 方策をシミュレータで学ぶ段の答え
POLICY_PART = {
    "keeps": ["behavior"], "role": "effect", "autonomous": True,
    "collect": "simulator", "simulator": "mujoco", "env_id": "Hopper-v5", "unit": "row",
    "output": "effect", "target.source": "intervention",
    "method": "scratch", "what": "台車の動かし方", "baseline": "動かさない",
    "evaluation.metric": "loss",
    "policy.action_limits": "行動の下限: -0.5\n行動の上限: 0.5",
    "policy.stop": "観測の上限: 0.3", "policy.approver": "設備の責任者",
    "policy.fallback": "stop",
}


def save_answers(
    pathfinder: Path, problem: dict[str, Any], answers: dict[str, Any]
) -> dict[str, Any]:
    """
    問題に答えを足し, 直すところが無いことを確認して保存する関数

    Parameters
    ----------
    pathfinder: Path
        ML-Pathfinder の保存場所
    problem: dict[str, Any]
        問題の設定
    answers: dict[str, Any]
        項目の場所ごとの答え

    Returns
    ----------
    problem: dict[str, Any]
        保存した問題の設定
    """
    # 答えの順に足す
    for key, value in answers.items():
        problem = ml_quest.answer(problem, key, value)
    errors = [item for item in ml_quest.check(problem)
              if item["level"] == "error"]
    assert not errors, errors
    folder = pathfinder / "problems" / PROBLEM_ID
    folder.mkdir(parents=True, exist_ok=True)
    ml_quest.save_problem(problem, folder / "problem.yaml")

    return problem


def progress(client: TestClient) -> dict[str, Any]:  # noqa: F811
    """
    推論の段階の進みを読む関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    body: dict[str, Any]
        進み
    """
    response = client.get("/api/progress", params={"problem": PROBLEM_ID})
    assert response.status_code == 200, response.text
    body: dict[str, Any] = response.json()

    return body


@pytest.fixture
def mixed(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> dict[str, Any]:
    """
    天気の段に合うテンプレートが無く, 傘の段がその表現を受け取る問題を用意する関数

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
    places: dict[str, Any]
        chained_problem の場所
    """
    places = chained_problem(pathfinder_home, tmp_path / "projects")
    save_answers(pathfinder_home, places["problem"], {
        **{f"ml.parts.0.{key}": value for key, value in OWN_PART.items()},
        # 前の段の列は無くなったので, つなぎを消して表現を受け取る
        "ml.parts.1.from": None,
        "ml.parts.1.uses": [{"part": "天気", "gives": "representation",
                             "how": "固定して入力に足す"}],
    })

    return places


def test_own_problem_skips_infer(
    client: TestClient, pathfinder_home: Path  # noqa: F811
) -> None:
    """
    合うテンプレートの無い問題は, 理由を添えて推論の段階を要らないとする
    """
    problem = save_answers(pathfinder_home, ml_quest.new_problem("表現"), {
        **COMMON,
        **{f"ml.parts.0.{key}": value for key, value in OWN_PART.items()},
    })
    body = progress(client)
    assert body["state"] == "skip"
    assert "自分で用意する" in body["summary"]

    # 段に分けても, 合うテンプレートのある段が無ければ同じ
    problem = ml_quest.add_part(problem, "認識")
    save_answers(pathfinder_home, problem, {
        **{f"ml.parts.1.{key}": value for key, value in OWN_PART.items()},
        "ml.parts.1.uses": [{"part": "1 段目", "gives": "representation"}],
        "action.part": "認識",
    })
    body = progress(client)
    assert body["state"] == "skip"
    assert "自分で用意する" in body["summary"]


def test_mixed_problem_waits_only_for_templates(
    client: TestClient, mixed: dict[str, Any]  # noqa: F811
) -> None:
    """
    合うテンプレートの無い段の学習と推論パッケージは待たず, 段をつなぐ画面へも
    案内しない
    """
    # 学習が残るのはテンプレートのある段だけ
    body = progress(client)
    assert body["state"] == "blocked" and body["back"] == "train"
    assert body["summary"] == (
        "2 段目「傘」の学習がまだ済んでいません。2 段目「傘」に切り替えて、学習"
        "してください。"
    )

    # 学習が済めば, その段の推論パッケージだけを待つ. 自動では登録しない
    (mixed["umbrella"]["run"] / "run.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    body = progress(client)
    assert body["state"] == "none"
    assert "「傘」" in body["summary"] and "「天気」" not in body["summary"]
    assert body["next"]["path"] == "/?add=experiments"
    outcome = client.post(f"/api/problems/{PROBLEM_ID}/bundle").json()
    assert outcome["created"] is False and outcome["chained"] is False

    # 推論パッケージがあれば, その画面で推論するよう案内する
    umbrella = create_part(client, "傘の推論パッケージ", mixed["umbrella"])
    body = progress(client)
    assert body["state"] == "none"
    assert body["next"]["path"] == f"/bundles/{umbrella}"

    # 推論の結果があれば済み. 段のつなぎは自分で用意すると伝える
    response = client.post(f"/api/bundles/{umbrella}/predict", json={
        "source": str(mixed["csv"])
    })
    assert response.status_code == 201, response.text
    body = progress(client)
    assert body["state"] == "done"
    assert "自分のコードで用意" in body["summary"]
    assert body["next"]["path"].startswith("/results/")


def infer_part(
    client: TestClient, place: dict[str, Path], csv: Path  # noqa: F811
) -> Path:
    """
    段の学習を済ませ, 推論パッケージを実験の出力先に置き, 登録して推論する
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    place: dict[str, Path]
        段の場所 (write_part の paths)
    csv: Path
        推論するデータ

    Returns
    ----------
    packed: Path
        実験の出力先の推論パッケージの場所
    """
    # 作った推論パッケージを, 学習のスクリプトが書き出した場所へ移す
    (place["run"] / "run.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    made = create_part(client, "元", place)
    packed = place["run"] / "inference"
    shutil.copytree(client.get(f"/api/bundles/{made}").json()["path"], packed)
    assert client.delete(f"/api/bundles/{made}").status_code in (200, 204)
    added = client.post("/api/bundles", json={"path": str(packed)})
    assert added.status_code == 201, added.text
    response = client.post(
        f"/api/bundles/{added.json()['id']}/predict",
        json={"source": str(csv)}
    )
    assert response.status_code == 201, response.text

    return packed


@pytest.mark.parametrize("key", ["weather", "umbrella"])
def test_retrained_part_is_stale(
    client: TestClient, pathfinder_home: Path,  # noqa: F811
    tmp_path: Path, key: str
) -> None:
    """
    段をつなぐ画面を使えない問題でも, どの段を学習し直したときも, 新しい推論
    パッケージで推論するまでは済みにしない
    """
    # どちらの段にもテンプレートがあり, 傘の段が天気の段のモデルも受け取る問題
    places = chained_problem(pathfinder_home, tmp_path / "projects")
    save_answers(pathfinder_home, places["problem"], {
        "ml.parts.1.uses": [{"part": "天気", "gives": "model"}],
    })
    packed = {name: infer_part(client, places[name], places["csv"])
              for name in ("weather", "umbrella")}
    body = progress(client)
    assert body["state"] == "done", body

    # 学習し直すと, 実験の一覧から登録するよう案内する (自動では登録しない)
    title = {"weather": "1 段目「天気」", "umbrella": "2 段目「傘」"}[key]
    time.sleep(1.1)
    newer = places[key]["run"].parent / "00-00-01" / "inference"
    shutil.copytree(packed[key], newer)
    stamp = time.time()
    os.utime(newer / "inference.yaml", (stamp, stamp))
    body = progress(client)
    assert (body["state"], body["back"]) == ("stale", "train")
    assert body["summary"] == (
        f"{title}に、まだ推論パッケージを登録していない新しい実験があります。"
    )
    assert body["next"]["path"] == "/?add=experiments"

    # 登録しただけでは, 前の結果があっても済みにしない
    added = client.post("/api/bundles", json={"path": str(newer)}).json()
    body = progress(client)
    assert (body["state"], body["back"]) == ("stale", "train")
    assert body["summary"] == (
        f"{title}の新しく登録した推論パッケージでは、まだ推論していません。"
    )
    assert body["next"]["path"] == f"/bundles/{added['id']}"

    # 推論すれば済み. 結果は最後の段のものへ案内する
    response = client.post(f"/api/bundles/{added['id']}/predict", json={
        "source": str(places["csv"])
    })
    assert response.status_code == 201, response.text
    body = progress(client)
    assert body["state"] == "done"
    result = client.get(f"/api{body['next']['path']}").json()
    last = {entry["path"]: entry["id"]
            for entry in client.get("/api/bundles").json()}
    expected = newer if key == "umbrella" else packed["umbrella"]
    assert result["bundle_id"] == last[str(expected.resolve())]


def test_policy_part_waits_for_policy(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    方策を学ぶ段は, 推論パッケージでなく方策パッケージと, その結果を待つ
    """
    # 1 段目の表現を受け取って, 2 段目が方策をシミュレータで学ぶ問題
    problem = save_answers(pathfinder_home, ml_quest.new_problem("方策"), {
        **COMMON,
        **{f"ml.parts.0.{key}": value for key, value in OWN_PART.items()},
    })
    project = tmp_path / "policy-project"
    problem = ml_quest.add_part(problem, "動作")
    problem["ml"]["parts"][1]["project"] = {"path": str(project.resolve())}
    save_answers(pathfinder_home, problem, {
        **{f"ml.parts.1.{key}": value for key, value in POLICY_PART.items()},
        "ml.parts.1.uses": [{"part": "1 段目", "gives": "representation"}],
        "action.part": "動作",
    })
    assert progress(client)["state"] == "blocked"

    # 学習が済めば, 方策パッケージの登録へ案内する
    packed = make_run(project, str(POLICIES / "box"), "policy")
    (packed.parent / "run.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    body = progress(client)
    assert body["state"] == "none"
    assert "2 段目「動作」の方策パッケージがまだありません" in body["summary"]
    assert body["next"]["path"] == "/policies"

    # 登録すれば, その画面で決めるよう案内し, 結果があれば済み
    made = client.post("/api/policies", json={"path": str(packed)}).json()
    body = progress(client)
    assert body["state"] == "none"
    assert body["summary"] == (
        "2 段目「動作」の方策パッケージはありますが、まだ結果がありません。"
    )
    assert body["next"]["path"] == f"/policies/{made['id']}"
    write_result(tmp_path, "p1", "policy_id", made["id"])
    body = progress(client)
    assert body["state"] == "done" and body["next"] is None
    assert body["summary"].startswith("方策パッケージが 1 件あります。")
    assert "自分のコードで用意" in body["summary"]

    # 学習し直した方策パッケージを登録したら, 結果を作り直すまで古い
    newer = make_run(project, str(POLICIES / "box"), "policy", day="2")
    again = client.post("/api/policies", json={"path": str(newer)}).json()
    body = progress(client)
    assert (body["state"], body["back"]) == ("stale", "train")
    assert body["summary"] == (
        "2 段目「動作」の新しく登録した方策パッケージには、まだ結果がありません。"
    )
    assert body["next"]["path"] == f"/policies/{again['id']}"


def test_mixed_problem_is_not_joined(
    client: TestClient, mixed: dict[str, Any]  # noqa: F811
) -> None:
    """
    表の列でないものを渡す問題は, 段をつなぐ画面を開けない
    """
    listed = client.get("/api/chains").json()
    assert [row["joinable"] for row in listed] == [False]
    response = client.get(f"/api/chains/{PROBLEM_ID}")
    assert response.status_code == 422
    assert "自分のコードでつないで" in response.json()["detail"]


def test_policy_before_prediction(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    方策の後ろに予測の段がある問題は両方のパッケージを待ち, 方策だけを新しく
    すると古くなる. 途中で止めた学習が残した方策パッケージも使え, ほかの
    プロジェクトの方策パッケージは数えない
    """
    # 1 段目の方策が動かした記録を受け取って, 2 段目が傘を予測する問題
    places = chained_problem(pathfinder_home, tmp_path / "projects")
    project = tmp_path / "policy-project"
    problem = places["problem"]
    problem["ml"]["parts"][0]["project"] = {"path": str(project.resolve())}
    save_answers(pathfinder_home, problem, {
        "ml.parts.1.from": None,
        **{f"ml.parts.0.{key}": value for key, value in POLICY_PART.items()},
        "ml.parts.1.uses": [{"part": "天気", "gives": "data"}],
    })
    (places["umbrella"]["run"] / "run.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    assert "1 段目「天気」の学習がまだ" in progress(client)["summary"]

    # 途中で止めた学習でも, 方策パッケージがあれば登録へ進める
    packed = make_run(project, str(POLICIES / "box"), "policy")
    (packed.parent / "run.json").write_text(
        json.dumps({"status": "stopped"}), encoding="utf-8"
    )
    umbrella = create_part(client, "傘の推論パッケージ", places["umbrella"])
    other = make_run(tmp_path / "other", str(POLICIES / "box"), "policy")
    client.post("/api/policies", json={"path": str(other)})
    body = progress(client)
    assert "1 段目「天気」の方策パッケージがまだありません" in body["summary"]

    # 最後の段の結果があれば済み. 数は種類ごとに言う
    first = client.post("/api/policies", json={"path": str(packed)}).json()
    body = progress(client)
    assert body["summary"] == (
        "2 段目「傘」の推論パッケージはありますが、まだ推論していません。"
    )
    write_result(tmp_path, "p1", "policy_id", first["id"])
    response = client.post(f"/api/bundles/{umbrella}/predict", json={
        "source": str(places["csv"])
    })
    assert response.status_code == 201, response.text
    body = progress(client)
    assert body["state"] == "done"
    assert body["next"]["path"].startswith("/results/")

    # 方策だけを新しくすると, その結果ができるまで古い
    newer = make_run(project, str(POLICIES / "box"), "policy", day="2")
    client.post("/api/policies", json={"path": str(newer)})
    body = progress(client)
    assert (body["state"], body["back"]) == ("stale", "train")
    assert body["summary"].startswith("1 段目「天気」の新しく登録した方策")


def test_policy_after_prediction_joined_by_columns(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    予測の後ろに, 前の段の列をつなぐ答えが残る方策の段があっても, 方策の結果が
    あれば済みになることを確認する関数

    方策は環境とのやり取りだけで学び, 表の列を読まないので, 列のつなぎは
    学習に使われない. 前は列のつなぎを必須の答えとして聞き, 推論パッケージを
    待ち続けて済みにならなかった
    """
    # 1 段目が天気を予測し, 2 段目が方策をシミュレータで学ぶ問題 (2 段目に
    # 列のつなぎの答えが残っている)
    places = chained_problem(pathfinder_home, tmp_path / "projects")
    project = tmp_path / "policy-project"
    problem = places["problem"]
    problem["ml"]["parts"][1]["project"] = {"path": str(project.resolve())}
    problem = save_answers(pathfinder_home, problem, {
        f"ml.parts.1.{key}": value for key, value in POLICY_PART.items()
    })
    assert ml_quest.get_value(problem, "ml.parts.1.from") is not None
    create_part(client, "天気の推論パッケージ", places["weather"])

    # 方策の学習が済めば, 方策パッケージの登録へ案内する
    packed = make_run(project, str(POLICIES / "box"), "policy")
    (packed.parent / "run.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    body = progress(client)
    assert "2 段目「傘」の方策パッケージがまだありません" in body["summary"]

    # 登録して結果があれば, 推論パッケージが 1 件でも済みになる
    made = client.post("/api/policies", json={"path": str(packed)}).json()
    write_result(tmp_path, "p1", "policy_id", made["id"])
    body = progress(client)
    assert body["state"] == "done", body
    assert body["summary"].startswith(
        "推論パッケージが 1 件、方策パッケージが 1 件あります。"
    )


def test_packages_text() -> None:
    """
    パッケージの数は種類ごとに言い, 1 つも無い種類は言わない
    """
    assert packages_text(2, 0) == "推論パッケージが 2 件あります。"
    assert packages_text(0, 1) == "方策パッケージが 1 件あります。"
    assert packages_text(1, 2) == (
        "推論パッケージが 1 件、方策パッケージが 2 件あります。"
    )
