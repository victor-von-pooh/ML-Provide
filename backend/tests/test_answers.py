import json
from pathlib import Path
from typing import Any, Optional

import ml_quest
import pytest
from fastapi.testclient import TestClient
from test_progress import client, save  # noqa: F401

from ml_provide.answers import RUNNING, STOPPED, UNFINISHED

# 求めた値が答えの課題の理由の文 (ML-Quest の stage_needs)
REASON = "求めた値そのものが答えです。"

PROBLEM_ID = "0123456789ab"


@pytest.fixture(autouse=True)
def answer_needs(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    問題の段階の要否を, 求めた値が答えの課題のものにする関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_quest.stage_needs", lambda *args, **kwargs: {
        "infer": {"needed": False, "training": True, "answers": True,
                  "reason": REASON}
    })


def add_run(
    project: Path, name: str, started: str, status: str = "completed",
    worst: Optional[float] = 0.0
) -> Path:
    """
    式の実験を 1 件作る関数

    Parameters
    ----------
    project: Path
        学習のプロジェクト
    name: str
        時刻のディレクトリの名前
    started: str
        学習を始めた時刻
    status: str = "completed"
        学習の状態
    worst: Optional[float] = 0.0
        条件を破った量 (None なら表を残さない. 途中で止まった実験)

    Returns
    ----------
    run: Path
        実験のディレクトリ
    """
    run = project / "outputs" / "compose" / "2026-01-01" / name
    (run / "evaluations").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps(
        {"status": status, "started_at": started}), encoding="utf-8")
    if worst is None:
        return run
    rows = [
        {"name": "費用", "formula": "sum(x)", "kind": "小さくする",
         "value": 1.0, "value_baseline": 2.0, "worst": None},
        {"name": "量", "formula": "x >= 0", "kind": "満たす",
         "value": worst ** 2, "value_baseline": 1.0, "worst": worst}
    ]
    tables: dict[str, Any] = {
        "terms": {"rows": rows, "columns": list(rows[0]),
                  "better": {"value": "lower"}, "baseline": "学習前"},
        "solution": {"rows": [{"index": 0, "x": 1.5}],
                     "columns": ["index", "x"]}
    }
    for key, table in tables.items():
        (run / "evaluations" / f"{key}.json").write_text(json.dumps({
            "name": key, "split": "test", "kind": "table",
            "total_rows": len(table["rows"]), **table
        }), encoding="utf-8")
    samples = run / "samples" / "solution_x"
    samples.mkdir(parents=True)
    (samples / "final.csv").write_text("倉庫,横\n東,1.5\n", encoding="utf-8")
    (run / "samples" / "index.json").write_text(json.dumps({"samples": [{
        "name": "solution_x", "kind": "file", "title": "置き場所",
        "file": "solution_x/final.csv"
    }]}), encoding="utf-8")

    return run


def ask(client: TestClient, name: str) -> Any:  # noqa: F811
    """
    API の値を読む関数

    Parameters
    ----------
    client: TestClient
        ユーザー
    name: str
        API の名前

    Returns
    ----------
    content: Any
        応答の中身
    """
    response = client.get(f"/api/{name}", params={"problem": PROBLEM_ID})
    assert response.status_code == 200, response.text

    return response.json()


def test_answers_follow_newest_run(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    学習の前は学習が先, 一番新しい実験の答えを使えなければ一部, 使えれば済み
    になり, 途中で止まった実験の None を使えると読まないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        ユーザー
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    save(tmp_path, PROBLEM_ID, ml_quest.new_problem("配置"), project)
    found = ask(client, "progress")
    assert (found["state"], found["back"]) == ("blocked", "train")

    add_run(project, "10-00-00", "2026-01-01T10:00:00+09:00")
    found = ask(client, "progress")
    assert (found["state"], found["summary"]) == ("done", REASON)

    # 表の無い実験は, 失敗でも学習中でも使えると言わない
    for name, hour, status, worst, reason in (
        ("11-00-00", "11", "failed", None, UNFINISHED),
        ("12-00-00", "12", "running", None, RUNNING),
        ("13-00-00", "13", "stopped", 0.0, STOPPED),
        ("14-00-00", "14", "completed", 5.0, "守る条件を満たしていません。"),
    ):
        add_run(project, name, f"2026-01-01T{hour}:00:00+09:00", status,
                worst)
        found = ask(client, "progress")
        assert (found["state"], found["summary"]) == ("partial", reason)

    found = ask(client, "answers")
    assert found["solved"] is True
    runs = found["runs"]
    assert [run["unusable"] for run in runs] == [
        "守る条件を満たしていません。", STOPPED, RUNNING, UNFINISHED, None
    ]
    table = runs[-1]["tables"][0]
    assert (table["title"], table["columns"], table["rows"]) == (
        "置き場所", ["倉庫", "横"], [["東", "1.5"]])
    assert [item["key"] for item in runs[-1]["tables"]] == [
        "solution_x", "solution"
    ]

    response = client.get("/api/answers/download", params={
        "problem": PROBLEM_ID, "experiment": runs[-1]["experiment"],
        "table": "solution_x"
    })
    assert response.status_code == 200
    assert response.content.decode("utf-8-sig").splitlines() == [
        "倉庫,横", "東,1.5"
    ]
    for experiment, key in (("../..", "solution_x"),
                            (runs[-1]["experiment"], "無い表")):
        response = client.get("/api/answers/download", params={
            "problem": PROBLEM_ID, "experiment": experiment, "table": key
        })
        assert response.status_code == 404


def test_chained_problem_keeps_bundles(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    段に分けた問題では答えの表を出さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        ユーザー
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    save(tmp_path, PROBLEM_ID, ml_quest.new_problem("配置"), project)
    add_run(project, "10-00-00", "2026-01-01T10:00:00+09:00")
    monkeypatch.setattr("ml_quest.is_chained", lambda *args: True)

    assert ask(client, "answers") == {"solved": False, "runs": []}
