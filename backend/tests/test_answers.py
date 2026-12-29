import json
from pathlib import Path
from typing import Any, Optional

import ml_quest
import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest.compose import compose_config
from ml_quest.compose_role import read_composed
from ml_quest.problem import set_value
from test_progress import client, save  # noqa: F401

from ml_provide.answers import (
    CHANGED,
    RUNNING,
    STOPPED,
    UNFINISHED,
    changed_numbers,
    text_parts,
)
from ml_provide.progress import UNMADE_SUMMARY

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

    assert ask(client, "answers") == {
        "solved": False, "bundled": False, "uses": None, "writes": False,
        "makes": False,
        "runs": []
    }


def test_answers_beside_bundles(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    求めた値が答えで, 新しい入力での値も計算する問題では, 答えの表を返したまま,
    推論パッケージの進みを返すことを確かめる関数

    答えをそのまま使えないときは, その理由を先に伝える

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
    monkeypatch.setattr("ml_quest.stage_needs", lambda *args, **kwargs: {
        "infer": {"needed": True, "training": True, "answers": True}
    })
    project = tmp_path / "project"
    problem = formula_problem(TERMS)
    for key, value in (
        ("issue.kind", "build"), ("issue.pain", "置き場所を決めたい。"),
        ("ml.parts.0.compose.uses", "量の 2 倍: 2 * sum(x)"),
        ("ml.parts.0.baseline", "等しく分けた置き場所"),
        ("verification.success", "費用が比べる相手より小さい")
    ):
        set_value(problem, key, value)
    save(tmp_path, PROBLEM_ID, problem, project)

    # 学習の前は, 推論パッケージを作るコードがまだ無いことを伝える
    found = ask(client, "answers")
    assert (found["solved"], found["bundled"], found["runs"]) == (
        True, True, []
    )
    assert ask(client, "progress")["summary"] == UNMADE_SUMMARY

    # 答えを使えても, 推論パッケージが無ければ済みにしない
    add_run(project, "10-00-00", "2026-01-01T10:00:00+09:00")
    assert ask(client, "answers")["runs"][0]["unusable"] is None
    assert ask(client, "progress")["summary"] == UNMADE_SUMMARY

    # 守る条件を破った答えは, 推論パッケージより先に伝える
    add_run(project, "11-00-00", "2026-01-01T11:00:00+09:00", worst=0.5)
    progress = ask(client, "progress")
    assert progress["state"] == "partial"
    assert progress["summary"] == ask(client, "answers")["runs"][0]["unusable"]


def write_config(run: Path, problem: dict[str, Any]) -> None:
    """
    実験に, 問題と書き出したままの設定を残す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    problem: dict[str, Any]
        問題の設定

    Returns
    ----------
    None
    """
    ml_quest.save_problem(problem, run / "saved")
    (run / "saved" / "problem.yaml").rename(run / "problem.yaml")
    config = compose_config(read_composed(problem))
    (run / "config.yaml").write_text(
        yaml.safe_dump({"compose": config}, allow_unicode=True),
        encoding="utf-8")


def formula_problem(terms: str, what: str = "量") -> dict[str, Any]:
    """
    式で組み立てる問題を作る関数

    Parameters
    ----------
    terms: str
        「小さくするものと、守る条件」の答え
    what: str = "量"
        説明の答え

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定
    """
    problem = ml_quest.new_problem("配置")
    for key, value in (
        ("ml.use", True), ("ml.parts.0.keeps", ["solution"]),
        ("ml.parts.0.what", what), ("ml.parts.0.role", "compose"),
        ("ml.parts.0.compose.names", "x: 求める 3, 0..1"),
        ("ml.parts.0.compose.terms", terms)
    ):
        set_value(problem, key, value)

    return problem


TERMS = "費用: sum(x)\n量: sum(x) <= 2"


@pytest.mark.parametrize(("terms", "what", "keep", "changed"), [
    ("費用: sum(x)\n量: sum(x) <= 3", "量", True, True),
    (TERMS + "\n下: x >= 0.1", "量", True, True),
    ("金: sum(x)\n量の上限: sum(x) <= 2", "説明を直した", True, False),
    ("費用: sum(x)\n量: sum(x) <= 3", "量", False, False)
])
def test_answers_tell_changed_problem(
    client: TestClient, tmp_path: Path,  # noqa: F811
    terms: str, what: str, keep: bool, changed: bool
) -> None:
    """
    実験の後で式か数を変えたときだけ古いと伝え, 設定の残っていない実験では何
    も言わないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        ユーザー
    tmp_path: Path
        一時ディレクトリ
    terms: str
        変えた後の式
    what: str
        変えた後の説明
    keep: bool
        実験に設定が残っているか
    changed: bool
        古いと伝えるか

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    run = add_run(project, "10-00-00", "2026-01-01T10:00:00+09:00")
    before = formula_problem(TERMS)
    if keep:
        write_config(run, before)
    save(tmp_path, PROBLEM_ID, formula_problem(terms, what), project)

    found = ask(client, "progress")
    assert (found["state"], found["back"], found["summary"]) == (
        ("stale", "train", CHANGED) if changed else ("done", None, REASON)
    )
    assert ask(client, "answers")["runs"][0]["changed"] is changed


def test_answers_tell_changed_numbers(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    数を変えて試した実験は何を変えたかを伝え, 進みは問題の数の実験で決めるこ
    とを確かめる関数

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
    add_run(project, "10-00-00", "2026-01-01T10:00:00+09:00")
    tried = add_run(project, "11-00-00", "2026-01-01T11:00:00+09:00")
    (tried / "diff.yaml").write_text(yaml.safe_dump({
        "trainer.epochs": {"default": 300, "experiment": 60},
        "compose.constants.単価": {"default": [2, 3, 5, 4],
                                  "experiment": [2, 3, 5, 8]},
        "compose.terms.需要.formula": {"default": "sum(x) / 150 == 1",
                                     "experiment": "sum(x) / 180 == 1"},
        "compose.measures.費用.known": {"default": 13, "experiment": None}
    }, allow_unicode=True), encoding="utf-8")

    found = ask(client, "answers")["runs"][0]
    assert (found["variant"], found["unusable"]) == (True, (
        "問題と違う数で解いた答えです (単価 の 4 番目: 4 → 8、"
        "需要 の式の数: 150 → 180)。"
    ))
    assert ask(client, "progress")["state"] == "done"


def test_same_problem_copy_is_read_once(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    同じ写しの実験が何件あっても, 式を読み直すのは 1 回だけなことを確かめる関数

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
    problem = formula_problem(TERMS)
    for hour in ("10", "11", "12"):
        run = add_run(project, f"{hour}-00-00",
                      f"2026-01-01T{hour}:00:00+09:00")
        write_config(run, problem)
    save(tmp_path, PROBLEM_ID, formula_problem(TERMS), project)
    reads: list[str] = []
    monkeypatch.setattr(
        "ml_provide.answers.read_composed",
        lambda problem: (reads.append("読んだ"), read_composed(problem))[1]
    )
    text_parts.cache_clear()

    ask(client, "progress")
    ask(client, "progress")

    # 3 件の同じ写しで 1 回と, 今の問題 (学習のプロジェクトの記録がある) で 1 回
    assert len(reads) == 2


@pytest.mark.parametrize(("key", "before", "after", "words"), [
    ("compose.constants.費用", [[1, 3], [4, 2]], [[1, 3], [4, 9]],
     "費用 の 2 行 2 列: 2 → 9"),
    ("compose.places.x", [0, 1], [0, 2], "x の範囲 の上限: 1 → 2"),
    ("compose.loops.50 回.state.pos.next", "pos + 0.1 * v",
     "pos + 0.2 * v", "pos の次の値 の式の数: 0.1 → 0.2"),
    ("compose.loops.50 回.state.pos.start", 0, 1, "pos の始めの値: 0 → 1")
])
def test_changed_numbers_words(
    tmp_path: Path, key: str, before: Any, after: Any, words: str
) -> None:
    """
    表, 範囲, 繰り返しの式で変えた数の言い方を確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    key: str
        diff.yaml の項目
    before: Any
        問題の値
    after: Any
        実験の値
    words: str
        出す言い方

    Returns
    ----------
    None
    """
    (tmp_path / "diff.yaml").write_text(yaml.safe_dump(
        {key: {"default": before, "experiment": after}}, allow_unicode=True
    ), encoding="utf-8")

    assert changed_numbers(tmp_path) == f"問題と違う数で解いた答えです ({words})。"
