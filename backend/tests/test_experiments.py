import os
import shutil
from pathlib import Path
from typing import Any

import ml_quest
import pytest
from fastapi.testclient import TestClient
from ml_quest import example_problem
from ml_quest.verdict import NOT_RECORDED, TOO_LARGE, UNREADABLE
from samples import FORECAST_SAMPLE
from verdict_helpers import BAD_ROW, write_evaluation

from ml_provide import experiments
from ml_provide.app import create_app
from ml_provide.store import Store

# テストで使うトークン
TOKEN = "test-token"

# ML-Inference のテストの方策パッケージ (ML-Found で書き出したもの)
POLICIES = (
    Path(__file__).resolve().parents[2] / "ML-Inference" / "tests" / "policies"
)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """
    一時ディレクトリを保存場所にし, ML-Pathfinder の保存場所も一時ディレクトリ
    にしたアプリのクライアントを作る関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        環境変数の差し替え

    Returns
    ----------
    client: TestClient
        トークン付きのクライアント
    """
    monkeypatch.setenv("ML_PATHFINDER_HOME", str(tmp_path / "pathfinder"))
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    )
    client = TestClient(app, headers={"x-provide-token": TOKEN})

    return client


def test_list_experiments(client: TestClient, tmp_path: Path) -> None:
    """
    問題の設定に記録したプロジェクトの, 推論パッケージを持つ実験だけを新しい順に
    出し, 登録済みの推論パッケージを見分けることを確かめる関数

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
    # 保存場所が無ければ空
    listing = client.get("/api/experiments").json()
    assert listing["experiments"] == [] and listing["projects"] == 0
    assert listing["problems"] == str(
        (tmp_path / "pathfinder" / "problems").resolve()
    )

    # 記録したプロジェクトに, 推論パッケージのある実験 2 つとパッケージの無い実験 1 つ
    added = client.post("/api/samples").json()
    project = tmp_path / "project"
    runs = project / "outputs" / "sales"
    old = runs / "2026-01-01" / "10-00-00" / "inference"
    new = runs / "2026-01-02" / "09-00-00" / "inference"
    for place in (old, new):
        shutil.copytree(added[0]["path"], place)
    (runs / "2026-01-03" / "08-00-00").mkdir(parents=True)
    os.utime(old / "inference.yaml", (1_700_000_000, 1_700_000_000))
    problems = tmp_path / "pathfinder" / "problems"
    problem = example_problem(FORECAST_SAMPLE)
    ml_quest.save_problem(problem, problems / "a")
    ml_quest.save_problem(
        {**problem, "project": {"path": str(project.resolve())}},
        problems / "b"
    )
    ml_quest.save_problem(
        {**problem, "project": {"path": str(tmp_path / "gone")}},
        problems / "c"
    )
    (problems / "d").mkdir()
    (problems / "d" / "problem.yaml").write_text("[", encoding="utf-8")

    # 同じプロジェクトを記録した別の問題の設定は, 識別子だけの追加
    ml_quest.save_problem(
        {**problem, "name": "別の名前",
         "project": {"path": str(project.resolve())}},
        problems / "e"
    )

    listing = client.get("/api/experiments").json()
    assert listing["projects"] == 1 and not listing["truncated"]
    rows = listing["experiments"]
    assert [row["experiment"] for row in rows] == [
        "sales/2026-01-02/09-00-00", "sales/2026-01-01/10-00-00",
    ]
    assert rows[0]["path"] == str(new.resolve())
    assert rows[0]["problem"] == problem["name"]
    assert rows[0]["problem_ids"] == ["b", "e"]
    # 問題ごとの名前 (行の problem は最初の問題の名前)
    assert rows[0]["problems"] == [
        {"id": "b", "name": problem["name"]}, {"id": "e", "name": "別の名前"},
    ]

    # ML-Studio で選んだ問題の設定の識別子での, そのプロジェクトの実験の
    # 絞り込み
    for problem_id, count in [("b", 2), ("e", 2), ("a", 0), ("zz", 0)]:
        found = client.get(
            "/api/experiments", params={"project": problem_id}
        ).json()
        assert len(found["experiments"]) == count, problem_id
        assert found["projects"] == (1 if count else 0)
    assert rows[0]["project"] == str(project.resolve())
    assert rows[0]["bundle_id"] is None

    # 一覧の場所で登録すると, 登録済みとして見分ける
    bundle = client.post("/api/bundles", json={"path": rows[0]["path"]})
    assert bundle.status_code == 201
    rows = client.get("/api/experiments").json()["experiments"]
    assert rows[0]["bundle_id"] == bundle.json()["id"]
    assert rows[1]["bundle_id"] is None

    # 推論パッケージの一覧の出どころの識別子 (実験の一覧の絞りと同じ規則. 出力先の
    # 外の推論パッケージは無し, つないだ問題の識別子は別の項目)
    listed = {b["id"]: b for b in client.get("/api/bundles").json()}
    assert listed[bundle.json()["id"]]["problem_ids"] == ["b", "e"]
    assert listed[bundle.json()["id"]]["problem_id"] is None
    assert listed[added[0]["id"]]["problem_ids"] == []

    # コピー元 (copied_from) が出力先の下なら, 保存場所にコピーした推論パッケージも同じ
    store = Store(tmp_path / "home")
    entries = store.read()
    for entry in entries:
        if entry["id"] == added[0]["id"]:
            entry["copied_from"] = str(old.resolve())
    store.write(entries)
    listed = {b["id"]: b for b in client.get("/api/bundles").json()}
    assert listed[added[0]["id"]]["problem_ids"] == ["b", "e"]


def test_project_bundles_newest_first(tmp_path: Path) -> None:
    """
    上限で打ち切っても新しい実験が残り, リンクの推論パッケージを拾わないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 日付のディレクトリに推論パッケージを 3 つ (古い順に作る)
    project = tmp_path / "proj"
    for day in ("2026-01-01", "2026-06-01", "2026-11-20"):
        bundle = project / "outputs" / "run" / day / "10-00-00" / "inference"
        bundle.mkdir(parents=True)
        (bundle / "inference.yaml").write_text("format_version: 3\n")

    # 上限 2 では新しい 2 つ
    found = experiments.project_bundles(project, 2)
    days = [path.parent.parent.name for path in found]
    assert days == ["2026-11-20", "2026-06-01"]

    # リンクの推論パッケージは拾わない
    outside = tmp_path / "outside" / "inference"
    outside.mkdir(parents=True)
    (outside / "inference.yaml").write_text("format_version: 3\n")
    linked = project / "outputs" / "run" / "2026-12-01" / "10-00-00"
    linked.mkdir(parents=True)
    (linked / "inference").symlink_to(outside)
    found = experiments.project_bundles(project, 10)
    assert all(not path.is_symlink() for path in found)
    assert len(found) == 3


def test_project_bundles_experiment_named_like_folder(
    tmp_path: Path
) -> None:
    """
    実験の名前が推論パッケージのディレクトリと同じでも, その下のパッケージを拾うことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 実験の名前が inference と policy
    project = tmp_path / "proj"
    inference = (
        project / "outputs" / "inference" / "2026-01-01" / "10-00-00"
        / "inference"
    )
    inference.mkdir(parents=True)
    (inference / "inference.yaml").write_text("format_version: 3\n")
    policy = (
        project / "outputs" / "policy" / "2026-01-02" / "10-00-00" / "policy"
    )
    policy.mkdir(parents=True)
    (policy / "policy.json").write_text("{}")

    # 推論パッケージも方策パッケージも出る
    assert experiments.project_bundles(project, 10) == [inference]
    found = experiments.project_bundles(
        project, 10, "policy", "policy.json"
    )
    assert found == [policy]


def test_list_policy_experiments(
    client: TestClient, tmp_path: Path
) -> None:
    """
    方策パッケージを持つ実験だけを出し, 登録済みの方策パッケージを見分けることを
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
    # 記録したプロジェクトに, 方策パッケージのある実験と推論パッケージの実験
    project = tmp_path / "project"
    runs = project / "outputs"
    policy = runs / "cartpole" / "2026-01-02" / "09-00-00" / "policy"
    shutil.copytree(POLICIES / "cartpole", policy)
    added = client.post("/api/samples").json()
    shutil.copytree(
        added[0]["path"], runs / "sales" / "2026-01-01" / "10-00-00"
        / "inference"
    )
    (runs / "empty" / "2026-01-03" / "08-00-00" / "policy").mkdir(
        parents=True
    )
    problem = example_problem(FORECAST_SAMPLE)
    ml_quest.save_problem(
        {**problem, "project": {"path": str(project.resolve())}},
        tmp_path / "pathfinder" / "problems" / "b"
    )

    # リンクの policy ディレクトリは外す
    outside = tmp_path / "outside" / "policy"
    shutil.copytree(POLICIES / "cartpole", outside)
    linked = runs / "linked" / "2026-01-04" / "07-00-00"
    linked.mkdir(parents=True)
    (linked / "policy").symlink_to(outside)

    # 方策パッケージの一覧は policy.json を持つ policy だけ
    listing = client.get("/api/experiments/policies").json()
    assert listing["projects"] == 1 and not listing["truncated"]
    rows = listing["experiments"]
    assert [row["experiment"] for row in rows] == ["cartpole/2026-01-02/09-00-00"]
    assert rows[0]["path"] == str(policy.resolve())
    assert rows[0]["policy_id"] is None
    assert "bundle_id" not in rows[0]
    assert rows[0]["problem_ids"] == ["b"]

    # ML-Studio で選んだ問題の設定の識別子での絞り (他の識別子なら空)
    for problem_id, count in [("b", 1), ("other", 0)]:
        found = client.get(
            "/api/experiments/policies", params={"project": problem_id}
        ).json()
        assert len(found["experiments"]) == count, problem_id

    # 推論パッケージの一覧には方策パッケージが出ない
    bundles = client.get("/api/experiments").json()["experiments"]
    assert [row["experiment"] for row in bundles] == [
        "sales/2026-01-01/10-00-00"
    ]

    # 一覧の場所で登録すると, 登録済みとして見分ける
    view = client.post("/api/policies", json={"path": rows[0]["path"]})
    assert view.status_code == 201, view.text
    rows = client.get("/api/experiments/policies").json()["experiments"]
    assert rows[0]["policy_id"] == view.json()["id"]


def test_filter_before_limit(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ML-Studio で選んだ問題の設定での絞りが, 上限で打ち切る前に効くことを
    確かめる関数

    名前の順で前の問題の設定のプロジェクトが上限を埋めても, 後ろの問題の
    設定の実験を落とさないため

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        上限の差し替え

    Returns
    ----------
    None
    """
    # 上限 2 件で, 前の問題の設定 (a) に 2 件, 後ろ (z) に 1 件
    monkeypatch.setattr(experiments, "MAX_EXPERIMENTS", 2)
    added = client.post("/api/samples").json()
    problem = example_problem(FORECAST_SAMPLE)
    for problem_id, count in [("a", 2), ("z", 1)]:
        project = tmp_path / f"project-{problem_id}"
        for index in range(count):
            shutil.copytree(
                added[0]["path"],
                project / "outputs" / "run" / f"0{index}" / "inference"
            )
        ml_quest.save_problem(
            {**problem, "project": {"path": str(project.resolve())}},
            tmp_path / "pathfinder" / "problems" / problem_id
        )

    # 絞らなければ前の 2 件での打ち切り
    listing = client.get("/api/experiments").json()
    assert listing["truncated"] is True
    assert {row["problem_ids"][0] for row in listing["experiments"]} == {"a"}

    # 後ろの問題の設定に絞ったときの, その実験の表示
    listing = client.get("/api/experiments", params={"project": "z"}).json()
    assert listing["truncated"] is False
    assert [row["problem_ids"] for row in listing["experiments"]] == [["z"]]


def test_experiments_verdict(client: TestClient, tmp_path: Path) -> None:
    """
    実験の一覧の推論パッケージの行が判定を持つことを確かめる関数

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
    # 判定の数を書いた実験と書いていない実験
    added = client.post("/api/samples").json()
    project = tmp_path / "project"
    runs = project / "outputs" / "sales"
    bad = runs / "2026-01-01" / "10-00-00"
    plain = runs / "2026-01-02" / "10-00-00"
    for run_dir in (bad, plain):
        shutil.copytree(added[0]["path"], run_dir / "inference")
    write_evaluation(bad, "trivial_test", [BAD_ROW])
    problem = example_problem(FORECAST_SAMPLE)
    ml_quest.save_problem(
        {**problem, "project": {"path": str(project.resolve())}},
        tmp_path / "pathfinder" / "problems" / "a"
    )
    rows = {
        row["experiment"]: row
        for row in client.get("/api/experiments").json()["experiments"]
    }
    verdict = rows["sales/2026-01-01/10-00-00"]["verdict"]
    assert verdict["level"] == "bad"
    assert verdict["title"] == "比べる相手を明らかに下回りました"
    assert verdict["chance"] == "この差が偶然で起きる見込み: 50 回に 1 回ほど。"
    assert rows["sales/2026-01-02/10-00-00"]["verdict"] == {
        "level": "unknown", "title": "判定できません", "text": None,
        "chance": None, "reason": NOT_RECORDED, "split": None,
        "rows": None, "p_value": None, "columns": [], "measure": "metric",
        "metric_verdict": None, "unit": "行",
    }

    # 深い入れ子の評価は飛ばし, 読む途中の思わないエラーも一覧を止めない
    deep = "[" * 100_000 + "]" * 100_000
    (plain / "evaluations").mkdir()
    (plain / "evaluations" / "trivial_test.json").write_text(
        deep, encoding="utf-8"
    )
    response = client.get("/api/experiments")
    assert response.status_code == 200
    rows = {row["experiment"]: row for row in response.json()["experiments"]}
    assert rows["sales/2026-01-02/10-00-00"]["verdict"]["reason"] == (
        NOT_RECORDED
    )


def test_experiments_verdict_error(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    判定を読む途中の思わないエラーで一覧が 500 にならず, 判定できない
    にすることと, 極端に大きい行の数を判定しないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    added = client.post("/api/samples").json()
    project = tmp_path / "project"
    shutil.copytree(
        added[0]["path"],
        project / "outputs" / "sales" / "2026-01-01" / "10-00-00" / "inference"
    )
    ml_quest.save_problem(
        {**example_problem(FORECAST_SAMPLE),
         "project": {"path": str(project.resolve())}},
        tmp_path / "pathfinder" / "problems" / "a"
    )

    # 思わないエラーはどれも判定できないにする
    original = experiments.read_verdict
    for raised in (RecursionError, OverflowError, KeyError):
        def broken(*_: Any, error: type[Exception] = raised) -> None:
            raise error

        monkeypatch.setattr(experiments, "read_verdict", broken)
        response = client.get("/api/experiments")
        assert response.status_code == 200
        assert response.json()["experiments"][0]["verdict"]["reason"] == (
            UNREADABLE
        )

    # 極端に大きい行の数の評価は, 大きすぎるとして判定しない
    monkeypatch.setattr(experiments, "read_verdict", original)
    run_dir = project / "outputs" / "sales" / "2026-01-01" / "10-00-00"
    write_evaluation(run_dir, "trivial_test", [
        {"rows": 10 ** 400, "correct": 1, "trivial_correct": 1}
    ])
    response = client.get("/api/experiments")
    assert response.status_code == 200
    assert response.json()["experiments"][0]["verdict"]["reason"] == (
        TOO_LARGE
    )
