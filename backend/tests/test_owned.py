"""
問題につながる推論パッケージと結果を数えて消す API のテスト
"""

import json
from pathlib import Path
from typing import Any, Optional

import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest import example_problem
from samples import FORECAST_SAMPLE
from test_progress import TOKEN, A, B, problems_dir, save

from ml_provide.api import PREDICT_LOCK, RESULT_LOCK, WRITING
from ml_provide.app import create_app
from ml_provide.owned import BUSY, SHARED
from ml_provide.policies import ACT_LOCK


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


def home(tmp_path: Path) -> Path:
    """
    このアプリの保存場所を返す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    place: Path
        保存場所 (実際のパス)
    """
    place = (tmp_path / "home").resolve()

    return place


def bundle(
    tmp_path: Path, bundle_id: str, path: Path, managed: bool,
    problem: Optional[str] = None
) -> dict[str, Any]:
    """
    推論パッケージの登録を作る関数 (ディレクトリも作る)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    bundle_id: str
        id
    path: Path
        推論パッケージのディレクトリ
    managed: bool
        保存場所で作ったか
    problem: Optional[str] = None
        つなぐ問題の識別子

    Returns
    ----------
    entry: dict[str, Any]
        登録
    """
    path.mkdir(parents=True, exist_ok=True)
    (path / "inference.yaml").write_text("x: 1\n", encoding="utf-8")
    entry: dict[str, Any] = {
        "id": bundle_id, "name": bundle_id, "path": str(path.resolve()),
        "managed": managed, "added_at": "2026-12-21T00:00:00+09:00",
    }
    if problem is not None:
        entry["problem"] = str(
            (problems_dir(tmp_path) / problem / "problem.yaml").resolve()
        )
    return entry


def write_bundles(tmp_path: Path, entries: list[dict[str, Any]]) -> None:
    """
    登録の一覧を書く関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    entries: list[dict[str, Any]]
        登録

    Returns
    ----------
    None
    """
    home(tmp_path).mkdir(parents=True, exist_ok=True)
    (home(tmp_path) / "bundles.json").write_text(
        json.dumps(entries), encoding="utf-8"
    )


def result(
    tmp_path: Path, result_id: str, bundle_id: str,
    chain: Optional[dict[str, Any]] = None
) -> Path:
    """
    推論の結果を作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    result_id: str
        結果の id
    bundle_id: str
        推論パッケージの id
    chain: Optional[dict[str, Any]] = None
        段をつないだ結果の記録

    Returns
    ----------
    place: Path
        結果のディレクトリ
    """
    place = home(tmp_path) / "results" / result_id
    place.mkdir(parents=True)
    meta: dict[str, Any] = {"bundle_id": bundle_id}
    if chain is not None:
        meta["chain"] = chain
    (place / "result.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")

    return place


def ids(tmp_path: Path) -> list[str]:
    """
    登録に残った推論パッケージの id を返す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    found: list[str]
        id の並び
    """
    entries = json.loads(
        (home(tmp_path) / "bundles.json").read_text(encoding="utf-8")
    )
    found = [str(entry["id"]) for entry in entries]

    return found


def body(tmp_path: Path, project: Path, problem_id: str = A) -> dict[str, Any]:
    """
    数える API と消す API に渡す値を作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    project: Path
        学習のプロジェクト
    problem_id: str = A
        問題の識別子

    Returns
    ----------
    value: dict[str, Any]
        problem_id, problem_file, projects
    """
    value = {
        "problem_id": problem_id,
        "problem_file": str(
            problems_dir(tmp_path) / problem_id / "problem.yaml"
        ),
        "projects": [str(project)],
    }

    return value


def test_count_and_delete(client: TestClient, tmp_path: Path) -> None:
    # つないだ推論パッケージ (保存場所で作った物), 出どころが学習の実験の
    # 推論パッケージ (場所で登録した物), 関係の無い推論パッケージ
    project = tmp_path / "project-a"
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    made = home(tmp_path) / "bundles" / "made"
    run = project / "outputs" / "run" / "1" / "10-00-00" / "inference"
    other = tmp_path / "elsewhere" / "inference"
    write_bundles(tmp_path, [
        bundle(tmp_path, "made", made, True, problem=A),
        bundle(tmp_path, "run", run, False),
        bundle(tmp_path, "other", other, False),
    ])
    result(tmp_path, "r1", "made")
    result(tmp_path, "r2", "run")
    result(tmp_path, "r3", "other")
    result(tmp_path, "r4", "other", chain={"problem_id": A, "parts": [
        {"bundle_id": "other"}
    ]})

    counted = client.post("/api/problems/owned", json=body(tmp_path, project))
    assert counted.status_code == 200
    expected = {
        "remove": [
            {"label": "推論パッケージ", "count": 1},
            {"label": "推論パッケージの登録", "count": 1},
            {"label": "推論の結果", "count": 3},
        ],
        "keep": [],
        "busy": None,
    }
    assert counted.json() == expected
    # 数えるだけでは何も変えない
    assert ids(tmp_path) == ["made", "run", "other"]

    deleted = client.post(
        "/api/problems/owned/delete", json=body(tmp_path, project)
    )
    assert deleted.status_code == 200
    assert deleted.json() == expected
    assert ids(tmp_path) == ["other"]
    # 保存場所の中の推論パッケージは消し, 学習の実験の中のファイルは残す
    assert not made.exists()
    assert (run / "inference.yaml").is_file()
    assert (other / "inference.yaml").is_file()
    results = home(tmp_path) / "results"
    assert sorted(p.name for p in results.iterdir()) == ["r3"]

    # 消した後は何も数えない
    again = client.post("/api/problems/owned", json=body(tmp_path, project))
    assert again.json() == {"remove": [], "keep": [], "busy": None}


def test_shared_bundles_are_kept(client: TestClient, tmp_path: Path) -> None:
    # 別の問題の実験から作ってこの問題につないだ推論パッケージと, 別の問題の
    # 段をつないだ結果が段に使う推論パッケージ
    project = tmp_path / "project-a"
    other_project = tmp_path / "project-b"
    problem = example_problem(FORECAST_SAMPLE)
    save(tmp_path, A, problem, project)
    save(tmp_path, B, problem, other_project)
    run_b = other_project / "outputs" / "run" / "1" / "10-00-00" / "inference"
    made = home(tmp_path) / "bundles" / "linked"
    entry = bundle(tmp_path, "linked", made, True, problem=A)
    entry["made_from"] = str(run_b.parent.resolve())
    run_b.mkdir(parents=True)
    chained = bundle(tmp_path, "chained", home(tmp_path) / "bundles" / "c",
                     True, problem=A)
    write_bundles(tmp_path, [entry, chained])
    result(tmp_path, "r1", "linked")
    result(tmp_path, "r2", "chained", chain={"problem_id": B, "parts": [
        {"bundle_id": "chained"}
    ]})

    counted = client.post("/api/problems/owned", json=body(tmp_path, project))
    assert counted.json() == {
        "remove": [],
        "keep": [
            {"label": "推論パッケージ", "count": 2, "reason": SHARED},
            {"label": "推論の結果", "count": 1, "reason": SHARED},
        ],
        "busy": None,
    }

    deleted = client.post(
        "/api/problems/owned/delete", json=body(tmp_path, project)
    )
    assert deleted.status_code == 200
    entries = json.loads(
        (home(tmp_path) / "bundles.json").read_text(encoding="utf-8")
    )
    # 消さずに, この問題とのつなぎだけを外す
    assert [item["id"] for item in entries] == ["linked", "chained"]
    assert all("problem" not in item for item in entries)
    assert made.is_dir()
    assert (home(tmp_path) / "results" / "r1").is_dir()
    assert (home(tmp_path) / "results" / "r2").is_dir()


def test_same_project_two_problems(
    client: TestClient, tmp_path: Path
) -> None:
    # 同じ学習のプロジェクトを 2 つの問題が記録したときは, 出どころの推論
    # パッケージを残す
    project = tmp_path / "project"
    problem = example_problem(FORECAST_SAMPLE)
    save(tmp_path, A, problem, project)
    save(tmp_path, B, problem, project)
    run = project / "outputs" / "run" / "1" / "10-00-00" / "inference"
    write_bundles(tmp_path, [bundle(tmp_path, "run", run, False)])

    deleted = client.post(
        "/api/problems/owned/delete", json=body(tmp_path, project)
    )
    assert deleted.json()["keep"] == [
        {"label": "推論パッケージ", "count": 1, "reason": SHARED}
    ]
    assert ids(tmp_path) == ["run"]


def test_policies(client: TestClient, tmp_path: Path) -> None:
    # 出どころがこの問題の方策パッケージは登録を外し, 方策の結果を消す
    project = tmp_path / "project-a"
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    policy = project / "outputs" / "run" / "1" / "10-00-00" / "policy"
    policy.mkdir(parents=True)
    home(tmp_path).mkdir(parents=True)
    (home(tmp_path) / "policies.json").write_text(json.dumps([
        {"id": "p1", "name": "p1", "path": str(policy.resolve())},
        {"id": "p2", "name": "p2", "path": str(tmp_path / "x")},
    ]), encoding="utf-8")
    for name, policy_id in [("q1", "p1"), ("q2", "p2")]:
        place = home(tmp_path) / "policy_results" / name
        place.mkdir(parents=True)
        (place / "policy_result.yaml").write_text(yaml.safe_dump(
            {"format_version": 1, "policy_id": policy_id}
        ), encoding="utf-8")

    deleted = client.post(
        "/api/problems/owned/delete", json=body(tmp_path, project)
    )
    assert deleted.json()["remove"] == [
        {"label": "方策パッケージの登録", "count": 1},
        {"label": "方策の結果", "count": 1},
    ]
    policies = json.loads(
        (home(tmp_path) / "policies.json").read_text(encoding="utf-8")
    )
    assert [item["id"] for item in policies] == ["p2"]
    # 方策パッケージのファイルは残す
    assert policy.is_dir()
    remaining = home(tmp_path) / "policy_results"
    assert sorted(p.name for p in remaining.iterdir()) == ["q2"]


@pytest.mark.parametrize("lock", [PREDICT_LOCK, ACT_LOCK])
def test_busy(client: TestClient, tmp_path: Path, lock: Any) -> None:
    # 推論の途中なら数える方は理由を返し, 消す方は何も消さずに 409
    project = tmp_path / "project-a"
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    made = home(tmp_path) / "bundles" / "made"
    write_bundles(tmp_path, [bundle(tmp_path, "made", made, True, problem=A)])
    with lock:
        counted = client.post(
            "/api/problems/owned", json=body(tmp_path, project)
        )
        assert counted.status_code == 200
        assert counted.json()["busy"] == BUSY
        deleted = client.post(
            "/api/problems/owned/delete", json=body(tmp_path, project)
        )
    assert deleted.status_code == 409
    assert deleted.json() == {"detail": BUSY}
    assert ids(tmp_path) == ["made"]
    assert made.is_dir()
    # 推論が終われば消せる (鍵を返したこと)
    assert not PREDICT_LOCK.locked() and not ACT_LOCK.locked()
    assert not RESULT_LOCK.locked()


def test_busy_while_writing(client: TestClient, tmp_path: Path) -> None:
    # 結果を書き出している途中も断る
    project = tmp_path / "project-a"
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    place = tmp_path / "writing"
    WRITING.add(place)
    try:
        deleted = client.post(
            "/api/problems/owned/delete", json=body(tmp_path, project)
        )
    finally:
        WRITING.discard(place)
    assert deleted.status_code == 409
    assert not PREDICT_LOCK.locked() and not RESULT_LOCK.locked()


def test_bad_id(client: TestClient, tmp_path: Path) -> None:
    value = {"problem_id": "../x", "projects": []}
    for path in ["/api/problems/owned", "/api/problems/owned/delete"]:
        assert client.post(path, json=value).status_code == 400
