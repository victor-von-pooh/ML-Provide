import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import ml_quest
import pytest
from fastapi.testclient import TestClient
from ml_quest import example_problem
from samples import FORECAST_SAMPLE, NO_ML_SAMPLE
from test_problems import shop_problem
from verdict_helpers import BAD_ROW, write_evaluation

from ml_provide.app import create_app
from ml_provide.problem_files import stored_id
from ml_provide.progress import (
    ALL_BAD_DETAIL,
    AUTO_DETAIL,
    FRESH_SUMMARY,
)

# テストで使うトークン
TOKEN = "test-token"

# 問題の識別子 (12 桁の 16 進)
A = "aaaaaaaaaaaa"
B = "bbbbbbbbbbbb"

# ML-Inference のテストの方策パッケージ
POLICIES = (
    Path(__file__).resolve().parents[2] / "ML-Inference" / "tests" / "policies"
)

# 役割の場所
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
        トークン付きのクライアント (サーバの例外は 500 の応答で返す)
    """
    app = create_app(
        data_dir=tmp_path / "home", token=TOKEN, allowed_hosts=["testserver"]
    )
    client = TestClient(
        app, headers={"x-provide-token": TOKEN},
        raise_server_exceptions=False
    )

    return client


def problems_dir(tmp_path: Path) -> Path:
    """
    問題の設定の保存場所を返す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    place: Path
        保存場所 (conftest の環境変数の下)
    """
    place = tmp_path / "pathfinder" / "problems"

    return place


def save(
    tmp_path: Path, name: str, problem: dict[str, Any],
    project: Optional[Path] = None
) -> None:
    """
    保存場所に問題の設定を保存する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        識別子
    problem: dict[str, Any]
        問題の設定
    project: Optional[Path]
        記録する学習のプロジェクト

    Returns
    ----------
    None
    """
    if project is not None:
        project.mkdir(parents=True, exist_ok=True)
        problem = {**problem, "project": {"path": str(project.resolve())}}
    ml_quest.save_problem(problem, problems_dir(tmp_path) / name)


def make_run(
    project: Path, source: str, folder: str = "inference", day: str = "1"
) -> Path:
    """
    学習のプロジェクトの出力先に, 推論パッケージを持つ実験を作る関数

    Parameters
    ----------
    project: Path
        学習のプロジェクト
    source: str
        コピーする推論パッケージの場所
    folder: str
        実験の中の推論パッケージのディレクトリの名前
    day: str
        実験の日付のディレクトリの名前

    Returns
    ----------
    place: Path
        コピーした推論パッケージの場所
    """
    place = project / "outputs" / "run" / day / "10-00-00" / folder
    shutil.copytree(source, place)

    return place


def stub_needs(monkeypatch: pytest.MonkeyPatch, needed: bool) -> None:
    """
    ML-Quest の stage_needs を差し替える関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替え
    needed: bool
        推論が要るか

    Returns
    ----------
    None
    """
    # 学習を要するか (training) は ML-Quest がいつも真で返す
    value = {"infer": {"needed": needed, "training": True}}
    monkeypatch.setattr(ml_quest, "stage_needs", lambda problem: value)


def retired_problem() -> dict[str, Any]:
    """
    選べなくなった作り方 (学習済みのモデルをそのまま) の答えが残る古い問題の
    設定を作る関数

    答える関数は選べない作り方を断るので, 時系列の予測の見本の作り方の
    値を直接書き換える

    Returns
    ----------
    problem: dict[str, Any]
        古い問題の設定
    """
    problem = example_problem(FORECAST_SAMPLE)
    problem["ml"]["parts"][0]["method"] = "pretrained"

    return problem


def write_result(
    tmp_path: Path, name: str, key: str, value: str,
    extra: Optional[dict[str, Any]] = None
) -> None:
    """
    保存場所に推論の結果か方策の結果の記録を置く関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        結果の識別子
    key: str
        bundle_id (推論の結果) か policy_id (方策の結果)
    value: str
        推論パッケージの識別子
    extra: Optional[dict[str, Any]] = None
        記録に足す値 (要約を作る task, summary, check など)

    Returns
    ----------
    None
    """
    if key == "bundle_id":
        place = tmp_path / "home" / "results" / name
        marker = "result.yaml"
    else:
        place = tmp_path / "home" / "policy_results" / name
        marker = "policy_result.yaml"
    place.mkdir(parents=True)
    (place / marker).write_text(
        json.dumps({"format_version": 1, key: value, **(extra or {})}),
        encoding="utf-8"
    )


def get(client: TestClient, name: str) -> Any:
    """
    進みの応答を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str
        識別子

    Returns
    ----------
    response: Any
        応答
    """
    response = client.get("/api/progress", params={"problem": name})

    return response


def test_skip(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論が要らない問題は, 前提と推論パッケージに依らず skip になることを確かめる関数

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
    save(tmp_path, A, example_problem(FORECAST_SAMPLE))
    stub_needs(monkeypatch, False)
    body = get(client, A).json()
    assert body["state"] == "skip" and body["back"] is None
    assert body["summary"] and body["next"] is None
    # 問題の名前を返す (推論パッケージの一覧に識別子の代わりに出す)
    problem = example_problem(FORECAST_SAMPLE)
    assert body["problem_name"] == problem["name"].strip()
    # 名前が空なら null (画面は「選んだ問題の推論パッケージだけ」と書く)
    save(tmp_path, A, {**problem, "name": "  "})
    assert get(client, A).json()["problem_name"] is None


def test_blocked(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習を要し, 推論パッケージも, パッケージを持つ実験も無いときに blocked (戻る先は学習) に
    なることを確かめる関数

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
    # 記録の無い問題, 場所の無い記録, 実験の無いプロジェクト
    stub_needs(monkeypatch, True)
    save(tmp_path, A, example_problem(FORECAST_SAMPLE))
    assert get(client, A).json()["state"] == "blocked"
    assert get(client, A).json()["back"] == "train"
    assert get(client, A).json()["next"] is None
    problem = example_problem(FORECAST_SAMPLE)
    save(tmp_path, B, {**problem, "project": {"path": str(tmp_path / "x")}})
    assert get(client, B).json()["back"] == "train"
    save(tmp_path, "cccccccccccc", problem, tmp_path / "empty")
    assert get(client, "cccccccccccc").json()["state"] == "blocked"


def test_none(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論パッケージを持つ実験がありパッケージがまだ無い問題と, 学習を要しない問題が none に
    なることを確かめる関数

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
    # 学習を要し, 実験 (推論パッケージ) がある問題
    added = client.post("/api/samples").json()
    project = tmp_path / "project"
    make_run(project, added[0]["path"])
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    stub_needs(monkeypatch, True)
    body = get(client, A).json()
    assert body["state"] == "none" and body["back"] is None
    assert body["next"]["label"] == "推論する"
    assert body["next"]["detail"] == (
        f"{AUTO_DETAIL}推論するデータを選んでから、「推論する」を押します。"
    )
    assert body["next"]["path"] is None

    # 方策パッケージを持つ実験だけでも足りる前提
    policy_project = tmp_path / "policy-project"
    make_run(policy_project, str(POLICIES / "box"), "policy")
    save(tmp_path, B, example_problem(FORECAST_SAMPLE), policy_project)
    body = get(client, B).json()
    assert body["state"] == "none"
    assert body["next"]["label"] == "実験の一覧から登録"
    assert "「方策パッケージ」" in body["next"]["detail"]
    assert body["next"]["path"] == "/policies"


def test_none_with_bad_experiments(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論パッケージを持つ実験の判定が全て赤なら, 次の 1 手の理由で赤を伝え,
    赤でない実験が 1 つでもあれば開いたときに登録する案内にすることを確かめる
    関数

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
    # 赤の実験だけ
    added = client.post("/api/samples").json()
    project = tmp_path / "project"
    place = make_run(project, added[0]["path"])
    write_evaluation(place.parent, "trivial_test", [BAD_ROW])
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    stub_needs(monkeypatch, True)
    body = get(client, A).json()
    assert body["state"] == "none"
    assert body["next"]["label"] == "実験の一覧から登録"
    assert body["next"]["detail"] == ALL_BAD_DETAIL
    assert "比べる相手を明らかに下回りました" in ALL_BAD_DETAIL
    # 自動では登録できないので, 推論パッケージの一覧で実験の一覧の
    # ダイアログを開く (段階の頭を指すと, 推論の段階のどの画面でも
    # ML-Studio のバーが「この画面で」と出すため)
    assert body["next"]["path"] == "/?add=experiments"

    # 深い入れ子の評価で 422 にならない (飛ばして判定できない)
    other = make_run(project, added[0]["path"], day="2")
    (other.parent / "evaluations").mkdir()
    (other.parent / "evaluations" / "trivial_test.json").write_text(
        "[" * 100_000 + "]" * 100_000, encoding="utf-8"
    )

    # 判定できない実験が加われば, 今の理由
    response = get(client, A)
    assert response.status_code == 200
    body = response.json()
    assert body["next"]["label"] == "推論する"
    assert body["next"]["detail"].startswith(AUTO_DETAIL)


def test_stale_and_done(client: TestClient, tmp_path: Path) -> None:
    """
    つないだ推論パッケージに問題とのずれがあれば stale, 無ければ done になる
    ことと, 問題を上書きされたときも stale になることを確かめる関数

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
    # 来店数の推論パッケージに売上の問題をつないだ目的の列のずれ (実物の ml_quest)
    added = client.post("/api/samples").json()
    visitors = next(b for b in added if "来店数" in b["name"])
    daily = next(b for b in added if "日々の売上" in b["name"])
    save(tmp_path, A, shop_problem())
    place = problems_dir(tmp_path) / A
    url = "/api/bundles/{}/problem"
    client.put(url.format(visitors["id"]), json={"path": str(place)})
    body = get(client, A).json()
    assert body["state"] == "stale" and body["back"] == "problem"
    assert "1 件" in body["summary"]
    assert body["next"]["label"] == "ずれた推論パッケージを確認する"
    assert body["next"]["path"] == f"/bundles/{visitors['id']}"

    # ずれの無い推論パッケージだけでも, 推論の結果が無いうちは済みでなく
    # 未着手で, そのパッケージで推論する
    client.put(url.format(visitors["id"]), json={"path": ""})
    client.put(url.format(daily["id"]), json={"path": str(place)})
    body = get(client, A).json()
    assert body["state"] == "none" and body["back"] is None
    assert body["summary"] == (
        "推論パッケージはありますが、まだ推論していません。"
    )
    assert body["next"]["label"] == "推論する"
    assert body["next"]["path"] == f"/bundles/{daily['id']}"
    # 推論するデータを選ぶまでボタンを押せないので, 選ぶことを理由に書く
    assert body["next"]["detail"] == (
        "推論するデータを選んでから、「推論する」を押します。"
    )

    # 他の推論パッケージの結果と読めない結果は数えず, そのパッケージの結果が
    # あれば済み
    write_result(tmp_path, "r1", "bundle_id", visitors["id"])
    broken = tmp_path / "home" / "results" / "r2"
    broken.mkdir()
    (broken / "result.yaml").write_text("[broken", encoding="utf-8")
    body = get(client, A).json()
    assert body["state"] == "none" and body["next"]["label"] == "推論する"
    write_result(
        tmp_path, "r3", "bundle_id", daily["id"], amount_result(0.5)
    )
    body = get(client, A).json()
    assert body["state"] == "done"
    assert body["next"] == {
        "label": "結論を見る",
        "detail": "最も新しい推論の結果の結論と根拠を見ます。",
        "path": "/results/r3",
    }
    # 結果の一覧を問題で絞り込むと, つないだ推論パッケージの結果だけを
    # 返す. 段が 1 つの問題なので part は null
    listed = client.get("/api/results", params={"problem": A}).json()
    assert [(item["id"], item["part"]) for item in listed] == [("r3", None)]

    # 問題を読めない (422) か, 問題が無い (404) ときも, つないだ推論
    # パッケージの結果は返り, part だけが null
    problem_file = place / "problem.yaml"
    kept = problem_file.read_bytes()
    problem_file.write_text("[broken", encoding="utf-8")
    assert get(client, A).status_code == 422
    listed = client.get("/api/results", params={"problem": A}).json()
    assert [(item["id"], item["part"]) for item in listed] == [("r3", None)]
    problem_file.unlink()
    assert get(client, A).status_code == 404
    listed = client.get("/api/results", params={"problem": A}).json()
    assert [(item["id"], item["part"]) for item in listed] == [("r3", None)]
    problem_file.write_bytes(kept)

    # つないだ後に別の問題で上書きされた stale
    ml_quest.save_problem(
        {**shop_problem(), "created_at": "2020-01-01T00:00:00+09:00"}, place
    )
    assert get(client, A).json()["state"] == "stale"


def test_register_with_problem_enters_stale(
    client: TestClient, tmp_path: Path
) -> None:
    """
    ML-Studio で選んだ問題の実験から問題の識別子を渡して登録した推論パッケージは問題に
    つながり, 古さの判定に入ることを確かめる関数 (渡さなければつながず,
    判定に入らない)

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
    # 問題の学習のプロジェクトの実験に, 目的の列がずれた推論パッケージを置く
    added = client.post("/api/samples").json()
    visitors = next(b for b in added if "来店数" in b["name"])
    project = tmp_path / "project"
    save(tmp_path, A, shop_problem(), project)
    first = make_run(project, visitors["path"])
    second = make_run(project, visitors["path"], day="2")

    # 問題を渡さない登録は, つながないので出どころだけで数える (結果が
    # 無いので未着手)
    plain = client.post("/api/bundles", json={"path": str(first)}).json()
    assert "problem" not in plain and "problem_note" not in plain
    assert get(client, A).json()["state"] == "none"

    # 問題を渡した登録は, つないで stale になる (登録を外した後に確かめる)
    assert client.delete(f"/api/bundles/{plain['id']}").status_code == 204
    linked = client.post(
        "/api/bundles", json={"path": str(second), "problem": A}
    ).json()
    assert linked["problem"] == str(
        (problems_dir(tmp_path) / A / "problem.yaml").resolve()
    )
    assert linked["problem_note"] is None
    body = get(client, A).json()
    assert body["state"] == "stale" and body["back"] == "problem"

    # つなげない識別子は, つながずに登録して理由を返す
    third = make_run(project, visitors["path"], day="3")
    missing = client.post(
        "/api/bundles", json={"path": str(third), "problem": "missing"}
    ).json()
    assert "problem" not in missing and "ありません" in missing["problem_note"]


def test_register_link_edges(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    登録と同時のつなぎの端の動き (再登録, 2 つ目, 識別子の形, つなぎの失敗,
    保存場所の外を指すリンク, 保存場所を読めない場合) を確かめる関数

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
    visitors = next(b for b in added if "来店数" in b["name"])
    project = tmp_path / "project"
    save(tmp_path, A, shop_problem(), project)
    runs = [
        make_run(project, visitors["path"], day=str(day)) for day in range(9)
    ]

    def register(place: Path, problem: Any = None) -> Any:
        body: dict[str, Any] = {"path": str(place)}
        if problem is not None:
            body["problem"] = problem
        return client.post("/api/bundles", json=body)

    def rows() -> dict[str, Any]:
        return {b["id"]: b for b in client.get("/api/bundles").json()}

    # 1 つ目のつなぎ. 同じ場所の再登録は 400 で, つなぎを変えない
    first = register(runs[0], A)
    assert first.status_code == 201, first.text
    linked = first.json()
    assert linked["problem_note"] is None
    assert register(runs[0], A).status_code == 400
    assert register(runs[0]).status_code == 400
    assert rows()[linked["id"]]["problem"] == linked["problem"]

    # 同じ問題に 2 つ目を登録しても 1 つ目のつなぎは変わらない
    second = register(runs[1], A).json()
    assert second["id"] != linked["id"]
    assert second["problem"] == linked["problem"]
    assert rows()[linked["id"]]["problem"] == linked["problem"]

    # 保存場所に無い識別子は, つながずに登録が残る
    missing = register(runs[2], "missing").json()
    assert "problem" not in missing and "ありません" in missing["problem_note"]
    assert missing["id"] in rows() and "problem" not in rows()[missing["id"]]

    # 空は渡さないのと同じ. 長すぎる識別子も登録は残り, 理由を返す
    empty = register(runs[3], "").json()
    assert "problem" not in empty and "problem_note" not in empty
    assert empty["id"] in rows()
    long = register(runs[4], "a" * 200).json()
    assert "ありません" in long["problem_note"]
    too_long = register(runs[5], "a" * 201)
    assert too_long.status_code == 201
    assert "長すぎます" in too_long.json()["problem_note"]
    assert too_long.json()["id"] in rows()

    # 保存場所の外を指すリンクの識別子と, リンクの problem.yaml は無いのと同じ
    outside = tmp_path / "outside"
    ml_quest.save_problem(shop_problem(), outside)
    (problems_dir(tmp_path) / "cccccccccccc").symlink_to(
        outside, target_is_directory=True
    )
    made = register(runs[6], "cccccccccccc").json()
    assert "problem" not in made and "ありません" in made["problem_note"]
    save(tmp_path, "dddddddddddd", shop_problem())
    real = problems_dir(tmp_path) / "dddddddddddd" / "problem.yaml"
    copy = tmp_path / "copy.yaml"
    shutil.copy(real, copy)
    real.unlink()
    real.symlink_to(copy)
    file_link = register(runs[7], "dddddddddddd").json()
    assert "problem" not in file_link
    assert "ありません" in file_link["problem_note"]

    # つなぎの途中で落ちても 201 で登録が残り, 理由を返す
    def broken(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("途中で落ちた")

    monkeypatch.setattr("ml_provide.problems.linked_view", broken)
    failed = register(runs[8], A)
    assert failed.status_code == 201, failed.text
    body = failed.json()
    assert "problem" not in body and body["problem_note"]
    assert "途中で落ちた" not in body["problem_note"]
    assert body["id"] in rows() and "problem" not in rows()[body["id"]]
    assert register(runs[8], A).status_code == 400
    monkeypatch.undo()

    # 保存場所を読めなくても登録は残る (500 にしない)
    other = make_run(project, visitors["path"], day="9")

    def unreadable(*args: Any, **kwargs: Any) -> Any:
        raise OSError("読めない")

    monkeypatch.setattr("ml_provide.experiments.known_projects", unreadable)
    # つなげない識別子 (出どころの確認が走る) でも, つなげる識別子でも
    ids = []
    for index, problem in enumerate(["missing", A]):
        place = other if index == 0 else make_run(
            project, visitors["path"], day="10"
        )
        response = register(place, problem)
        assert response.status_code == 201, response.text
        ids.append(response.json()["id"])
    monkeypatch.undo()
    assert all(item in rows() for item in ids)


def test_done_by_origin_and_policy(
    client: TestClient, tmp_path: Path
) -> None:
    """
    出どころが問題の学習のプロジェクトの下の推論パッケージと, 登録の場所が出力先の
    下の方策パッケージを数えることを確かめる関数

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
    # 出どころだけの推論パッケージ (つないでいない)
    added = client.post("/api/samples").json()
    project = tmp_path / "project"
    place = make_run(project, added[0]["path"])
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    assert get(client, A).json()["state"] == "none"
    origin = client.post("/api/bundles", json={"path": str(place)}).json()
    body = get(client, A).json()
    assert body["state"] == "none"
    assert body["next"]["path"] == f"/bundles/{origin['id']}"

    # 方策パッケージ (別の問題の出力先)
    other = tmp_path / "other"
    policy = make_run(other, str(POLICIES / "box"), "policy")
    save(tmp_path, B, example_problem(FORECAST_SAMPLE), other)
    assert get(client, B).json()["state"] == "none"
    made = client.post("/api/policies", json={"path": str(policy)})
    assert made.status_code == 201
    body = get(client, B).json()
    assert body["state"] == "none"
    assert body["summary"] == (
        "方策パッケージはありますが、まだ結果がありません。"
    )
    assert body["next"]["label"] == "まとめて決める"
    assert body["next"]["detail"] == (
        "観測のファイルを選んでから、「まとめて決める」を押すと結果が残ります。"
    )
    assert body["next"]["path"] == f"/policies/{made.json()['id']}"
    assert get(client, A).json()["state"] == "none"

    # 方策の結果があれば済みで, 次の 1 手は無い
    write_result(tmp_path, "p1", "policy_id", made.json()["id"])
    body = get(client, B).json()
    assert body["state"] == "done" and body["next"] is None

    # 学習し直して方策パッケージを登録すると, 前の方策パッケージに結果が
    # あっても済みにせず古いにし, 新しい方策パッケージへ案内する
    newer = make_run(other, str(POLICIES / "box"), "policy", day="2")
    again = client.post("/api/policies", json={"path": str(newer)})
    assert again.status_code == 201
    body = get(client, B).json()
    assert body["state"] == "stale" and body["back"] == "train"
    assert body["summary"] == (
        "新しく登録した方策パッケージには、まだ結果がありません。"
    )
    assert body["next"]["path"] == f"/policies/{again.json()['id']}"
    write_result(tmp_path, "p2", "policy_id", again.json()["id"])
    assert get(client, B).json()["state"] == "done"


def test_done_target(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論パッケージが複数あるとき, 推論する行き先がつないだパッケージを先に, 同じ組では
    後に登録した推論パッケージになり, どれかのパッケージに結果があれば次の 1 手が無い
    ことを確かめる関数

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
    daily = next(b for b in added if "日々の売上" in b["name"])
    project = tmp_path / "project"
    save(tmp_path, A, shop_problem(), project)
    runs = [make_run(project, daily["path"], day=str(day)) for day in range(4)]

    def register(place: Path, problem: Optional[str] = None) -> str:
        body: dict[str, Any] = {"path": str(place)}
        if problem is not None:
            body["problem"] = problem
        response = client.post("/api/bundles", json=body)
        assert response.status_code == 201, response.text
        return str(response.json()["id"])

    # 出どころだけの推論パッケージは後に登録したもの
    first = register(runs[0])
    second = register(runs[1])
    assert get(client, A).json()["next"]["path"] == f"/bundles/{second}"

    # つないだ推論パッケージが出どころのパッケージより先. つないだ中では後のもの
    linked = register(runs[2], A)
    register(runs[3])
    body = get(client, A).json()
    assert body["state"] == "none"
    assert body["next"]["label"] == "推論する"
    assert body["next"]["path"] == f"/bundles/{linked}"

    # 探す推論パッケージと並べるパッケージは画面のボタンの文, 説明を読めなければ推論する.
    # 理由は推論パッケージの種類ごとの, ボタンを押す前にする欄
    data = "推論するデータを選んでから、「推論する」を押します。"
    fields = "推論する前に上の欄を埋めてから、「推論する」を押します。"
    cases: list[tuple[Any, str, str]] = [
        ({"search": {}}, "探す", "クエリの写真を選んでから、「探す」を押します。"),
        ({"rank": {}}, "並べる", "並べるユーザーを書くか、ユーザーの表のファイル"
         "を選んでから、「並べる」を押します。"),
        ({"kind": "noise"}, "推論する",
         "作る件数を決めてから、「推論する」を押します。"),
        ({"kind": "text", "language": {"chat": True}}, "返事を書かせる",
         "モデルに渡す文を書いてから、「返事を書かせる」を押します。"),
        ({"kind": "text", "language": {"chat": False}}, "続きを書かせる",
         "モデルに渡す文を書いてから、「続きを書かせる」を押します。"),
        ({"kind": "ready"}, "推論する", fields),
        ({"group": {}}, "推論する", fields),
        ({"anomaly": {}}, "推論する", fields),
        ({"uplift": {}}, "推論する", fields),
        ({"price": {}}, "推論する", fields),
        ({"demand": {}}, "推論する", fields),
        ({"kind": "table", "group": None}, "推論する", data),
        (None, "推論する", data),
    ]
    for info, label, detail in cases:
        def described(path: str, info: Any = info) -> Any:
            if info is None:
                raise ValueError("読めない")
            return info, False

        monkeypatch.setattr("ml_provide.progress.describe", described)
        step = get(client, A).json()["next"]
        assert (step["label"], step["detail"]) == (label, detail)
    monkeypatch.undo()

    # 結果の保存場所を読めなければ, 結果があるか分からないので済みにせず,
    # 推論するよう案内する (422 にしない)
    def unreadable(*args: Any, **kwargs: Any) -> Any:
        raise PermissionError("読めない")

    monkeypatch.setattr("ml_provide.progress.has_result", unreadable)
    response = get(client, A)
    assert response.status_code == 200
    assert response.json()["state"] == "none"
    assert "読めません" in response.json()["summary"]
    assert response.json()["next"]["path"] == f"/bundles/{linked}"
    monkeypatch.undo()

    # 最後に登録した推論パッケージにまだ結果が無ければ, 前の推論パッケージ
    # に結果があっても済みにせず古いにし, 最後に登録した推論パッケージで
    # 推論するよう案内する
    write_result(tmp_path, "r1", "bundle_id", first, amount_result(0.5))
    body = get(client, A).json()
    assert body["state"] == "stale" and body["back"] == "train"
    assert body["summary"] == (
        "新しく登録した推論パッケージでは、まだ推論していません。"
    )
    assert body["next"]["label"] == "推論する"
    assert body["next"]["path"] == f"/bundles/{linked}"

    # 最後に登録した推論パッケージに結果があれば, 最も新しい結果の結論の
    # 画面へ案内する (出どころだけの推論パッケージの結果でも)
    write_result(tmp_path, "r2", "bundle_id", linked, amount_result(0.5))
    write_result(tmp_path, "r3", "bundle_id", first, amount_result(0.5))
    body = get(client, A).json()
    assert body["state"] == "done"
    assert body["next"]["path"] == "/results/r3"


# 黄の分類の数 (12 行で 8 回, いつも no で 7 回)
UNCLEAR_ROW = {
    "rows": 12, "correct": 8, "trivial_correct": 7,
    "trivial_answer": "no"
}


def amount_result(value: float) -> dict[str, Any]:
    """
    正解の列と比べた MAE を持つ, 量の結果の記録の値を返す関数

    Parameters
    ----------
    value: float
        MAE (基準の 1.0 以上なら当てにならない)

    Returns
    ----------
    extra: dict[str, Any]
        task, summary, check
    """
    extra = {
        "task": "regression", "summary": {"predicted": 12},
        # (行ごとの差の標準偏差は 0.1. 差の平均の検定で判定する)
        "check": {"metric": "mae", "value": value, "baseline": 1.0, "rows": 12,
                  "diff_mean": value - 1.0, "diff_sd": 0.1},
    }

    return extra


def test_done_shaky_result(client: TestClient, tmp_path: Path) -> None:
    """
    最も新しい推論の結果の要約が「当てになりません」なら, done のまま
    その結果の画面へ案内し, 文にも書き, 新しい結果が当てになれば案内が
    消えることを確かめる関数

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
    added = client.post("/api/samples").json()
    project = tmp_path / "project"
    place = make_run(project, added[0]["path"])
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    bundle = client.post("/api/bundles", json={"path": str(place)}).json()

    # 最も新しい結果が当てにならなければ, その結果の画面へ
    write_result(tmp_path, "r1", "bundle_id", bundle["id"], amount_result(0.5))
    write_result(tmp_path, "r2", "bundle_id", bundle["id"], amount_result(2.0))
    body = get(client, A).json()
    assert body["state"] == "done"
    assert body["back"] is None
    assert body["summary"] == (
        "推論パッケージが 1 件あります (最も新しい推論の結果は当てにならない)。"
    )
    assert body["next"] == {
        "label": "当てにならない結果を確認する",
        "detail": "最も新しい推論の結果は当てにならない。"
        "結果の画面で理由と次にすることを確認します。",
        "path": "/results/r2",
    }

    # 新しい結果が当てになれば, 前の当てにならない結果ではなく, 新しい結果の
    # 「結論を見る」を案内する
    write_result(tmp_path, "r3", "bundle_id", bundle["id"], amount_result(0.5))
    body = get(client, A).json()
    assert body["summary"] == "推論パッケージが 1 件あります。"
    assert body["next"] == {
        "label": "結論を見る",
        "detail": "最も新しい推論の結果の結論と根拠を見ます。",
        "path": "/results/r3",
    }

    # 要約を持たない結果は案内しない (見せる結論が無いため)
    write_result(tmp_path, "r4", "bundle_id", bundle["id"])
    assert get(client, A).json()["next"] is None


def test_done_shaky_by_bad_experiment(
    client: TestClient, tmp_path: Path
) -> None:
    """
    推論した表では当てになる結果でも, 赤の実験から作った推論パッケージなら要約が
    「当てになりません」に下がり, 進みがその結果の画面へ案内することを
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
    added = client.post("/api/samples").json()
    project = tmp_path / "project"
    place = make_run(project, added[0]["path"])
    write_evaluation(place.parent, "trivial_test", [BAD_ROW])
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    bundle = client.post("/api/bundles", json={"path": str(place)}).json()
    write_result(tmp_path, "r1", "bundle_id", bundle["id"], amount_result(0.5))

    # 結果の数 (ずれ 0.5 < 基準 1.0) だけなら当てになるので, 案内は
    # 学習の評価にそろえて下げた要約による
    body = get(client, A).json()
    assert body["state"] == "done"
    assert body["next"]["label"] == "当てにならない結果を確認する"
    assert body["next"]["path"] == "/results/r1"


@pytest.mark.parametrize("name", [
    "zz", "AAAAAAAAAAAA", "aaaaaaaaaaaaa", "..", "a/b", "ａａａａａａａａａａａａ",
])
def test_bad_identifier(client: TestClient, name: str) -> None:
    """
    識別子の形が違えば 404 になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str
        識別子

    Returns
    ----------
    None
    """
    assert get(client, name).status_code == 404


def test_missing_and_links(client: TestClient, tmp_path: Path) -> None:
    """
    問題が無い, 保存場所の外を指すリンク, problem.yaml がリンクかファイルで
    ない場合が 404 になることを確かめる関数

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
    # 保存場所も無い
    assert get(client, A).status_code == 404

    # 保存場所の外を指す識別子のリンク
    outside = tmp_path / "outside"
    ml_quest.save_problem(example_problem(FORECAST_SAMPLE), outside)
    root = problems_dir(tmp_path)
    root.mkdir(parents=True)
    (root / A).symlink_to(outside)
    assert get(client, A).status_code == 404

    # problem.yaml がリンク, ディレクトリ, 無い
    (root / B).mkdir()
    (root / B / "problem.yaml").symlink_to(outside / "problem.yaml")
    assert get(client, B).status_code == 404
    (root / B / "problem.yaml").unlink()
    (root / B / "problem.yaml").mkdir()
    assert get(client, B).status_code == 404
    (root / B / "problem.yaml").rmdir()
    assert get(client, B).status_code == 404


def test_broken_problem(client: TestClient, tmp_path: Path) -> None:
    """
    壊れた問題は固定の文の 422 になり, 例外の文を出さないことを確かめる
    関数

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
    place = problems_dir(tmp_path) / A
    place.mkdir(parents=True)
    (place / "problem.yaml").write_text("[secret", encoding="utf-8")
    response = get(client, A)
    assert response.status_code == 422
    assert "secret" not in response.text
    assert "問題の設定を読めません" in response.json()["detail"]

    # 問題のファイルでない YAML
    (place / "problem.yaml").write_text("a: 1\n", encoding="utf-8")
    assert get(client, A).status_code == 422


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root は読める"
)
def test_unreadable_place(client: TestClient, tmp_path: Path) -> None:
    """
    読めない場所は固定の文の 422 になることを確かめる関数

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
    save(tmp_path, A, example_problem(FORECAST_SAMPLE))
    place = problems_dir(tmp_path) / A
    place.chmod(0)
    try:
        response = get(client, A)
    finally:
        place.chmod(0o755)
    assert response.status_code == 422
    assert "権限" in response.json()["detail"]
    assert str(tmp_path) not in response.text


def test_unfinished_problem(client: TestClient, tmp_path: Path) -> None:
    """
    書きかけの問題 (ml.use が真でないなど) は 500 にせず blocked (戻る先は問題) になることを確かめる関数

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
    save(tmp_path, A, ml_quest.new_problem("下書き"))
    body = get(client, A).json()
    assert body["state"] == "blocked" and body["back"] == "problem"
    assert "仕上" in body["summary"] and body["next"] is None


def test_real_ml_quest(client: TestClient, tmp_path: Path) -> None:
    """
    実物の stage_needs で, 機械学習を使わない問題は skip, 選べなくなった
    作り方 (学習済みのモデルをそのまま) の答えが残る古い問題は, 問題の設定へ
    戻す blocked になることを確かめる関数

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
    off = example_problem(NO_ML_SAMPLE)
    save(tmp_path, A, off)
    assert get(client, A).json()["state"] == "skip"

    # 選べなくなった作り方の答えが残る古い問題 (答える関数は断るので, 値を
    # 直接書く). 確認の error で, 仕上がっていない問題として戻す
    old = retired_problem()
    save(tmp_path, B, old)
    body = get(client, B).json()
    assert body["state"] == "blocked" and body["back"] == "problem"
    assert "仕上" in body["summary"]

    # 学習を要し前提が無い問題の blocked
    save(tmp_path, "cccccccccccc", example_problem(FORECAST_SAMPLE))
    assert get(client, "cccccccccccc").json()["back"] == "train"


def test_stage_needs_version_error(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    stage_needs がバージョンを読めない ValueError は固定の文の 422 になることを
    確かめる関数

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
    save(tmp_path, A, example_problem(FORECAST_SAMPLE))

    def fail(problem: dict[str, Any]) -> dict[str, Any]:
        raise ValueError("secret version")

    monkeypatch.setattr(ml_quest, "stage_needs", fail)
    response = get(client, A)
    assert response.status_code == 422
    assert "secret" not in response.text


def test_shape_error_is_500(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    形のエラーは握らずに 500 になることを確かめる関数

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
    save(tmp_path, A, example_problem(FORECAST_SAMPLE))
    monkeypatch.setattr(ml_quest, "stage_needs", lambda problem: {})
    assert get(client, A).status_code == 500


def test_unreadable_registry_is_422(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    登録の記録を読めない (OSError) ときは固定の文の 422 になり,
    退避しないことを確かめる関数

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
    save(tmp_path, A, example_problem(FORECAST_SAMPLE))
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "bundles.json").write_text("[]", encoding="utf-8")
    original = Path.read_text

    def deny(self: Path, *args: Any, **kwargs: Any) -> str:
        if self.name == "bundles.json":
            raise PermissionError("secret path")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny)
    response = get(client, A)
    assert response.status_code == 422
    assert "secret" not in response.text
    assert (home / "bundles.json").is_file()


def test_nul_in_registry(client: TestClient, tmp_path: Path) -> None:
    """
    登録に NUL を含む場所があっても 500 にならないことを確かめる関数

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
    save(tmp_path, A, example_problem(FORECAST_SAMPLE))
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    entry = {
        "id": "x", "path": "/a\u0000b", "copied_from": "/c\u0000d",
        "made_from": "/e\u0000f", "problem": "/g\u0000h",
    }
    (home / "bundles.json").write_text(json.dumps([entry]), encoding="utf-8")
    assert get(client, A).status_code == 200


def test_circular_link(client: TestClient, tmp_path: Path) -> None:
    """
    循環したリンクは 422 になり, 他の子の探索を止めないことを確かめる関数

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
    root = problems_dir(tmp_path)
    root.mkdir(parents=True)
    (root / B).symlink_to(root / B)
    assert get(client, B).status_code == 422

    # 循環した子があっても, つないだ問題の識別子を引ける
    place = root / A
    ml_quest.save_problem(example_problem(FORECAST_SAMPLE), place)
    assert stored_id(str(place / "problem.yaml"), root) == A
    (root / "000000000000").symlink_to(root / "000000000000")
    link = tmp_path / "link"
    link.symlink_to(place)
    assert stored_id(str(link / "problem.yaml"), root) == A


def test_unfinished_by_check_only(
    client: TestClient, tmp_path: Path
) -> None:
    """
    確認に error が残る問題は blocked になることを確かめる関数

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
    broken = ml_quest.answer(
        example_problem(FORECAST_SAMPLE), f"{PART}.target.kind", "anomaly"
    )
    save(tmp_path, A, broken)
    assert get(client, A).json()["back"] == "problem"


def test_handoff_value_error_is_422(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    仕上がった問題の handoff が出す ValueError は固定の文の 422 になり,
    例外の文は画面に出さないことを確かめる関数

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
    save(tmp_path, A, example_problem(FORECAST_SAMPLE))

    def fail(problem: dict[str, Any]) -> dict[str, Any]:
        raise ValueError("secret split")

    monkeypatch.setattr(ml_quest, "handoff", fail)
    response = get(client, A)
    assert response.status_code == 422
    assert "受け渡しの値を作れません" in response.json()["detail"]
    assert "secret" not in response.text


@pytest.mark.parametrize("error", [TypeError("odd"), KeyError("odd")])
def test_handoff_other_error_is_500(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    error: Exception
) -> None:
    """
    仕上がった問題の handoff が出す TypeError と KeyError は握らず 500 になる
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え
    error: Exception
        出す例外

    Returns
    ----------
    None
    """
    save(tmp_path, A, example_problem(FORECAST_SAMPLE))

    def fail(problem: dict[str, Any]) -> dict[str, Any]:
        raise error

    monkeypatch.setattr(ml_quest, "handoff", fail)
    assert get(client, A).status_code == 500


def test_unfinished_wins_over_handoff_error(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    書きかけの問題は handoff も ValueError を出すとき, 422 でなく blocked に
    なることを確かめる関数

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
    save(tmp_path, A, ml_quest.new_problem("下書き"))

    def fail(problem: dict[str, Any]) -> dict[str, Any]:
        raise ValueError("odd")

    monkeypatch.setattr(ml_quest, "handoff", fail)
    response = get(client, A)
    assert response.status_code == 200
    assert response.json()["state"] == "blocked"


def test_get_writes_nothing(client: TestClient, tmp_path: Path) -> None:
    """
    壊れた登録の記録を退避せず, 何も書かないことを確かめる関数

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
    save(tmp_path, A, example_problem(FORECAST_SAMPLE))
    home = tmp_path / "home"
    home.mkdir(parents=True, exist_ok=True)
    (home / "bundles.json").write_text("{", encoding="utf-8")
    (home / "policies.json").write_text("{", encoding="utf-8")
    assert get(client, A).status_code == 200
    assert sorted(path.name for path in home.iterdir()) == [
        "bundles.json", "policies.json"
    ]


def auto(client: TestClient, name: str) -> Any:
    """
    推論パッケージの自動の登録を呼んだ応答を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str
        問題の識別子

    Returns
    ----------
    response: Any
        応答
    """
    response = client.post(f"/api/problems/{name}/bundle")

    return response


def test_auto_register(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論パッケージの無い問題に, 赤でない最も新しい実験の推論パッケージを
    登録してつなぎ, 2 度目は登録しないことを確かめる関数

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
    # 古い緑でない実験と, 新しい赤の実験 (需要の予測の問題に合う, 列を
    # 予測する推論パッケージ)
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    before = len(client.get("/api/bundles").json())
    project = tmp_path / "project"
    older = make_run(project, daily["path"])
    newer = make_run(project, daily["path"], day="2")
    write_evaluation(newer.parent, "trivial_test", [BAD_ROW])
    os.utime(older / "inference.yaml", (1_000_000, 1_000_000))
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    stub_needs(monkeypatch, True)

    # 赤の実験を飛ばし, 古い方を実験の一覧と同じ名前で登録してつなぐ
    response = auto(client, A)
    assert response.status_code == 200
    body = response.json()
    assert body["created"] is True and body["reason"] is None
    bundle = body["bundle"]
    assert bundle["path"] == str(older.resolve())
    assert bundle["name"].endswith("(run/1/10-00-00)")
    assert body["problem_name"]
    listed = client.get("/api/bundles").json()
    assert len(listed) == before + 1
    assert listed[0]["problem_id"] == A
    assert get(client, A).json()["state"] != "none"

    # 推論パッケージがあれば何もしない (二重に登録しない)
    body = auto(client, A).json()
    assert body == {
        "created": False, "bundle": None, "problem_name": None,
        "reason": None, "chained": False
    }
    assert len(client.get("/api/bundles").json()) == before + 1

    # 進捗を読んだ後に別の要求が先に登録した場合は, その推論パッケージを
    # 返し, 登録し直さない
    monkeypatch.setattr(
        "ml_provide.progress.progress_of",
        lambda request, problem_id: {"state": "none"}
    )
    body = auto(client, A).json()
    assert body["created"] is False
    assert body["bundle"]["id"] == bundle["id"]
    assert len(client.get("/api/bundles").json()) == before + 1


def test_auto_register_fresh(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    登録の後に学習し直した新しい実験があれば, 進みが stale (戻る段階は
    学習・評価) になり, 自動の登録がその実験を登録し, 登録した推論
    パッケージで推論するよう案内することを確かめる関数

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
    # 最初の実験を自動で登録し, 推論した結果がある
    added = client.post("/api/samples").json()
    daily = next(b for b in added if "日々の売上" in b["name"])
    project = tmp_path / "project"
    older = make_run(project, daily["path"])
    os.utime(older / "inference.yaml", (1_000_000, 1_000_000))
    save(tmp_path, A, shop_problem(), project)
    first = auto(client, A).json()["bundle"]
    write_result(tmp_path, "r1", "bundle_id", first["id"], amount_result(0.5))
    assert get(client, A).json()["next"]["path"] == "/results/r1"

    # 学習し直した実験ができると stale で, 開くと登録する案内
    def retrain(day: str) -> Path:
        time.sleep(0.01)
        place = make_run(project, daily["path"], day=day)
        stamp = time.time()
        os.utime(place / "inference.yaml", (stamp, stamp))
        time.sleep(0.01)
        return place

    newer = retrain("2")
    body = get(client, A).json()
    assert body["state"] == "stale" and body["back"] == "train"
    assert body["summary"] == FRESH_SUMMARY
    assert body["next"]["label"] == "推論する"
    assert body["next"]["detail"].startswith(AUTO_DETAIL)
    assert body["next"]["path"] is None

    # 自動の登録は新しい実験を登録し, まだ推論していないその推論パッケージ
    # で推論するよう案内する (古い結果の結論へは案内しない)
    body = auto(client, A).json()
    assert body["created"] is True and body["chained"] is False
    assert body["bundle"]["path"] == str(newer.resolve())
    fresh = body["bundle"]["id"]
    rows = {row["id"]: row for row in client.get("/api/bundles").json()}
    assert rows[fresh]["problem_id"] == A
    body = get(client, A).json()
    assert body["state"] == "stale" and body["back"] == "train"
    assert body["summary"] == (
        "新しく登録した推論パッケージでは、まだ推論していません。"
    )
    assert body["next"]["path"] == f"/bundles/{fresh}"

    # 自動で登録した推論パッケージを外しても, 同じ実験は登録し直さない
    # (前の推論パッケージが最後に登録したものに戻り, その結果で済み)
    assert client.delete(f"/api/bundles/{fresh}").status_code in (200, 204)
    assert get(client, A).json()["state"] == "done"
    assert auto(client, A).json()["created"] is False

    # 新しい実験の後に古い実験を選んで登録すれば, ユーザーの選択を覆さない
    middle = make_run(project, daily["path"], day="0")
    os.utime(middle / "inference.yaml", (2_000_000, 2_000_000))
    retrain("3")
    assert get(client, A).json()["state"] == "stale"
    response = client.post("/api/bundles", json={
        "path": str(middle), "problem": A
    })
    assert response.status_code == 201, response.text
    body = get(client, A).json()
    assert body["summary"] != FRESH_SUMMARY
    assert body["next"]["path"] == f"/bundles/{response.json()['id']}"
    assert auto(client, A).json()["created"] is False


def test_auto_register_skips(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    赤の実験だけの問題, 推論パッケージを持つ実験の無い問題, 選べなくなった
    作り方の答えが残る古い問題では登録せず, 無い問題は 404 になることを
    確かめる関数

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
    # 赤の実験だけなら登録しない (登録するかは判定を見てユーザーが決める.
    # 進捗の次にすることが実験の一覧のダイアログを指すので, 理由は返さない)
    added = client.post("/api/samples").json()
    before = len(client.get("/api/bundles").json())
    project = tmp_path / "project"
    place = make_run(project, added[0]["path"])
    write_evaluation(place.parent, "trivial_test", [BAD_ROW])
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    stub_needs(monkeypatch, True)
    body = auto(client, A).json()
    assert body["created"] is False and body["bundle"] is None
    assert body["reason"] is None
    assert len(client.get("/api/bundles").json()) == before

    # 方策パッケージを持つ実験だけなら何もしない
    policy_project = tmp_path / "policy-project"
    make_run(policy_project, str(POLICIES / "box"), "policy")
    save(tmp_path, B, example_problem(FORECAST_SAMPLE), policy_project)
    body = auto(client, B).json()
    assert body["created"] is False and body["reason"] is None
    assert len(client.get("/api/bundles").json()) == before

    # 選べなくなった作り方の答えが残る古い問題は, 推論パッケージを持つ実験が
    # あっても登録しない (問題の設定へ戻す blocked)
    other = tmp_path / "other-project"
    make_run(other, added[0]["path"])
    save(tmp_path, "dddddddddddd", retired_problem(), other)
    assert get(client, "dddddddddddd").json()["state"] == "blocked"
    body = auto(client, "dddddddddddd").json()
    assert body["created"] is False and body["reason"] is None
    assert len(client.get("/api/bundles").json()) == before

    # 無い問題と形の違う識別子
    assert auto(client, "cccccccccccc").status_code == 404
    assert auto(client, "x").status_code == 404


def test_done_conclusion_by_unclear_experiment(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論した表では当てになる結果でも, 黄の実験から作った推論パッケージなら
    要約が「確認できません」に下がり, 進みが「結論を見る」で結果の画面へ
    案内することを確かめる関数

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
    place = make_run(project, added[0]["path"])
    write_evaluation(place.parent, "trivial_test", [UNCLEAR_ROW])
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    bundle = client.post("/api/bundles", json={"path": str(place)}).json()
    write_result(tmp_path, "r1", "bundle_id", bundle["id"], amount_result(0.5))

    # 結果の数だけなら当てになるが, 黄の実験にそろえて差がはっきりしないに下がる
    from ml_provide import briefs

    verdicts: list[str] = []

    def record(*args: Any, **kwargs: Any) -> Any:
        brief = briefs.aligned_brief(*args, **kwargs)
        verdicts.append(brief["verdict"])
        return brief

    monkeypatch.setattr("ml_provide.progress.aligned_brief", record)
    body = get(client, A).json()
    assert body["state"] == "done"
    assert verdicts == ["unknown"]
    assert body["next"]["label"] == "結論を見る"
    assert body["next"]["path"] == "/results/r1"


def test_done_conclusion_skips_unreadable_latest(
    client: TestClient, tmp_path: Path
) -> None:
    """
    最も新しい結果の要約を作れなければ案内せず, 古い有効な結果へは
    落ちないことと, 壊れて読めない結果は飛ばして古い結果へ向くことを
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
    added = client.post("/api/samples").json()
    project = tmp_path / "project"
    place = make_run(project, added[0]["path"])
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    bundle = client.post("/api/bundles", json={"path": str(place)}).json()
    write_result(tmp_path, "r1", "bundle_id", bundle["id"], amount_result(0.5))

    # 読めない結果は飛ばすので, 古い結果の「結論を見る」へ向く
    broken = tmp_path / "home" / "results" / "r2"
    broken.mkdir()
    (broken / "result.yaml").write_text("[broken", encoding="utf-8")
    assert get(client, A).json()["next"]["path"] == "/results/r1"

    # 読めても要約を作れない新しい結果があれば, 古い結果へは落ちず案内しない
    write_result(tmp_path, "r3", "bundle_id", bundle["id"])
    assert get(client, A).json()["next"] is None


def test_done_conclusion_ignores_policy_results(
    client: TestClient, tmp_path: Path
) -> None:
    """
    方策の結果が新しく推論の結果が古いとき, 推論の結果の画面へ案内する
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
    added = client.post("/api/samples").json()
    project = tmp_path / "project"
    place = make_run(project, added[0]["path"])
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    bundle = client.post("/api/bundles", json={"path": str(place)}).json()
    write_result(tmp_path, "r1", "bundle_id", bundle["id"], amount_result(0.5))
    write_result(tmp_path, "p9", "policy_id", "ffffffffffff")

    assert get(client, A).json()["next"]["path"] == "/results/r1"
