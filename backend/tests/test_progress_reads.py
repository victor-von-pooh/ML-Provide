import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient
from ml_quest import example_problem
from samples import FORECAST_SAMPLE
from test_chains import (  # noqa: F401
    PROBLEM_ID,
    chained,
    chained_problem,
    write_chain_result,
)
from test_own_parts import infer_part, mixed  # noqa: F401
from test_progress import (  # noqa: F401
    POLICIES,
    A,
    B,
    amount_result,
    auto,
    client,
    get,
    make_run,
    problems_dir,
    save,
    stub_needs,
    write_result,
)

from ml_provide import experiments, progress
from ml_provide.store import Store

# 結果のファイルの書き方 (ID は推論パッケージの識別子, HEAD は先頭の 5 文字,
# TAIL は残り, CODE は先頭の 1 文字の番号に置き換える)
SPELLINGS = {
    "引用符無し": "format_version: 1\nbundle_id: ID\n",
    "一重引用符": "format_version: 1\nbundle_id: 'ID'\n",
    "二重引用符": 'format_version: 1\nbundle_id: "ID"\n',
    "次の行": "bundle_id:\n  ID\nformat_version: 1\n",
    "手で書いたコメント付き": "# 直した\nbundle_id:   ID   # 済み\n",
    "JSON": '{"format_version": 1, "bundle_id": "ID"}',
    "行を分けた JSON": '{\n "bundle_id":\n  "ID",\n "format_version": 1\n}\n',
    "複数行の文字 (そのまま)": "bundle_id: |-\n  ID\nformat_version: 1\n",
    "複数行の文字 (折り返し)": "bundle_id: >-\n  ID\nformat_version: 1\n",
    "型の印": "bundle_id: !!str ID\nformat_version: 1\n",
    "別の名前で参照": "first: &one ID\nbundle_id: *one\nformat_version: 1\n",
    "別の表から写す": "base: &base {bundle_id: ID}\n<<: *base\n",
    "文字の番号": 'bundle_id: "\\xCODETAIL"\nformat_version: 1\n',
    "途中で折り返し": 'bundle_id: "HEAD\\\n  TAIL"\nformat_version: 1\n',
    "Windows の改行": "format_version: 1\r\nbundle_id: ID\r\n",
}

# 読めない result.yaml の中身
BROKEN = {
    "閉じていない": b"bundle_id: [ID\n",
    "表でない": b"- ID\n",
    "UTF-8 でない": b"bundle_id: ID\nname: \xff\xfe\n",
    "新しいバージョン": b"bundle_id: ID\nformat_version: 999\n",
    "空": b"",
}


def add_others(
    client: TestClient, tmp_path: Path, numbers: range  # noqa: F811
) -> None:
    """
    ほかの問題と, その推論パッケージと結果を保存場所に足す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    numbers: range
        足す問題の番号 (1 つの番号ごとに, 問題と推論パッケージを 1 つずつ,
        推論の結果と段をつないだ結果と方策の結果を 1 つずつ足す)

    Returns
    ----------
    None
    """
    source = client.post("/api/samples").json()
    source = source or client.get("/api/bundles").json()
    path = next(b["path"] for b in source if "来店数" in b["name"])
    for number in numbers:
        # (識別子と結果の名前は, 確かめる問題より先に並ぶもの)
        name = f"0000000000{number:02d}"
        project = tmp_path / "others" / str(number)
        place = make_run(project, path)
        save(tmp_path, name, example_problem(FORECAST_SAMPLE), project)
        response = client.post(
            "/api/bundles", json={"path": str(place), "problem": name}
        )
        assert response.status_code == 201, response.text
        bundle_id = response.json()["id"]
        write_result(tmp_path, f"x{number}", "bundle_id", bundle_id)
        write_chain_result(tmp_path, f"y{number}", bundle_id, name, 0.5)
        write_result(tmp_path, f"z{number}", "policy_id", f"other{number}")


def count_reads(
    client: TestClient, name: str,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> tuple[int, Any]:
    """
    進みを 1 回返す間に, YAML を読む回数を数える関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str
        問題の識別子
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    reads: tuple[int, Any]
        YAML を読んだ回数と, 進みの応答
    """
    # 推論パッケージの中身は 1 度読むと覚えるので, 先に 1 回返しておく
    get(client, name)
    count = 0
    load = yaml.load

    def counted(*args: Any, **kwargs: Any) -> Any:
        nonlocal count
        count += 1
        return load(*args, **kwargs)

    with monkeypatch.context() as patch:
        # (safe_load も中で load を呼ぶ)
        patch.setattr(yaml, "load", counted)
        response = get(client, name)
    assert response.status_code == 200, response.text

    return count, response.json()


def fake_request(tmp_path: Path) -> Any:
    """
    問題の設定の保存場所だけを持つリクエストを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    request: Any
        リクエストの代わり
    """
    state = SimpleNamespace(problems_dir=problems_dir(tmp_path))
    request = SimpleNamespace(app=SimpleNamespace(state=state))

    return request


@pytest.mark.parametrize("kind", ["実験だけ", "推論パッケージ", "方策"])
def test_reads_do_not_grow(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    """
    ほかの問題と推論パッケージと結果が増えても, 1 問の進みを返す間に YAML を
    読む回数と返事が変わらないことを確かめる関数

    問題ごとに全ての設定と結果を読むと, ML-Studio のホームにかかる時間が
    問題の数の 2 乗で伸びるため

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え
    kind: str
        確かめる問題が持つもの

    Returns
    ----------
    None
    """
    add_others(client, tmp_path, range(1))
    project = tmp_path / "project"
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    if kind == "方策":
        place = make_run(project, str(POLICIES / "box"), "policy")
        made = client.post("/api/policies", json={"path": str(place)}).json()
        write_result(tmp_path, "a1", "policy_id", made["id"])
    else:
        listed = client.get("/api/bundles").json()
        path = next(b["path"] for b in listed if "来店数" in b["name"])
        place = make_run(project, path)
    if kind == "推論パッケージ":
        made = client.post("/api/bundles", json={"path": str(place)}).json()
        write_result(
            tmp_path, "a1", "bundle_id", made["id"], amount_result(0.5)
        )

    # ほかの問題が 1 つのときと 6 つのときの比べ
    few, before = count_reads(client, A, monkeypatch)
    assert before["state"] == ("none" if kind == "実験だけ" else "done")
    add_others(client, tmp_path, range(1, 6))
    many, after = count_reads(client, A, monkeypatch)
    assert after == before
    assert many == few > 0


def test_chain_reads_do_not_grow(
    client: TestClient, chained: dict[str, Any],  # noqa: F811
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    段に分けた問題でも, ほかの問題が増えたときに YAML を読む回数と返事が
    変わらないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    write_chain_result(tmp_path, "a1", chained["umbrella"], PROBLEM_ID, 0.5)
    add_others(client, tmp_path, range(1))
    few, before = count_reads(client, PROBLEM_ID, monkeypatch)
    assert before["next"]["path"] == "/results/a1"
    add_others(client, tmp_path, range(1, 6))
    many, after = count_reads(client, PROBLEM_ID, monkeypatch)
    assert after == before
    assert many == few > 0


def test_own_join_reads_do_not_grow(
    client: TestClient, mixed: dict[str, Any],  # noqa: F811
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    段の間を自分のコードでつなぐ問題でも, ほかの問題が増えたときに YAML を
    読む回数と返事が変わらないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    mixed: dict[str, Any]
        1 段目に合うテンプレートの無い問題の, 段の場所
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    infer_part(client, mixed["umbrella"], mixed["csv"])
    add_others(client, tmp_path, range(1))
    few, before = count_reads(client, PROBLEM_ID, monkeypatch)
    assert before["state"] == "done"
    assert before["next"]["path"].startswith("/results/")
    add_others(client, tmp_path, range(1, 6))
    many, after = count_reads(client, PROBLEM_ID, monkeypatch)
    assert after == before
    assert many == few > 0


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_result_found_in_any_spelling(
    client: TestClient, tmp_path: Path, spelling: str  # noqa: F811
) -> None:
    """
    result.yaml を手で書き直して識別子の書き方が変わっても, 推論済みと
    数えることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    spelling: str
        書き方の名前

    Returns
    ----------
    None
    """
    source = client.post("/api/samples").json()[0]["path"]
    project = tmp_path / "project"
    place = make_run(project, source)
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    drawn = client.post("/api/bundles", json={"path": str(place)}).json()["id"]
    # 乱数の識別子が数字だけだと, 引用符の無い書き方を YAML が数として読むので,
    # 英字の入った決まった値に替える
    made = "a1b2c3d4e5f6"
    listed = tmp_path / "home" / "bundles.json"
    listed.write_text(
        listed.read_text(encoding="utf-8").replace(drawn, made),
        encoding="utf-8",
    )
    text = SPELLINGS[spelling]
    if "CODE" in text:
        text = text.replace("CODE", f"{ord(made[0]):x}")
        text = text.replace("TAIL", made[1:])
    text = text.replace("HEAD", made[:5]).replace("TAIL", made[5:])
    text = text.replace("ID", made)
    assert yaml.safe_load(text)["bundle_id"] == made

    # 結果が無ければまだ, 置けば済み
    assert get(client, A).json()["state"] == "none"
    folder = tmp_path / "home" / "results" / "r1"
    folder.mkdir(parents=True)
    (folder / "result.yaml").write_bytes(text.encode("utf-8"))
    assert get(client, A).json()["state"] == "done"


@pytest.mark.parametrize("name", ["売上 の 予測", "it's", "a: b", "", "売上"])
def test_unusual_id_is_always_read(name: str) -> None:
    """
    空白や記号を含む識別子は, ファイルの文字のままでは見つからない書き方が
    あるので, いつも YAML として読むことを確かめる関数

    Parameters
    ----------
    name: str
        登録を手で書き直したときの識別子

    Returns
    ----------
    None
    """
    assert progress.mentions("bundle_id: other\n", {name})
    assert not progress.mentions("bundle_id: other\n", {"0123456789ab"})
    assert not progress.mentions("bundle_id: other\n", set())


@pytest.mark.parametrize("broken", BROKEN)
def test_broken_files_change_nothing(
    client: TestClient, tmp_path: Path, broken: str  # noqa: F811
) -> None:
    """
    読めない問題の設定や結果が混ざっていても, 進みが変わらないことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    broken: str
        壊れ方の名前

    Returns
    ----------
    None
    """
    source = client.post("/api/samples").json()[0]["path"]
    project = tmp_path / "project"
    place = make_run(project, source)
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    made = client.post("/api/bundles", json={"path": str(place)}).json()["id"]
    first = get(client, A).json()
    assert first["state"] == "none"

    # 自分の識別子が書かれた読めない結果, ほかの識別子の読めない結果,
    # 読めない問題の設定を, 読める結果より新しいものとして置く
    results = tmp_path / "home" / "results"
    for index, name in enumerate([made, "ffffffffffff"]):
        folder = results / f"z{index}"
        folder.mkdir(parents=True)
        (folder / "result.yaml").write_bytes(
            BROKEN[broken].replace(b"ID", name.encode())
        )
    other = problems_dir(tmp_path) / B
    other.mkdir()
    (other / "problem.yaml").write_bytes(BROKEN[broken])
    assert get(client, A).json() == first
    write_result(tmp_path, "a1", "bundle_id", made, amount_result(0.5))
    body = get(client, A).json()
    assert body["state"] == "done"
    assert body["next"]["path"] == "/results/a1"


@pytest.mark.parametrize("gone", ["結果", "読む直前の結果", "実験"])
def test_removed_while_reading(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    """
    保存場所を見て回る間に結果や推論パッケージが消えても, エラーにせず,
    消えた後と同じ進みを返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え
    gone: str
        見て回る間に消えるもの

    Returns
    ----------
    None
    """
    source = client.post("/api/samples").json()[0]["path"]
    project = tmp_path / "project"
    place = make_run(project, source)
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    made = client.post("/api/bundles", json={"path": str(place)}).json()["id"]
    write_result(tmp_path, "a1", "bundle_id", made, amount_result(0.5))
    write_result(tmp_path, "z1", "bundle_id", made, amount_result(0.5))
    assert get(client, A).json()["next"]["path"] == "/results/z1"
    newest = tmp_path / "home" / "results" / "z1"

    def removing(function: Callable[..., Any], folder: Path) -> Any:
        def run(*args: Any, **kwargs: Any) -> Any:
            value = function(*args, **kwargs)
            shutil.rmtree(folder, ignore_errors=True)
            return value

        return run

    # 一覧を作った後, 文字を見た後, 問題の設定を読んだ後のどれかで消す
    if gone == "結果":
        monkeypatch.setattr(
            Store, "result_ids", removing(Store.result_ids, newest)
        )
    elif gone == "読む直前の結果":
        monkeypatch.setattr(
            progress, "mentions", removing(progress.mentions, newest)
        )
    else:
        monkeypatch.setattr(
            progress, "known_projects",
            removing(progress.known_projects, place.parent)
        )
    during = get(client, A)
    assert during.status_code == 200, during.text
    monkeypatch.undo()
    assert not (place if gone == "実験" else newest).exists()
    assert during.json() == get(client, A).json()


def test_shared_project(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    同じ学習のプロジェクトを 2 つの問題が記録しているとき, どちらの進みも
    同じ推論パッケージを数え, 自動の登録では名前の順で先の問題の名前を
    使うことを確かめる関数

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
    source = client.post("/api/samples").json()[0]["path"]
    project = tmp_path / "project"
    make_run(project, source)
    problem = example_problem(FORECAST_SAMPLE)
    for name, title in [(A, "先の問題"), (B, "後の問題")]:
        save(tmp_path, name, {**problem, "name": title}, project)
    stub_needs(monkeypatch, True)

    # 実験の一覧と同じ名前での登録
    bundle = auto(client, B).json()["bundle"]
    listed = client.get("/api/experiments", params={"project": B}).json()
    assert listed["experiments"][0]["problem"] in bundle["name"]
    assert "先の問題" in bundle["name"]

    # 登録した推論パッケージと結果を, どちらの問題の進みも数える
    write_result(
        tmp_path, "r1", "bundle_id", bundle["id"], amount_result(0.5)
    )
    for name in (A, B):
        assert get(client, name).json()["next"]["path"] == "/results/r1"


def test_shared_part_project(
    client: TestClient, pathfinder_home: Path, tmp_path: Path,  # noqa: F811
) -> None:
    """
    段の学習のプロジェクトを別の問題も記録しているとき, 段の自動の登録でも
    名前の順で先の問題の名前を使うことを確かめる関数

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
    source = client.post("/api/samples").json()[0]["path"]
    projects = tmp_path / "projects"
    chained_problem(pathfinder_home, projects)
    for part in ("weather", "umbrella"):
        make_run(projects / part, source)
    problem = example_problem(FORECAST_SAMPLE)
    save(
        tmp_path, "000000000000", {**problem, "name": "先の問題"},
        projects / "umbrella"
    )
    body = auto(client, PROBLEM_ID).json()
    assert body["created"] is True and body["chained"] is True
    assert "先の問題" in body["bundle"]["name"]
    assert body["problem_name"] == "傘を持っていくか"


def test_id_in_other_field_is_not_counted(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    識別子が別の項目に書かれているだけの結果 (前の段で使った推論パッケージ
    など) を, その推論パッケージの結果と数えないことを確かめる関数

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
    source = client.post("/api/samples").json()[0]["path"]
    project = tmp_path / "project"
    place = make_run(project, source)
    save(tmp_path, A, example_problem(FORECAST_SAMPLE), project)
    made = client.post("/api/bundles", json={"path": str(place)}).json()["id"]
    before = get(client, A).json()
    parts = {"chain": {"problem_id": B, "parts": [{"bundle_id": made}]}}
    write_result(tmp_path, "z1", "bundle_id", "ffffffffffff", parts)
    assert before["state"] == "none" and get(client, A).json() == before

    # 自分の結果があっても, 案内する結果は変わらない
    write_result(tmp_path, "a1", "bundle_id", made, amount_result(0.5))
    assert get(client, A).json()["next"]["path"] == "/results/a1"


def test_truncated_listing_keeps_order(
    client: TestClient, chained: dict[str, Any],  # noqa: F811
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    段ごとの学習のプロジェクトを上限で打ち切るとき, 進みで数える実験が
    実験の一覧と同じになることを確かめる関数

    名前の順で先の問題が後ろの段のプロジェクトを記録していると, 一覧では
    そのプロジェクトが前に並ぶため

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    source = client.get("/api/bundles").json()[0]["path"]
    projects = tmp_path / "projects"
    for stamp, part in enumerate(["weather", "umbrella"], start=1):
        place = make_run(projects / part, source)
        # (コピーは元の時刻のままなので, 新しい順が決まるように分ける)
        os.utime(place / "inference.yaml", (stamp * 10**6, stamp * 10**6))
    save(
        tmp_path, "000000000000", example_problem(FORECAST_SAMPLE),
        projects / "umbrella"
    )
    request = fake_request(tmp_path)

    def compare() -> list[str]:
        rows, _ = progress.experiment_kinds(request, PROBLEM_ID)
        listed = client.get(
            "/api/experiments", params={"project": PROBLEM_ID}
        ).json()["experiments"]
        assert [row["path"] for row in rows] == [
            row["path"] for row in listed
        ]
        return [row["path"] for row in rows]

    assert len(compare()) == 2
    monkeypatch.setattr(experiments, "MAX_EXPERIMENTS", 1)
    kept = compare()
    assert len(kept) == 1 and "umbrella" in kept[0]


def test_results_written_by_app_are_plain(tmp_path: Path) -> None:
    """
    アプリが書く形の結果は, 日本語を含んでいても関わらなければ YAML として
    読まずに済むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    meta = {"format_version": 1, "bundle_id": "a" * 12, "name": "売上の予測"}
    text = yaml.safe_dump(meta, allow_unicode=True, sort_keys=False)
    assert not progress.mentions(text, {"b" * 12})
    # (\u で始まる書き方の JSON は, 逆斜線があるので読んで確かめる)
    assert progress.mentions(json.dumps(meta), {"b" * 12})
