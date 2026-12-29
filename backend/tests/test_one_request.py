"""
進みを 1 件返す間に同じファイルと同じ場所を調べ直さないことと, 調べ直さなくても
答えが変わらないことのテスト

時間は機械で変わるので, 読む回数と場所を調べる回数で確かめる
"""

import json
import os
import shutil
from collections import Counter
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Optional

import ml_inference
import ml_quest
import pytest
from fastapi.testclient import TestClient
from test_problems import shop_problem
from test_progress import (  # noqa: F401
    A,
    B,
    amount_result,
    client,
    get,
    make_run,
    problems_dir,
    save,
    write_result,
)
from test_progress_reads import add_others
from verdict_helpers import BAD_ROW, write_evaluation

from ml_provide import cache, experiments, progress
from ml_provide.one_request import once, one_request, real_place
from ml_provide.problem_files import is_stored_as, stored_id


def daily_sales(client: TestClient) -> str:  # noqa: F811
    """
    shop_problem の問題に合う, 見本の推論パッケージの場所を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    path: str
        推論パッケージのディレクトリ
    """
    listed = client.post("/api/samples").json()
    listed = listed or client.get("/api/bundles").json()
    path = next(b["path"] for b in listed if "日々の売上" in b["name"])

    return str(path)


def link_run(
    client: TestClient, project: Path, day: str = "1"  # noqa: F811
) -> tuple[Path, str]:
    """
    学習のプロジェクトに実験を作り, 推論パッケージを問題 A につないで登録する
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    project: Path
        学習のプロジェクト
    day: str = "1"
        実験の日付のディレクトリの名前

    Returns
    ----------
    made: tuple[Path, str]
        推論パッケージの場所と識別子
    """
    place = make_run(project, daily_sales(client), day=day)
    response = client.post(
        "/api/bundles", json={"path": str(place), "problem": A}
    )
    assert response.status_code == 201, response.text
    assert response.json()["problem_note"] is None

    return place, str(response.json()["id"])


def edit_registry(
    tmp_path: Path, change: Callable[[dict[str, Any]], None]
) -> None:
    """
    登録した推論パッケージの記録を直接書き換える関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: Callable[[dict[str, Any]], None]
        登録を 1 つ受け取って書き換える関数

    Returns
    ----------
    None
    """
    file = tmp_path / "home" / "bundles.json"
    entries = json.loads(file.read_text(encoding="utf-8"))
    for entry in entries:
        change(entry)
    file.write_text(json.dumps(entries), encoding="utf-8")


def counted(
    monkeypatch: pytest.MonkeyPatch, owner: Any, name: str
) -> Counter[str]:
    """
    関数を, 1 つ目の引数ごとに呼んだ回数を数えるものに差し替える関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        差し替え
    owner: Any
        関数を持つモジュールかクラス
    name: str
        関数の名前

    Returns
    ----------
    calls: Counter[str]
        1 つ目の引数の文字ごとの, 呼んだ回数
    """
    calls: Counter[str] = Counter()
    original = getattr(owner, name)

    def run(*args: Any, **kwargs: Any) -> Any:
        calls[str(args[0]) if args else ""] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, run)

    return calls


def outcome(find: Callable[[], Path]) -> tuple[str, str]:
    """
    場所を直した答えか, 出た例外を返す関数

    Parameters
    ----------
    find: Callable[[], Path]
        場所を直す計算

    Returns
    ----------
    found: tuple[str, str]
        "場所" と実際のパスか, 例外の種類の名前と文
    """
    try:
        found = ("場所", str(find()))
    except (OSError, RuntimeError, ValueError) as error:
        found = (type(error).__name__, str(error))

    return found


def test_once_only_inside() -> None:
    """
    once が答えを残すのは one_request の中だけで, 例外は残さないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    calls: list[int] = []

    def make() -> int:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("読めない")
        return len(calls)

    with one_request():
        with pytest.raises(OSError):
            once("a", make)
        assert [once("a", make), once("a", make)] == [2, 2]
        # 別の要求とは分け合わず, 抜けると元の要求の答えに戻る
        with one_request():
            assert once("a", make) == 3
        assert once("a", make) == 2
    assert [once("a", make), once("a", make)] == [4, 5]


def test_real_place_is_resolve(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    real_place が Path.resolve と同じ場所を返し, 同じ例外を出すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        今のディレクトリの差し替え

    Returns
    ----------
    None
    """
    # リンクのフォルダ, リンクをたどるリンク, 上へ戻るリンク, 根を指すリンク,
    # 循環したリンク, 先の無いリンク, 読めないフォルダ
    real = tmp_path / "real" / "inner"
    real.mkdir(parents=True)
    (real / "file").write_text("x", encoding="utf-8")
    links = {
        "link": tmp_path / "real", "again": Path("link/inner"),
        "real/up": Path("../link"), "root": Path("/"),
        "loop": tmp_path / "loop", "ping": Path("pong"),
        "pong": Path("ping"), "gone": tmp_path / "nothing" / "x",
    }
    for name, target in links.items():
        (tmp_path / name).symlink_to(target)
    closed = tmp_path / "closed"
    (closed / "in").mkdir(parents=True)
    closed.chmod(0)
    monkeypatch.chdir(real)
    heads = [*links, "real", "closed", "none", "real/inner/file"]
    tails = ["", "inner", "inner/file", "up/inner/file", "../real/inner",
             "x/../inner", "in/x", "a\0b", "あ", "n" * 300]
    places = [
        tmp_path / head / tail for head in heads for tail in tails
    ] + [Path("/"), Path("//"), Path(f"/{tmp_path}/link/inner"), Path("."),
         Path("file"), Path("../inner"), Path("")]
    expected = [outcome(place.resolve) for place in places]
    assert {"場所", "ValueError"} <= {kind for kind, _ in expected}

    # 先に調べた場所の答えを使う並びでも, 逆の並びでも, 要求の外でも同じ
    def found(items: list[Path]) -> list[tuple[str, str]]:
        return [outcome(lambda item=item: real_place(item)) for item in items]

    try:
        with one_request():
            assert found(places) == expected
            assert found(places) == expected
        with one_request():
            assert found(places[::-1]) == expected[::-1]
        assert found(places) == expected
    finally:
        closed.chmod(0o700)


def test_real_place_follows_moved_link(tmp_path: Path) -> None:
    """
    途中のフォルダのリンクを張り替えると, 次の要求では新しい場所を返すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for name in ("one", "two"):
        (tmp_path / name / "x").mkdir(parents=True)
    link = tmp_path / "link"
    for name in ("one", "two"):
        link.unlink(missing_ok=True)
        link.symlink_to(tmp_path / name)
        with one_request():
            assert real_place(link / "x") == (tmp_path / name / "x").resolve()


def test_stored_as_is_stored_id(tmp_path: Path) -> None:
    """
    is_stored_as が, どの場所と識別子でも stored_id と同じ答えになることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = tmp_path / "problems"
    outside = tmp_path / "outside"
    for folder in (root / A, root / B, outside):
        folder.mkdir(parents=True)
        (folder / "problem.yaml").write_text("x", encoding="utf-8")
    # 外を指す識別子が 2 つ, 中を指す識別子, 循環した識別子, 中を指す外の場所
    (root / "cccccccccccc").symlink_to(outside)
    (root / "dddddddddddd").symlink_to(outside)
    (root / "eeeeeeeeeeee").symlink_to(root / A)
    (root / "ffffffffffff").symlink_to(root / "ffffffffffff")
    (tmp_path / "link").symlink_to(root / A)
    (tmp_path / "all").symlink_to(root)
    names = [*(child.name for child in root.iterdir()), "none", "", ".."]
    texts = [None, "", "a\0b", "problem.yaml", str(outside / "problem.yaml"),
             str(tmp_path / "link" / "problem.yaml"), str(root / A),
             str(tmp_path / "none" / "problem.yaml")]
    texts += [str(root / name / "problem.yaml") for name in names]
    texts += [str(tmp_path / "all" / name / "problem.yaml") for name in names]
    seen: set[Optional[str]] = set()
    for problems in (root, tmp_path / "all", tmp_path / "none"):
        for text in texts:
            known = stored_id(text, problems)
            seen.add(known)
            with one_request():
                assert [is_stored_as(text, name, problems)
                        for name in names] == [known == name for name in names]
    assert {A, B, "cccccccccccc", None} <= seen


@pytest.mark.parametrize("kept", ["保存場所の中", "保存場所の外"])
def test_places_do_not_grow(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, kept: str
) -> None:
    """
    ほかの問題の推論パッケージが増えても, 同じフォルダを調べる回数が変わらず,
    ほかの問題の場所とは比べないことを確かめる関数

    登録の数だけ全ての場所を直すと, ML-Studio のホームにかかる時間が, 問題の
    数と推論パッケージの数を掛けた分だけ伸びるため

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え
    kept: str
        ほかの問題の推論パッケージにつないだ問題の設定の場所

    Returns
    ----------
    None
    """
    save(tmp_path, A, shop_problem(), tmp_path / "project")
    _, made = link_run(client, tmp_path / "project")
    write_result(tmp_path, "a1", "bundle_id", made, amount_result(0.5))
    top = tmp_path.resolve()
    shared = [str(top / "others"), str(top / "project" / "outputs"),
              str(problems_dir(top)), str(problems_dir(top) / A)]

    def move(entry: dict[str, Any]) -> None:
        if entry.get("problem") and entry["id"] != made:
            name = Path(entry["problem"]).parent.name
            entry["problem"] = str(tmp_path / "away" / name / "problem.yaml")

    def look() -> tuple[list[int], list[str], Any]:
        if kept == "保存場所の外":
            edit_registry(tmp_path, move)
        with monkeypatch.context() as patch:
            calls = counted(patch, os, "lstat")
            response = get(client, A)
        others = [path for path in calls
                  if path.startswith(str(problems_dir(top) / "00000000"))]
        return [calls[path] for path in shared], others, response.json()

    add_others(client, tmp_path, range(1))
    few, _, before = look()
    assert before["state"] == "done" and few[0] == 1
    add_others(client, tmp_path, range(1, 6))
    many, others, after = look()
    assert after == before and many == few
    if kept == "保存場所の外":
        assert others == []


def test_files_are_read_once(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    つないだ推論パッケージが 2 つある問題の進みを返す間に, 問題の設定と結果を
    1 回だけ読み, 問題を 1 回だけ確かめ, 変わっていない推論パッケージと, 使わない
    判定を読まないことを確かめる関数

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
    project = tmp_path / "project"
    save(tmp_path, A, shop_problem(), project)
    link_run(client, project)
    place, made = link_run(client, project, day="2")
    write_result(tmp_path, "a1", "bundle_id", made, amount_result(0.5))
    add_others(client, tmp_path, range(2))
    before = get(client, A).json()
    assert before["next"]["path"] == "/results/a1"

    with monkeypatch.context() as patch:
        loads = counted(patch, ml_quest, "load_problem")
        checks = counted(patch, ml_quest, "check")
        handoffs = counted(patch, ml_quest, "handoff")
        bundles = counted(patch, ml_inference, "load_bundle")
        stamps = counted(patch, cache, "bundle_stamp")
        verdicts = counted(patch, experiments, "read_verdict")
        metas = counted(patch, progress, "read_meta")
        texts = counted(patch, Path, "read_text")
        assert get(client, A).json() == before
    assert sum(loads.values()) == 1 and sum(handoffs.values()) == 1
    assert sum(checks.values()) == 0 and sum(bundles.values()) == 0
    # (どの実験よりも後に登録したので, 新しい実験の判定は要らない)
    assert sum(verdicts.values()) == 0
    assert stamps[str(place.resolve())] == 1 and max(stamps.values()) == 1
    assert sum(metas.values()) == 1
    # ほかの問題の結果は, 書かれている識別子を 1 回だけ見る
    results = tmp_path.resolve() / "home" / "results"
    assert texts[str(results / "x0" / "result.yaml")] == 1


def test_only_needed_verdicts(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    登録する実験を選ぶときに, 新しい順に, 判定が赤でない実験が見つかるまで
    だけ判定を読むことを確かめる関数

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
    project = tmp_path / "project"
    save(tmp_path, A, shop_problem(), project)
    source = daily_sales(client)
    for number in range(1, 6):
        place = make_run(project, source, day=str(number))
        # (コピーは元の時刻のままなので, 新しい順が決まるように分ける)
        os.utime(place / "inference.yaml", (number * 10**6,) * 2)
        if number == 5:
            write_evaluation(place.parent, "trivial_test", [BAD_ROW])
    with monkeypatch.context() as patch:
        verdicts = counted(patch, experiments, "read_verdict")
        body = get(client, A).json()
    assert body["state"] == "none" and body["next"]["path"] is None
    assert sorted(Path(path).parent.name for path in verdicts) == ["4", "5"]
    assert set(verdicts.values()) == {1}


def keep_times(file: Path, old: str, new: str) -> None:
    """
    大きさと更新時刻を変えずに, ファイルの文字を置き換える関数

    Parameters
    ----------
    file: Path
        ファイル
    old: str
        元の文字
    new: str
        同じ長さの新しい文字

    Returns
    ----------
    None
    """
    status = file.stat()
    text = file.read_text(encoding="utf-8")
    assert old in text and len(old) == len(new)
    file.write_text(text.replace(old, new), encoding="utf-8")
    os.utime(file, ns=(status.st_atime_ns, status.st_mtime_ns))


# つないだ推論パッケージと問題を変える操作 (場所の表を受け取る) と, 変えた後の
# 状態
CHANGES: dict[str, tuple[Callable[[dict[str, Path]], object], str]] = {
    "目的の列を時刻を残して書き換え": (
        lambda at: keep_times(
            at["bundle"] / "dataset" / "dataset.yaml", "sales", "salez"
        ), "stale"
    ),
    "推論パッケージが壊れた": (
        lambda at: (at["bundle"] / "inference.yaml").write_text(
            "x: [", encoding="utf-8"
        ), "stale"
    ),
    "推論パッケージが消えた": (
        lambda at: shutil.rmtree(at["bundle"]), "stale"
    ),
    "重みが消えた": (lambda at: at["weights"].unlink(), "stale"),
    "問題を時刻を残して書き換え": (
        lambda at: keep_times(at["problem"], "sales", "salez"), "stale"
    ),
    "問題の名前だけ書き換え": (
        lambda at: at["problem"].write_text(
            at["problem"].read_text(encoding="utf-8") + "\n# 直した\n",
            encoding="utf-8"
        ), "done"
    ),
    "問題を別の場所に移してリンクにした": (
        lambda at: swap(at["problem"].parent, at["aside"]), "404"
    ),
    "プロジェクトを移してリンクにした": (
        lambda at: swap(at["project"], at["aside"]), "done"
    ),
    "推論パッケージを移してリンクにした": (
        lambda at: swap(at["bundle"], at["aside"]), "done"
    ),
    "結果が消えた": (lambda at: shutil.rmtree(at["result"]), "none"),
}


def swap(place: Path, aside: Path) -> None:
    """
    フォルダを別の場所に移し, 元の場所をそこへのリンクにする関数

    Parameters
    ----------
    place: Path
        フォルダ
    aside: Path
        移す先 (まだ無い場所)

    Returns
    ----------
    None
    """
    place.rename(aside)
    place.symlink_to(aside, target_is_directory=True)


def both(
    client: TestClient, monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> Any:
    """
    問題 A の進みを, 答えを使い回す読み方と, 何も使い回さない読み方の両方で
    読み, 同じことを確かめて返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    response: Any
        応答
    """
    response = get(client, A)
    with monkeypatch.context() as patch:
        patch.setattr(progress, "one_request", nullcontext)
        for name in ("LIGHTS", "MODELS", "DESCRIPTIONS"):
            patch.setattr(cache, name, type(getattr(cache, name))())
        plain = get(client, A)
    assert (response.status_code, response.text) == (
        plain.status_code, plain.text
    )

    return response


@pytest.mark.parametrize("change", CHANGES)
def test_changes_are_seen(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    """
    進みを 1 度読んだ後に変えたファイルとリンクが, 次の進みに表れることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え
    change: str
        変える操作の名前

    Returns
    ----------
    None
    """
    project = tmp_path / "project"
    save(tmp_path, A, shop_problem(), project)
    place, made = link_run(client, project)
    write_result(tmp_path, "a1", "bundle_id", made, amount_result(0.5))
    weights = cache.weights_of(ml_inference.load_bundle(place))
    assert weights is not None
    before = both(client, monkeypatch).json()
    assert before["state"] == "done"

    operate, state = CHANGES[change]
    operate({
        "project": project, "bundle": place, "weights": weights,
        "problem": problems_dir(tmp_path) / A / "problem.yaml",
        "aside": tmp_path / "aside",
        "result": tmp_path / "home" / "results" / "a1",
    })
    response = both(client, monkeypatch)
    if state == "404":
        assert response.status_code == 404
        return
    assert response.status_code == 200, response.text
    assert response.json()["state"] == state
    assert (response.json() == before) is (state == "done")


def test_relinked_bundle_is_read_again(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    途中のフォルダのリンクを, 重みだけが無いコピー (時刻も同じ) へ張り替えた
    ときに, 前に読んだ推論パッケージを使わないことを確かめる関数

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
    project = tmp_path / "project"
    save(tmp_path, A, shop_problem(), project)
    place, made = link_run(client, project)
    write_result(tmp_path, "a1", "bundle_id", made, amount_result(0.5))
    # 登録の場所を, 学習のプロジェクトを指すリンクの下にする
    link = tmp_path / "link"
    link.symlink_to(project)
    inside = place.relative_to(project)

    def move(entry: dict[str, Any]) -> None:
        if entry["id"] == made:
            entry["path"] = str(link / inside)

    edit_registry(tmp_path, move)
    assert both(client, monkeypatch).json()["state"] == "done"

    copy = tmp_path / "copy"
    shutil.copytree(project, copy)
    weights = cache.weights_of(ml_inference.load_bundle(copy / inside))
    assert weights is not None and weights.is_relative_to(copy.resolve())
    weights.unlink()
    link.unlink()
    link.symlink_to(copy)
    body = both(client, monkeypatch).json()
    assert body["state"] == "stale" and body["back"] == "problem"

    # 同じフォルダの名前を替えただけでも, 前に読んだ場所のままにしない
    before = cache.light_stamp(str(link))
    copy.rename(tmp_path / "renamed")
    link.unlink()
    link.symlink_to(tmp_path / "renamed")
    assert cache.light_stamp(str(link)) != before


def test_weights_outside_bundle(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論パッケージの外にある重みが消えたことと戻ったことが, 次の進みに表れることを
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
    project = tmp_path / "project"
    save(tmp_path, A, shop_problem(), project)
    place, made = link_run(client, project)
    write_result(tmp_path, "a1", "bundle_id", made, amount_result(0.5))
    weights = cache.weights_of(ml_inference.load_bundle(place))
    assert weights is not None
    outside = place.parent / weights.name
    weights.rename(outside)
    info = place / "inference.yaml"
    info.write_text(info.read_text(encoding="utf-8").replace(
        f"weights: {weights.name}", f"weights: {json.dumps(str(outside))}"
    ), encoding="utf-8")
    assert both(client, monkeypatch).json()["state"] == "done"

    outside.rename(tmp_path / "aside.pt")
    assert both(client, monkeypatch).json()["state"] == "stale"
    (tmp_path / "aside.pt").rename(outside)
    assert both(client, monkeypatch).json()["state"] == "done"


def test_light_bundle_is_shared_safely(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    変わらない推論パッケージは読み直さず, 組み立てたモデルはキャッシュに残さない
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
    path = str(make_run(tmp_path / "project", daily_sales(client)))
    calls = counted(monkeypatch, ml_inference, "load_bundle")
    plain = ml_inference.load_bundle(path)
    first = cache.light_bundle(path)
    assert first == plain
    first.cache["model"] = object()
    second = cache.light_bundle(path)
    assert calls[path] == 2 and second == plain
    second.cache["model"] = object()
    assert "model" not in cache.LIGHTS[path][1].cache
    cache.forget(path)
    cache.light_bundle(path)
    assert calls[path] == 3
