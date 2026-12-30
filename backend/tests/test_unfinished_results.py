"""
書き終える前の結果を一覧に出さず, 途中で失敗したら何も残さないことのテスト
"""

import os
import shutil
import time
from pathlib import Path
from typing import Any

import ml_inference
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_asked_texts import model  # noqa: F401
from test_bundle_v3 import register
from test_chains import PROBLEM_ID, chained  # noqa: F401
from test_writings import asks

from ml_provide import api, chains
from ml_provide.app import create_api
from ml_provide.owned import is_busy
from ml_provide.store import ABANDONED_SECONDS, Store


@pytest.fixture
def seen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> list[tuple[list[str], bool]]:
    """
    結果のファイルを 1 つ書くたびに, 一覧に出ている結果を控える関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    seen: list[tuple[list[str], bool]]
        一覧に出ている結果の識別子と, 書いている途中とみなしたか. 書いた順
    """
    store = Store(tmp_path / "home")
    seen: list[tuple[list[str], bool]] = []

    def watch(place: Any, name: str) -> None:
        write = getattr(place, name)

        def write_and_look(item: Any, path: Any, *given: Any, **named: Any):
            made = write(item, path, *given, **named)
            if store.results_dir in Path(str(path)).parents:
                seen.append((store.result_ids(), is_busy()))
            return made

        monkeypatch.setattr(place, name, write_and_look)

    watch(ml_inference, "write_result")
    watch(pd.DataFrame, "to_csv")
    watch(Path, "write_text")

    return seen


def ask(
    client: TestClient, kind: str, chained: dict[str, Any],  # noqa: F811
    model: Path, tmp_path: Path  # noqa: F811
) -> Any:
    """
    結果の種類ごとに推論を頼む関数

    Parameters
    ----------
    client: TestClient
        クライアント
    kind: str
        column (列の予測), language (言語モデルの返事), chain (段をつないだ推論)
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    model: Path
        言語モデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    response: Any
        返事
    """
    body: dict[str, Any] = {"source": str(chained["csv"])}
    place = f"/api/bundles/{chained['weather']}/predict"
    if kind == "language":
        place = f"/api/bundles/{register(client, model)['id']}/predict"
        body = dict(asks(tmp_path))
    elif kind == "chain":
        place = f"/api/chains/{PROBLEM_ID}/predict"
        body["bundles"] = {
            "天気": chained["weather"], "傘": chained["umbrella"]
        }
    response = client.post(place, json=body)

    return response


@pytest.mark.parametrize("kind", ["column", "language", "chain"])
def test_result_appears_when_finished(
    kind: str, client: TestClient, chained: dict[str, Any],  # noqa: F811
    model: Path, tmp_path: Path,  # noqa: F811
    seen: list[tuple[list[str], bool]]
) -> None:
    """
    結果のファイルを書いている間は一覧に出ず, 全て書き終えてから, 読める結果
    だけが出ることを確かめる関数

    Parameters
    ----------
    kind: str
        結果の種類 (ask)
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    model: Path
        言語モデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    seen: list[tuple[list[str], bool]]
        書くたびの一覧

    Returns
    ----------
    None
    """
    response = ask(client, kind, chained, model, tmp_path)
    assert response.status_code == 201, response.text
    assert len(seen) >= 3
    assert all(ids == [] and busy for ids, busy in seen)
    assert not is_busy()

    # 書き終えた結果だけが 1 つ残る
    store = Store(tmp_path / "home")
    result_id = response.json()["id"]
    assert [place.name for place in store.results_dir.iterdir()] == [
        result_id
    ]
    listed = client.get("/api/results").json()
    assert [item["id"] for item in listed] == [result_id]
    opened = client.get(f"/api/results/{result_id}")
    assert opened.status_code == 200
    assert opened.json()["summary"] == response.json()["summary"]


@pytest.mark.parametrize("kind, broken", [
    ("column", "write"), ("column", "conclude"), ("language", "conclude"),
    ("chain", "write"), ("chain", "table"),
])
def test_failure_leaves_nothing(
    kind: str, broken: str, client: TestClient,  # noqa: F811
    chained: dict[str, Any], model: Path, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    結果を書いている途中で失敗すると, 書いた分が一覧にもフォルダにも残らない
    ことを確かめる関数

    Parameters
    ----------
    kind: str
        結果の種類 (ask)
    broken: str
        失敗する所. write (結果の書き出し), conclude (結論の出し直し), table
        (途中の段の表)
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    model: Path
        言語モデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    write = ml_inference.write_result

    def fail(*given: Any, **named: Any) -> Any:
        if broken == "write":
            write(*given, **named)
        raise ValueError("書けません")

    if broken == "write":
        monkeypatch.setattr(ml_inference, "write_result", fail)
    elif broken == "conclude":
        monkeypatch.setattr(api, "conclude_into", fail)
    else:
        monkeypatch.setattr(chains, "CHAIN_DIR", "missing/chain")
    response = ask(client, kind, chained, model, tmp_path)
    assert response.status_code == 400, response.text
    assert client.get("/api/results").json() == []
    assert not is_busy()
    store = Store(tmp_path / "home")
    assert not store.results_dir.is_dir() or not list(
        store.results_dir.iterdir()
    )


def test_ignore_left_behind(
    client: TestClient, chained: dict[str, Any],  # noqa: F811
    model: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    書いている途中でアプリが落ちて残ったディレクトリを, 一覧に出さず, 開けない
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    model: Path
        言語モデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    made = ask(client, "column", chained, model, tmp_path).json()["id"]
    store = Store(tmp_path / "home")
    left = store.results_dir / f".{made}"
    shutil.copytree(store.results_dir / made, left)
    assert store.result_ids() == [made]
    assert [item["id"] for item in client.get("/api/results").json()] == [
        made
    ]
    assert client.get(f"/api/results/.{made}").status_code == 404


def test_drop_left_behind(tmp_path: Path) -> None:
    """
    起動するときに, 書いている途中で落ちて残った結果だけを消すことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    old = time.time() - ABANDONED_SECONDS - 60
    names = {
        # 書いている途中で落ちて残ったもの
        "results/.20260102-030405-0a1b2c": False,
        "policy_results/.20260102-030405-0a1b2c.writing": False,
        # 書き終えた結果と, 使う人が置いたもの
        "results/20260102-030405-0a1b2c": True,
        "results/.20260102-030405-memo": True,
        "results/.20260102-030405-0a1b2c.bak": True,
        "results/.git": True,
        # 別のアプリが書いている途中のもの (後で書いたファイルがある)
        "results/.20260102-030405-0a1b2d": True,
    }
    for name in names:
        inside = tmp_path / name / "parts" / "0"
        inside.mkdir(parents=True)
        (tmp_path / name / "result.yaml").write_text("a: 1")
        (inside / "values.csv").write_text("a")
        for path in (inside / "values.csv", inside, inside.parent,
                     tmp_path / name / "result.yaml", tmp_path / name):
            os.utime(path, (old, old))
    os.utime(tmp_path / "results/.20260102-030405-0a1b2d/parts/0/values.csv")

    # 外のフォルダへのリンクは, 中身も, リンクも残す
    link = tmp_path / "results/.20260102-030405-0a1b2e"
    outside = tmp_path / "outside"
    outside.mkdir()
    link.symlink_to(outside, target_is_directory=True)
    (outside / "keep.csv").write_text("a")
    for path in (outside / "keep.csv", outside):
        os.utime(path, (old, old))
    os.utime(link, (old, old), follow_symlinks=False)

    # 仕様の書き出しでは, 保存場所に触らない
    create_api(tmp_path, keep_verdicts=False)
    assert all((tmp_path / name).is_dir() for name in names)
    create_api(tmp_path)
    assert {name: (tmp_path / name).is_dir() for name in names} == names
    assert link.is_symlink() and (outside / "keep.csv").is_file()


def test_start_without_clearing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    残った結果を読めなくても, 起動は止まらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    None
    """
    left = tmp_path / "results" / ".20260102-030405-0a1b2c"
    left.mkdir(parents=True)

    def refuse(path: Path, *given: Any) -> None:
        raise PermissionError(13, "読めません", str(path))

    for name in ("rglob", "iterdir"):
        with monkeypatch.context() as patch:
            patch.setattr(Path, name, refuse)
            Store(tmp_path).drop_unfinished(left.parent)
        assert left.is_dir()
