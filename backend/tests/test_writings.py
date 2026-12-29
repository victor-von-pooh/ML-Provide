"""
言語モデルに全ての件を裏で書かせ, 途中で止められるようにする処理のテスト
"""

import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ml_inference.language as language_module
import pytest
from fastapi.testclient import TestClient
from test_asked_texts import TEXTS, model  # noqa: F401
from test_bundle_v3 import register
from test_noise_bundle import client  # noqa: F401

from ml_provide.api import PREDICT_LOCK, give_way
from ml_provide.fair_lock import FairLock
from ml_provide.owned import is_busy
from ml_provide.writings import WRITINGS, NothingWritten, Writing

# 待つ秒の上限
LONGEST = 20.0


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> threading.Semaphore:
    """
    放した数だけ, 言語モデルに書かせるようにする関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        属性の差し替え

    Returns
    ----------
    gate: threading.Semaphore
        1 つ放すと 1 件を書く
    """
    gate = threading.Semaphore(0)
    write_text = language_module.write_text

    def wait_and_write(*given: Any) -> Any:
        assert gate.acquire(timeout=LONGEST)
        return write_text(*given)

    monkeypatch.setattr(language_module, "write_text", wait_and_write)

    return gate


def until(read: Callable[[], Any], fits: Callable[[Any], bool]) -> Any:
    """
    読んだ値が条件に合うまで待つ関数

    Parameters
    ----------
    read: Callable[[], Any]
        値を読む関数
    fits: Callable[[Any], bool]
        条件に合うかを返す関数

    Returns
    ----------
    value: Any
        条件に合った値
    """
    limit = time.monotonic() + LONGEST
    while not fits(value := read()):
        assert time.monotonic() < limit, value
        time.sleep(0.02)

    return value


def asks(tmp_path: Path) -> dict[str, str]:
    """
    問い合わせを並べたファイルを書いて, 渡す依頼を返す関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    body: dict[str, str]
        依頼
    """
    path = tmp_path / "asks.csv"
    lines = ["question", *(f'"{text}"' for text in TEXTS)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"source": str(path)}


@pytest.mark.parametrize("deleted", [False, True])
def test_stop_keeps_written(
    deleted: bool, client: TestClient,  # noqa: F811
    model: Path, tmp_path: Path,  # noqa: F811
    gate: threading.Semaphore
) -> None:
    """
    裏で書かせている間は進みが分かり, 止めるか推論パッケージを消すと, 書けた分が
    渡した件の数と一緒に結果に残ることを確かめる関数

    Parameters
    ----------
    deleted: bool
        止める代わりに, 推論パッケージを消すか
    client: TestClient
        クライアント
    model: Path
        言語モデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    gate: threading.Semaphore
        1 つ放すと 1 件を書く

    Returns
    ----------
    None
    """
    bundle = register(client, model)["id"]
    place = f"/api/bundles/{bundle}/writing"
    assert client.get(place).json() is None
    body = asks(tmp_path)
    reply = client.post(place, json=body)
    assert reply.status_code == 202, reply.text
    assert reply.json()["running"] and reply.json()["source"] == body["source"]

    # 空の 1 件を除いた 4 件を書く. 1 件を書き終えると, 残りの秒が分かる
    def read() -> Any:
        return client.get(place).json()

    view = until(read, lambda view: view["total"] is not None)
    assert (view["count"], view["total"], view["left"]) == (0, 4, None)
    gate.release()
    view = until(read, lambda view: view["count"] == 1)
    assert view["left"] is not None

    # 書かせている間は, 新しく始められない
    again = client.post(place, json=body)
    assert again.status_code == 409
    assert "に書かせている途中です。" in again.json()["detail"]
    assert client.delete(place).status_code == 409
    assert is_busy()

    # 書いている 1 件が終わったら止まる
    if deleted:
        assert client.delete(f"/api/bundles/{bundle}").status_code == 204
    else:
        assert client.post(f"{place}/stop").json()["stopping"]
    gate.release()
    results = until(lambda: client.get("/api/results").json(), bool)
    result = client.get(f"/api/results/{results[0]['id']}").json()
    summary = result["summary"]
    assert (summary["rows"], summary["predicted"]) == (5, 2)
    assert result["written"]["stopped"] == 2
    assert result["brief"]["headline"] == "5 件のうち 2 件に返事を書いた"
    assert "2 件は「途中で止めたので、書いていません」" in (
        result["brief"]["headline_note"]
    )
    if deleted:
        return

    # 終わった知らせは, 閉じるまで残る
    view = until(read, lambda view: not view["running"])
    assert (view["result"], view["error"]) == (result["id"], None)
    assert client.delete(place).status_code == 204
    assert client.get(place).json() is None


def test_other_prediction_goes_first(
    client: TestClient,  # noqa: F811
    model: Path, tmp_path: Path,  # noqa: F811
    gate: threading.Semaphore
) -> None:
    """
    裏で書かせている間に別の文を渡すと, 次の件より先に返事が返ることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    model: Path
        言語モデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    gate: threading.Semaphore
        1 つ放すと 1 件を書く

    Returns
    ----------
    None
    """
    bundle = register(client, model)["id"]
    place = f"/api/bundles/{bundle}/writing"

    def read() -> Any:
        return client.get(place).json()

    client.post(place, json=asks(tmp_path))
    until(read, lambda view: view["total"] is not None)

    replies = []
    other = threading.Thread(target=lambda: replies.append(client.post(
        f"/api/bundles/{bundle}/predict", json={"texts": ["is it good"]}
    )))
    other.start()
    until(lambda: len(PREDICT_LOCK.turns), lambda count: count == 2)
    gate.release(2)
    other.join(LONGEST)
    assert replies and replies[0].status_code == 201
    assert read()["count"] == 1

    # 残りは, その後に書き終わる
    gate.release(3)
    view = until(read, lambda view: not view["running"])
    result = client.get(f"/api/results/{view['result']}").json()
    assert result["summary"]["predicted"] == 4
    assert result["written"]["stopped"] is None
    assert result["brief"]["headline"] == "4 件に返事を書いた"


def test_stop_before_first(
    client: TestClient,  # noqa: F811
    model: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    1 件も書かないうちに止めると, 空の結果を残さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    model: Path
        言語モデルの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = register(client, model)["id"]
    place = f"/api/bundles/{bundle}/writing"
    with PREDICT_LOCK:
        client.post(place, json=asks(tmp_path))
        client.post(f"{place}/stop")
    until(lambda: client.get(place).json(), lambda view: view is None)
    assert client.get("/api/results").json() == []


@pytest.mark.parametrize("body, status, reason", [
    ({"texts": ["is it good"]}, 400, "ファイルを渡すときだけです。"),
    ({"source": "/no/such/asks.csv"}, 202, "asks.csv がありません。"),
])
def test_told_reasons(
    body: dict[str, Any], status: int, reason: str,
    client: TestClient,  # noqa: F811
    model: Path  # noqa: F811
) -> None:
    """
    始められない理由と, 始めた後に書けなかった理由を伝えることを確かめる関数

    Parameters
    ----------
    body: dict[str, Any]
        依頼
    status: int
        返る番号
    reason: str
        伝える理由の一部
    client: TestClient
        クライアント
    model: Path
        言語モデルの推論パッケージ

    Returns
    ----------
    None
    """
    bundle = register(client, model)["id"]
    place = f"/api/bundles/{bundle}/writing"
    reply = client.post(place, json=body)
    assert reply.status_code == status
    told = reply.json()["detail"] if status == 400 else until(
        lambda: client.get(place).json(), lambda view: not view["running"]
    )["error"]
    assert reason in told
    assert not is_busy()


def test_lock_keeps_order() -> None:
    """
    放してすぐ取り直しても, 待っている処理が先に鍵を取り, 待たない取り方では断られ
    ることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    lock, order = FairLock(), []

    def wait_and_note() -> None:
        with lock:
            order.append("待っていた処理")

    lock.acquire()
    other = threading.Thread(target=wait_and_note)
    other.start()
    until(lambda: len(lock.turns), lambda count: count == 2)
    assert not lock.acquire(blocking=False)
    assert not lock.acquire(timeout=0.01)
    lock.release()
    with lock:
        order.append("取り直した処理")
    other.join(LONGEST)
    assert order == ["待っていた処理", "取り直した処理"]
    assert not lock.locked()
    assert lock.acquire(blocking=False)


def test_give_way_returns_to_gpu() -> None:
    """
    ほかの推論を通した後に, モデルを計算するデバイスへ移し直すことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    moved: list[str] = []
    bundle: Any = SimpleNamespace(
        model=lambda: SimpleNamespace(to=moved.append)
    )
    with PREDICT_LOCK:
        give_way(bundle, "mps")
        assert PREDICT_LOCK.locked()
    assert moved == ["mps"]


def test_start_is_not_counted(
    client: TestClient,  # noqa: F811
    model: Path, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    先頭の数件を試したときの 1 件の秒に, 書き始める前の準備を入れないことを確かめ
    る関数. 入れると, 全ての件にかかる時間を長く見積もる

    Parameters
    ----------
    client: TestClient
        クライアント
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
    writing_model = language_module.writing_model

    def prepare(network: Any) -> Any:
        time.sleep(1.0)
        return writing_model(network)

    monkeypatch.setattr(language_module, "writing_model", prepare)
    bundle = register(client, model)["id"]
    reply = client.post(f"/api/bundles/{bundle}/predict", json={
        **asks(tmp_path), "first": 1,
    })
    assert reply.status_code == 201, reply.text
    result = client.get(f"/api/results/{reply.json()['id']}").json()
    assert 0 < result["written"]["seconds"] < 1.0


def test_waiting_is_not_counted() -> None:
    """
    ほかの推論を待った時間を 1 件の秒に入れず, CPU で書き直すと数え直すことを確か
    める関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    job = Writing("asks.csv")
    assert job.told(0, 2, lambda: time.sleep(0.2))
    assert job.told(1, 2, lambda: time.sleep(0.2))
    assert job.told(2, 2, lambda: time.sleep(0.2))
    assert job.spent < 0.2
    assert job.view()["left"] == 0

    # GPU で書けなければ, 初めから書き直す
    assert job.told(0, 2, lambda: None)
    assert (job.count, job.view()["left"]) == (0, None)
    job.stopping = True
    with pytest.raises(NothingWritten):
        job.told(0, 2, lambda: None)
    assert not job.told(1, 2, lambda: None)
    assert not [job for job in WRITINGS.values() if job.running]
