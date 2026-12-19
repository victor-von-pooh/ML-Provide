import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import pytest
from fastapi.testclient import TestClient

from ml_provide import finder
from ml_provide.app import create_app

TOKEN = "test-token"


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    """
    手元でない相手から呼ぶユーザーを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    client: TestClient
        トークン付きの, 手元でない相手からのユーザー
    """
    # TestClient の既定の相手 (testclient) はアドレスでないので手元でない
    app = create_app(data_dir=tmp_path / "home", token=TOKEN,
                     allowed_hosts=["testserver"])
    client = TestClient(app, headers={"x-provide-token": TOKEN})

    return client


class FakeProcess:
    """
    osascript の代わりの子プロセス (止めるまで待つこともできる)
    """

    def __init__(self, code: int = 0, out: str = "", err: str = "",
                 wait: bool = False, timeout: bool = False) -> None:
        self.returncode: Optional[int] = None
        self.result = (code, out, err)
        self.timeout = timeout
        self.killed = threading.Event()
        if not wait:
            self.killed.set()

    def communicate(
        self, *, timeout: Optional[float] = None
    ) -> tuple[str, str]:
        if self.timeout and timeout is not None:
            self.timeout = False
            raise subprocess.TimeoutExpired("osascript", timeout)
        self.killed.wait(5)
        if self.returncode is None:
            self.returncode = self.result[0]
        return self.result[1], self.result[2]

    def poll(self) -> Optional[int]:
        return self.returncode

    def kill(self) -> None:
        self.returncode = -9
        self.killed.set()


@pytest.fixture
def local_client(tmp_path: Path) -> TestClient:
    """
    手元の画面 (127.0.0.1) から呼ぶユーザーを作る関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    client: TestClient
        トークン付きの, 127.0.0.1 からのユーザー
    """
    # 接続の相手を 127.0.0.1 にする
    app = create_app(data_dir=tmp_path / "home", token=TOKEN,
                     allowed_hosts=["testserver"])
    client = TestClient(app, headers={"x-provide-token": TOKEN},
                        client=("127.0.0.1", 50000))

    return client


def test_finder(
    client: TestClient, local_client: TestClient,
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """
    Finder のダイアログの経路が次の場合を扱うことを確かめる関数
    (osascript は差し替える). 使えるか, 手元の画面だけか, 選んだ場所,
    選ばずに閉じた, 失敗, 時間切れ, 開いている途中, 別の Origin

    Parameters
    ----------
    client: TestClient
        手元でないユーザー
    local_client: TestClient
        手元の画面のユーザー
    monkeypatch: pytest.MonkeyPatch
        使えるかと osascript の差し替え
    caplog: pytest.LogCaptureFixture
        開けなかった理由の記録

    Returns
    ----------
    None
    """
    # 使えない環境では available が偽で, 開くと 501
    monkeypatch.setattr(finder, "available", lambda: False)
    assert local_client.get("/api/finder").json() == {"available": False}
    assert local_client.post("/api/finder",
                             json={"kind": "file"}).status_code == 501

    # 使える環境でも, 手元の画面からでなければ使えない
    monkeypatch.setattr(finder, "available", lambda: True)
    assert client.get("/api/finder").json() == {"available": False}
    assert client.post("/api/finder",
                       json={"kind": "file"}).status_code == 501
    assert local_client.get("/api/finder").json() == {"available": True}

    # 種類ごとの命令で開き, 改行とフォルダの末尾の / だけを外す
    calls: list[list[str]] = []
    made: list[FakeProcess] = []
    plan: dict[str, Any] = {"out": "/Users/someone/data/\n"}

    def fake(lines: list[str]) -> FakeProcess:
        calls.append(lines)
        process = FakeProcess(
            plan.get("code", 0), plan.get("out", ""), plan.get("err", ""),
            wait=plan.get("wait", False), timeout=plan.get("timeout", False))
        made.append(process)
        return process

    monkeypatch.setattr(finder, "start_script", fake)
    folder = local_client.post("/api/finder", json={"kind": "folder"})
    assert folder.json() == {"path": "/Users/someone/data"}
    assert calls[-1][0] == "activate" and "choose folder" in calls[-1][1]
    plan["out"] = "/Users/someone/a.csv \n"
    assert local_client.post("/api/finder", json={"kind": "file"}).json() == {
        "path": "/Users/someone/a.csv "}
    assert "choose file" in calls[-1][1]

    # 選ばずに閉じたら null, 他の失敗は 400 (osascript の文はログだけ),
    # 時間切れは子プロセスを止めて 504
    plan.update(code=1, out="", err="execution error: User canceled. (-128)")
    assert local_client.post("/api/finder", json={"kind": "file"}).json() == {
        "path": None}
    plan["err"] = "execution error: 内部の文 (-1700)"
    failed = local_client.post("/api/finder", json={"kind": "file"})
    assert failed.status_code == 400
    assert failed.json()["detail"] == finder.FAILED
    assert "内部の文" in caplog.text
    plan["timeout"] = True
    assert local_client.post("/api/finder",
                             json={"kind": "file"}).status_code == 504
    assert made[-1].returncode == -9 and not finder.CURRENT

    # 開いているダイアログは DELETE で止め, 待っている POST は null を返す.
    # 開いている途中の 2 つ目は 409
    plan.update(timeout=False, code=0, out="/x\n", wait=True)
    with ThreadPoolExecutor(1) as pool:
        waiting = pool.submit(local_client.post, "/api/finder",
                              json={"kind": "file"})
        for _ in range(500):
            if finder.CURRENT:
                break
            threading.Event().wait(0.01)
        assert finder.CURRENT
        assert local_client.post("/api/finder",
                                 json={"kind": "file"}).status_code == 409
        assert local_client.delete("/api/finder").json() == {"stopped": True}
        assert waiting.result(5).json() == {"path": None}
    assert local_client.delete("/api/finder").json() == {"stopped": False}

    # 知らない種類は 422. 別の Origin からは開けない
    assert local_client.post("/api/finder",
                             json={"kind": "app"}).status_code == 422
    count = len(calls)
    refused = local_client.post("/api/finder", json={"kind": "file"},
                                headers={"origin": "http://evil.example"})
    assert refused.status_code == 403 and len(calls) == count


def test_finder_local_hosts(
    tmp_path: Path, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    手元の確認がループバックのアドレス (IPv4-mapped も) だけを手元とし,
    手元でない相手には DELETE も断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        手元でないユーザー
    monkeypatch: pytest.MonkeyPatch
        使えるかの差し替え

    Returns
    ----------
    None
    """
    # アドレスの形ごと
    for host in ("127.0.0.1", "127.0.0.2", "::1", "::ffff:127.0.0.1"):
        assert finder.is_local(host), host
    for host in ("10.0.0.1", "::ffff:10.0.0.1", "fe80::1", "testclient",
                 "", None):
        assert not finder.is_local(host), host

    # IPv4-mapped の手元からは使え, 手元でなければ DELETE も 501
    monkeypatch.setattr(finder, "available", lambda: True)
    app = create_app(data_dir=tmp_path / "home", token=TOKEN,
                     allowed_hosts=["testserver"])
    mapped = TestClient(app, headers={"x-provide-token": TOKEN},
                        client=("::ffff:127.0.0.1", 50000))
    assert mapped.get("/api/finder").json() == {"available": True}
    assert mapped.delete("/api/finder").json() == {"stopped": False}
    assert client.delete("/api/finder").status_code == 501


def test_finder_stop_while_starting(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    子プロセスを始めてから記録するまでの間に来た止める通知でも, 開いた
    直後に止めて None を返すことを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        osascript の差し替え

    Returns
    ----------
    None
    """
    # 始めている途中 (鍵の中) に別のスレッドが止めに来る
    stops: list[bool] = []
    made: list[FakeProcess] = []
    stopper: list[threading.Thread] = []

    def fake(lines: list[str]) -> FakeProcess:
        process = FakeProcess(0, "/x\n", "", wait=True)
        made.append(process)
        thread = threading.Thread(target=lambda: stops.append(finder.stop()))
        thread.start()
        stopper.append(thread)
        # 止める側が鍵を待つ所まで進む時間
        threading.Event().wait(0.05)
        return process

    monkeypatch.setattr(finder, "start_script", fake)
    assert finder.choose("file") is None
    stopper[0].join(5)
    assert stops == [True] and made[0].returncode == -9
    assert not finder.CURRENT and not finder.STOPPED


def test_finder_stopped_on_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    単独の起動のサーバーが終わるときに, 開いたままのダイアログを止めることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        止める関数の差し替え

    Returns
    ----------
    None
    """
    # lifespan の終わりで 1 回呼ぶ
    stops: list[bool] = []
    monkeypatch.setattr(finder, "stop", lambda: stops.append(True) or True)
    app = create_app(data_dir=tmp_path, token=TOKEN,
                     allowed_hosts=["testserver"])
    with TestClient(app):
        assert stops == []
    assert stops == [True]
