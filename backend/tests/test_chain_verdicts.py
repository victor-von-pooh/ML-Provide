import os
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_chains import PROBLEM_ID, chained_problem, create_part
from verdict_helpers import BAD_ROW, write_evaluation

from ml_provide import api, result_verdicts
from ml_provide.app import create_api
from ml_provide.store import Store
from ml_provide.verdict_names import REASON_HEADINGS

# 古い決め方で書いたことにする判定のコピー
STALE = {
    "level": "good", "verdict": "reliable", "label": "当てになる",
    "heading": REASON_HEADINGS["good"], "reason": "当てになる。古い理由です。",
    "written_at": "2026-01-01T00:00:00+09:00",
}


def read_yaml(place: Path) -> dict[str, Any]:
    """
    結果の result.yaml を読む関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ

    Returns
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    """
    meta: dict[str, Any] = yaml.safe_load(
        (place / "result.yaml").read_text(encoding="utf-8")
    )

    return meta


def write_yaml(place: Path, meta: dict[str, Any]) -> None:
    """
    結果の result.yaml を書く関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    None
    """
    (place / "result.yaml").write_text(
        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )


def without_copy(meta: dict[str, Any]) -> dict[str, Any]:
    """
    中身から判定のコピーを除く関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    rest: dict[str, Any]
        chain_verdict を除いた中身
    """
    rest = {k: v for k, v in meta.items() if k != "chain_verdict"}

    return rest


def chain_result(
    client: TestClient, pathfinder: Path, root: Path  # noqa: F811
) -> tuple[Path, dict[str, Any], dict[str, Any]]:
    """
    段をつないだ結果を 1 つ作る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder: Path
        ML-Pathfinder の保存場所
    root: Path
        一時ディレクトリ

    Returns
    ----------
    place: Path
        結果のディレクトリ
    view: dict[str, Any]
        推論の応答
    places: dict[str, Any]
        chained_problem の場所
    """
    # 段ごとの実験の出力先に推論パッケージを置いて自動で登録する (元の
    # 実験をたどれるように)
    places = chained_problem(pathfinder, root / "projects")
    for key in ("weather", "umbrella"):
        made = create_part(client, f"{key} の元", places[key])
        entry = client.get(f"/api/bundles/{made}").json()
        shutil.copytree(entry["path"], places[key]["run"] / "inference")
        assert client.delete(f"/api/bundles/{made}").status_code in (
            200, 204
        )
    body = client.post(f"/api/problems/{PROBLEM_ID}/bundle").json()
    assert body["created"] is True and body["chained"] is True
    parts = client.get(f"/api/chains/{PROBLEM_ID}").json()["parts"]
    source = root / "new.csv"
    pd.read_csv(places["csv"]).head(8).to_csv(source, index=False)
    response = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": {part["id"]: part["selected"] for part in parts},
        "source": str(source),
    })
    assert response.status_code == 201, response.text
    view = response.json()
    place = root / "home" / "results" / view["id"]

    return place, view, places


def test_copy_kept_on_read(
    client: TestClient, pathfinder_home: Path, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    結果の画面と一覧で読むたびに決め直した判定がコピーと違えば,
    chain_verdict だけを書き直し, 同じなら書かないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    place, view, places = chain_result(client, pathfinder_home, tmp_path)
    url = f"/api/results/{view['id']}"

    # 推論したときのコピーは画面の判定と同じで, 書いた時刻を持つ
    first = read_yaml(place)["chain_verdict"]
    assert first["level"] == view["brief"]["level"]
    assert first["reason"] == view["brief"]["reason"]
    written = datetime.fromisoformat(first["written_at"])
    assert written.tzinfo is not None

    # 判定が同じ間は, 画面と一覧で読んでも書かない (ファイルの時刻も
    # そのまま)
    stamp = (place / "result.yaml").stat().st_mtime_ns
    assert client.get(url).status_code == 200
    assert client.get("/api/results").status_code == 200
    assert (place / "result.yaml").stat().st_mtime_ns == stamp
    assert read_yaml(place)["chain_verdict"] == first

    # 推論の後に元の実験の評価が赤に変わると, 結果の画面で読んだときに
    # コピーを今の判定に書き直す. 他の値と並びには触れない
    before = read_yaml(place)
    write_evaluation(places["umbrella"]["run"], "trivial_test", [BAD_ROW])
    detail = client.get(url).json()
    assert detail["brief"]["level"] == "bad"
    assert "chain_verdict" not in detail
    after = read_yaml(place)
    assert without_copy(after) == without_copy(before)
    assert list(after) == list(before)
    copied = after["chain_verdict"]
    assert copied["level"] == "bad" and copied["verdict"] == "unreliable"
    assert copied["label"] == "当てにならない"
    assert copied["heading"] == REASON_HEADINGS["bad"]
    assert copied["reason"] == detail["brief"]["reason"]
    assert datetime.fromisoformat(copied["written_at"]) >= written

    # 一覧で読んでも同じように書き直す (古い決め方のコピーと, コピーの無い
    # 前の結果)
    for stale in (STALE, None):
        meta = without_copy(after)
        if stale is not None:
            meta["chain_verdict"] = stale
        write_yaml(place, meta)
        listed = client.get(f"/api/results?problem={PROBLEM_ID}").json()
        assert [item["brief"] for item in listed] == [detail["brief"]]
        renewed = read_yaml(place)
        assert without_copy(renewed) == without_copy(after)
        assert {
            k: v for k, v in renewed["chain_verdict"].items()
            if k != "written_at"
        } == {k: v for k, v in copied.items() if k != "written_at"}

    # 要約を決められなくなった結果では, コピーを消す
    monkeypatch.setattr(api, "chain_verdict", lambda *_: None)
    assert client.get(url).status_code == 200
    assert read_yaml(place) == without_copy(after)

    # 書き直せなくても, 画面の応答は返す
    monkeypatch.undo()

    def refuse(*_: Any) -> None:
        raise OSError("書けません")

    monkeypatch.setattr(api, "write_meta", refuse)
    response = client.get(url)
    assert response.status_code == 200, response.text
    assert response.json()["brief"] == detail["brief"]


def test_copy_kept_after_start(
    client: TestClient, pathfinder_home: Path, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    起動の後に裏で全ての段をつないだ結果の判定を決め直し, 違う結果だけ
    書き直すことを確かめる関数. 起動を待たせず, 失敗した結果と推論が
    書いている途中の結果は飛ばして, 他の結果を続ける

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    # 同じ結果を写して, 古いコピーの結果をいくつも作る (1 つは今の判定の
    # まま, 1 つは決め直しに失敗する結果, 1 つは推論が書いている途中)
    place, view, _ = chain_result(client, pathfinder_home, tmp_path)
    results = place.parent
    current = read_yaml(place)["chain_verdict"]
    stale_ids = [f"{view['id']}-{n:02d}" for n in range(30)]
    for result_id in [*stale_ids, "broken", "writing"]:
        shutil.copytree(place, results / result_id)
        meta = read_yaml(results / result_id)
        meta["chain_verdict"] = STALE
        if result_id == "broken":
            meta["title"] = "決め直せない結果"
        write_yaml(results / result_id, meta)
    stamps = {
        name: (results / name / "result.yaml").stat().st_mtime_ns
        for name in (view["id"], "broken", "writing")
    }
    keep = api.current_chain_verdict

    def failing(meta: dict[str, Any], *args: Any) -> Any:
        if meta.get("title") == "決め直せない結果":
            raise RuntimeError("決め直せません")
        return keep(meta, *args)

    monkeypatch.setattr(api, "current_chain_verdict", failing)
    api.WRITING.add(results / "writing")
    try:
        app = create_api(tmp_path / "home")
        thread = app.state.chain_verdicts
        assert isinstance(thread, threading.Thread) and thread.daemon
        thread.join(timeout=60)
        assert not thread.is_alive()
    finally:
        api.WRITING.discard(results / "writing")

    # 古いコピーは今の判定に書き直し, 他の値には触れない
    for result_id in stale_ids:
        meta = read_yaml(results / result_id)
        copied = meta["chain_verdict"]
        assert {k: v for k, v in copied.items() if k != "written_at"} == {
            k: v for k, v in current.items() if k != "written_at"
        }
        assert datetime.fromisoformat(
            copied["written_at"]
        ) > datetime.fromisoformat(STALE["written_at"])
        assert without_copy(meta) == without_copy(read_yaml(place))
    # 今の判定のままの結果, 失敗した結果, 書いている途中の結果は書かない
    for name, stamp in stamps.items():
        assert (results / name / "result.yaml").stat().st_mtime_ns == stamp
    assert read_yaml(results / "broken")["chain_verdict"] == STALE
    assert read_yaml(results / "writing")["chain_verdict"] == STALE


def test_start_does_not_wait(
    client: TestClient, pathfinder_home: Path, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    決め直しが終わらない間も, 起動が終わり, 画面に応答することを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    place, view, _ = chain_result(client, pathfinder_home, tmp_path)
    meta = read_yaml(place)
    meta["chain_verdict"] = STALE
    write_yaml(place, meta)
    started, release = threading.Event(), threading.Event()
    keep = api.current_chain_verdict

    def slow(*args: Any) -> Any:
        started.set()
        release.wait(timeout=60)
        return keep(*args)

    monkeypatch.setattr(api, "current_chain_verdict", slow)
    try:
        app = create_api(tmp_path / "home")
        assert started.wait(timeout=30)
        thread = app.state.chain_verdicts
        assert thread.is_alive()
        # 決め直しの途中でも, 推論パッケージの一覧には応答する
        other = TestClient(app)
        response = other.get("/bundles")
        assert response.status_code == 200, response.text
    finally:
        release.set()
    thread.join(timeout=60)
    assert read_yaml(place)["chain_verdict"]["reason"] == (
        view["brief"]["reason"]
    )


def test_keep_skips_writing(tmp_path: Path) -> None:
    """
    推論が書いている途中の結果と, 段をつないでいない結果は, 読まずに
    飛ばすことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    store = Store(tmp_path / "home")
    place = store.results_dir / "20260101-000000-abcdef"
    with api.writing(place) as hidden:
        # (書きかけで途中までの result.yaml. 名前で頼まれても, 全てを見て回っ
        # ても読まない)
        hidden.mkdir(parents=True)
        (hidden / "result.yaml").write_text(
            "chain:\n  problem_id: ab", "utf-8"
        )
        assert api.keep_chain_verdict(place, store) is False
        assert api.keep_chain_verdicts(store) == 0
    assert (place / "result.yaml").read_text("utf-8") == (
        "chain:\n  problem_id: ab"
    )
    write_yaml(place, {"format_version": 1, "chain": None})
    assert api.keep_chain_verdict(place, store) is False
    assert api.keep_chain_verdicts(store) == 0


def test_written_at_follows_evaluation(
    client: TestClient, pathfinder_home: Path, tmp_path: Path  # noqa: F811
) -> None:
    """
    判定が同じでも元の実験の評価のファイルが written_at より新しければ
    written_at だけを進め, 評価が古ければ書かないことを確かめる関数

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
    place, view, places = chain_result(client, pathfinder_home, tmp_path)
    url = f"/api/results/{view['id']}"
    evaluation = write_evaluation(
        places["umbrella"]["run"], "trivial_test", [BAD_ROW]
    )
    assert client.get(url).json()["brief"]["level"] == "bad"
    # (1 時間前に確かめたコピーにする. 評価のファイルの時刻を今より前で
    # 動かすため)
    first = read_yaml(place)
    earlier = datetime.now().astimezone().timestamp() - 3600
    first["chain_verdict"]["written_at"] = datetime.fromtimestamp(
        earlier
    ).astimezone().isoformat()
    write_yaml(place, first)
    written = earlier

    # 評価のファイルが written_at より古ければ, 判定が同じなので書かない
    os.utime(evaluation, (written - 60, written - 60))
    stamp = (place / "result.yaml").stat().st_mtime_ns
    assert client.get(url).status_code == 200
    assert client.get("/api/results").status_code == 200
    assert api.keep_chain_verdicts(Store(tmp_path / "home")) == 0
    assert (place / "result.yaml").stat().st_mtime_ns == stamp
    assert read_yaml(place) == first

    # 判定が同じでも評価のファイルの方が新しければ, written_at だけを進める
    # (結果の画面で読んだとき)
    os.utime(evaluation, (written + 1, written + 1))
    assert client.get(url).json()["brief"]["level"] == "bad"
    second = read_yaml(place)
    assert without_copy(second) == without_copy(first)
    assert {
        k: v for k, v in second["chain_verdict"].items() if k != "written_at"
    } == {
        k: v for k, v in first["chain_verdict"].items() if k != "written_at"
    }
    renewed = datetime.fromisoformat(
        second["chain_verdict"]["written_at"]
    ).timestamp()
    assert renewed > written
    # (進めた後は評価の方が古いので, もう書かない)
    assert api.keep_chain_verdicts(Store(tmp_path / "home")) == 0

    # 起動の後の決め直しでも同じ (評価のファイルの方が新しい結果だけ)
    write_yaml(place, first)
    assert api.keep_chain_verdicts(Store(tmp_path / "home")) == 1
    third = read_yaml(place)
    assert without_copy(third) == without_copy(first)
    assert datetime.fromisoformat(
        third["chain_verdict"]["written_at"]
    ).timestamp() > written + 1

    # 時刻の無いコピーは, 確かめた時刻が分からないので時刻を入れる
    meta = read_yaml(place)
    meta["chain_verdict"].pop("written_at")
    write_yaml(place, meta)
    assert client.get(url).status_code == 200
    assert "written_at" in read_yaml(place)["chain_verdict"]


def test_written_at_before_deciding(
    client: TestClient, pathfinder_home: Path, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    written_at を判定を決め始める前の時刻にすることを確かめる関数. 鍵の
    中で読み直して決め直すときは, その決め直しを始める前の時刻にする

    Parameters
    ----------
    client: TestClient
        クライアント
    pathfinder_home: Path
        ML-Pathfinder の保存場所
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    place, _, _ = chain_result(client, pathfinder_home, tmp_path)
    store = Store(tmp_path / "home")
    keep = api.current_chain_verdict
    entered: list[datetime] = []

    def recorded(*args: Any) -> Any:
        entered.append(datetime.now().astimezone())
        return keep(*args)

    def written() -> datetime:
        return datetime.fromisoformat(
            read_yaml(place)["chain_verdict"]["written_at"]
        )

    monkeypatch.setattr(api, "current_chain_verdict", recorded)

    # 結果を書き換える場面 (結論の決め方の出し直し) でも, 決め始める前
    concluded = client.post(
        f"/api/results/{place.name}/conclude", json={"rules": {}}
    )
    assert concluded.status_code == 200, concluded.text
    assert entered and written() <= entered[-1]

    # 鍵の外で決めた判定がコピーと違い, 鍵の中で読み直した中身も違えば,
    # 読み直した中身で決め直し, その決め直しを始める前の時刻にする
    # (鍵を待つ間に名前を付けたことにする)
    current = {**read_yaml(place), "chain_verdict": STALE}
    write_yaml(place, {**current, "title": "名前"})
    entered.clear()
    assert api.keep_chain_verdict(place, store, current) is True
    assert len(entered) == 2
    assert entered[0] < written() <= entered[1]
    assert without_copy(read_yaml(place)) == {
        **without_copy(current), "title": "名前"
    }


def test_evaluation_time_skips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    元の実験の評価のファイルの時刻から, 名前が . で始まるファイル,
    ディレクトリ, リンクを除き, evaluations/ が無いかリンクなら比べない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        関数の差し替え

    Returns
    ----------
    None
    """
    run = tmp_path / "run"
    monkeypatch.setattr(result_verdicts, "traced_run", lambda *_: run)
    meta: dict[str, Any] = {}

    # evaluations/ が無ければ比べない
    run.mkdir()
    assert result_verdicts.evaluation_time(meta, None) is None
    folder = run / "evaluations"
    folder.mkdir()
    assert result_verdicts.evaluation_time(meta, None) is None

    # 比べるのは普通の .json だけ (他は更新時刻が新しくても見ない)
    plain = folder / "trivial_test.json"
    plain.write_text("{}", "utf-8")
    os.utime(plain, (1000, 1000))
    other = folder / "notes.txt"
    other.write_text("", "utf-8")
    hidden = folder / ".trivial_test.json"
    hidden.write_text("{}", "utf-8")
    inner = folder / "inner.json"
    inner.mkdir()
    target = tmp_path / "elsewhere.json"
    target.write_text("{}", "utf-8")
    link = folder / "link.json"
    link.symlink_to(target)
    for path in (other, hidden, inner, target):
        os.utime(path, (5000, 5000))
    os.utime(link, (5000, 5000), follow_symlinks=False)
    assert result_verdicts.evaluation_time(meta, None) == 1000

    # 普通の .json がリンクを指されていても, そのファイル自身の時刻
    os.utime(plain, (2000, 2000))
    assert result_verdicts.evaluation_time(meta, None) == 2000

    # evaluations/ 自体がリンクなら比べない
    shutil.move(str(folder), str(tmp_path / "real"))
    folder.symlink_to(tmp_path / "real")
    assert result_verdicts.evaluation_time(meta, None) is None

    # 元の実験をたどれなければ比べない
    monkeypatch.setattr(result_verdicts, "traced_run", lambda *_: None)
    assert result_verdicts.evaluation_time(meta, None) is None
