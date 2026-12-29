import csv
import hashlib
import io
import json
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml_provide import policy_results
from ml_provide.api import PREDICT_LOCK
from ml_provide.app import create_app

# テストで使うトークン
TOKEN = "test-token"

# ML-Inference のテストの方策パッケージ (ML-Found で書き出したもの) と期待の結果
POLICIES = (
    Path(__file__).resolve().parents[2] / "ML-Inference" / "tests" / "policies"
)
EXPECTED = json.loads((POLICIES / "expected.json").read_text(encoding="utf-8"))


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


def copy_policy(name: str, tmp_path: Path) -> Path:
    """
    テストの方策パッケージを一時ディレクトリにコピーする関数

    Parameters
    ----------
    name: str
        方策パッケージの名前 (cartpole か box)
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    directory: Path
        コピーした方策パッケージのディレクトリ
    """
    directory = tmp_path / name
    shutil.copytree(POLICIES / name, directory)

    return directory


def decode(item: dict) -> Any:
    """
    期待の結果のファイルの観測と行動を元の値に戻す関数

    Parameters
    ----------
    item: Any
        array (数の並び. 有限でない値は文字) か raw (そのまま) か, 行動の
        数の並び

    Returns
    ----------
    value: Any
        元の値 (数の並びは形の付いた入れ子のリスト)
    """
    # 有限でない値の文字を数に戻して形を付ける
    if item.get("kind") == "raw":
        value = item["value"]
        return value
    values = np.array([float(number) for number in item["values"]])
    value = values.reshape(item["shape"]).tolist()

    return value


def register(client: TestClient, directory: Path) -> dict[str, Any]:
    """
    方策パッケージを登録する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    directory: Path
        方策パッケージのディレクトリ

    Returns
    ----------
    view: dict[str, Any]
        登録と中身
    """
    response = client.post("/api/policies", json={"path": str(directory)})
    assert response.status_code == 201, response.text
    view: dict[str, Any] = response.json()

    return view


@pytest.mark.parametrize("name", ["cartpole", "box"])
def test_act_matches_ml_inference(
    client: TestClient, tmp_path: Path, name: str
) -> None:
    """
    登録した方策パッケージで, 観測から ML-Inference と同じ行動と守りの結果を
    返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    name: str
        方策パッケージの名前

    Returns
    ----------
    None
    """
    view = register(client, copy_policy(name, tmp_path))
    assert view["ok"] and view["spec"]["kind"] == "policy"
    for case in EXPECTED[name]:
        # 有限でない観測 (NaN, Infinity) もそのまま送る
        observation = decode(case["observation"])
        response = client.post(
            f"/api/policies/{view['id']}/act",
            content=json.dumps({"observation": observation}),
            headers={"content-type": "application/json"}
        )
        assert response.status_code == 200, response.text
        result = response.json()
        expected = case["result"]
        assert result["status"] == expected["status"]
        assert [r.removesuffix("。") for r in result["reasons"]] == [
            r.removesuffix("。") for r in expected["reasons"]
        ]
        action = expected["action"]
        if isinstance(action, dict):
            assert np.allclose(
                result["action"], decode(action), atol=1e-5
            )
        else:
            assert result["action"] == action


def test_list_detail_and_delete(client: TestClient, tmp_path: Path) -> None:
    """
    一覧, 中身 (読まなかった重み), 二重の登録, 消すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    directory = copy_policy("box", tmp_path)
    view = register(client, directory)
    assert view["unused_keys"] == ["log_std", "value.bias", "value.weight"]
    listed = client.get("/api/policies").json()
    assert [item["id"] for item in listed] == [view["id"]]
    assert listed[0]["spec"]["action_space"]["type"] == "box"
    detail = client.get(f"/api/policies/{view['id']}").json()
    assert detail["spec"]["guards"]["fallback"]["kind"] == "action"

    # 同じ場所の二重の登録は断り, 消しても方策パッケージのファイルは残す
    again = client.post("/api/policies", json={"path": str(directory)})
    assert again.status_code == 400
    assert client.delete(f"/api/policies/{view['id']}").status_code == 204
    assert client.get("/api/policies").json() == []
    assert (directory / "policy.json").is_file()
    gone = client.get(f"/api/policies/{view['id']}")
    assert gone.status_code == 404
    assert gone.json()["detail"] == f"方策パッケージ {view['id']} が見つかりません。"


def test_rejects_unreadable_policy(
    client: TestClient, tmp_path: Path
) -> None:
    """
    読めない方策パッケージを登録せず, 後で読めなくなった方策パッケージは理由付きで
    出すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # policy.json の無いディレクトリと, 方策パッケージの取り違え
    response = client.post("/api/policies", json={"path": str(tmp_path)})
    assert response.status_code == 400
    directory = copy_policy("cartpole", tmp_path)
    spec_path = directory / "policy.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec_path.write_text(
        json.dumps({**spec, "kind": "inference"}), encoding="utf-8"
    )
    response = client.post("/api/policies", json={"path": str(directory)})
    assert response.status_code == 400
    assert "kind" in response.json()["detail"]

    # 登録した後に重みが変わった方策パッケージは, 一覧で理由を出して推論を断る
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    view = register(client, directory)
    with open(directory / "policy.pt", "ab") as file:
        file.write(b"0")
    listed = client.get("/api/policies").json()
    assert listed[0]["ok"]
    detail = client.get(f"/api/policies/{view['id']}").json()
    assert not detail["ok"] and "sha256" in detail["error"]
    response = client.post(
        f"/api/policies/{view['id']}/act",
        json={"observation": [0.0, 0.0, 0.0, 0.0]}
    )
    assert response.status_code == 400
    assert "sha256" in response.json()["detail"]


def test_bad_observation_falls_back(
    client: TestClient, tmp_path: Path
) -> None:
    """
    形の違う観測と数でない観測は, 外れたときの動きを返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    view = register(client, copy_policy("cartpole", tmp_path))
    url = f"/api/policies/{view['id']}/act"
    for observation in ([0.0, 0.0], ["a", "b", "c", "d"], [[0.0], [0.0, 1.0]]):
        result = client.post(url, json={"observation": observation}).json()
        assert result["action"] is None
        assert result["status"] == "handover"
        assert result["reasons"]

    # 大きすぎる観測は読まずに断る
    response = client.post(url, json={"observation": [0.0] * 100_001})
    assert response.status_code == 400


def test_needs_model_spec(client: TestClient, tmp_path: Path) -> None:
    """
    モデルの定義をコピーしていない方策パッケージ (組み立て方がクラスの名前だけ) を,
    理由付きで登録しないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # クラスの名前と引数だけの組み立て方 (名前からコードを読み込まない)
    directory = copy_policy("cartpole", tmp_path)
    spec_path = directory / "policy.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["metadata"]["model"] = {"class": "model.PolicyNet", "args": {}}
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    response = client.post("/api/policies", json={"path": str(directory)})
    assert response.status_code == 400
    assert "metadata.model.spec" in response.json()["detail"]
    assert client.get("/api/policies").json() == []


def test_huge_integer_falls_back(client: TestClient, tmp_path: Path) -> None:
    """
    float にできない桁の大きな整数の観測は, 外れたときの動きを返すことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    view = register(client, copy_policy("cartpole", tmp_path))
    body = '{"observation": [1, 1e0, 0, 1' + "0" * 400 + "]}"
    response = client.post(
        f"/api/policies/{view['id']}/act", content=body,
        headers={"content-type": "application/json"}
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["action"] is None and result["status"] == "handover"
    # 理由の文は ML-Found が返すのでコピーせず, 理由があることを確かめる
    assert result["reasons"][0]


def test_nested_observation_limit(
    client: TestClient, tmp_path: Path
) -> None:
    """
    入れ子の観測も要素の数で上限を当てることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    view = register(client, copy_policy("cartpole", tmp_path))
    url = f"/api/policies/{view['id']}/act"
    ragged = [[0.0] * 50_001, [0.0] * 50_000]
    assert client.post(url, json={"observation": ragged}).status_code == 400
    small = [[0.0] * 2, [0.0] * 2]
    assert client.post(url, json={"observation": small}).status_code == 200
    # 空のリストを並べた観測もリストを 1 つと数えて上限に掛かる
    empties: list[list[float]] = [[] for _ in range(100_001)]
    assert client.post(url, json={"observation": empties}).status_code == 400


def test_missing_policy_before_limit(client: TestClient) -> None:
    """
    無い方策パッケージは大きすぎる観測でも 404 にすることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    response = client.post(
        "/api/policies/missing/act", json={"observation": [0.0] * 100_001}
    )
    assert response.status_code == 404, response.text


def test_act_does_not_wait_for_predict(
    client: TestClient, tmp_path: Path
) -> None:
    """
    推論の鍵を持っている間も方策の行動を返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    view = register(client, copy_policy("cartpole", tmp_path))
    url = f"/api/policies/{view['id']}/act"
    observation = [0.0, 0.0, 0.0, 0.0]
    results: list[int] = []

    # 推論の鍵を持ったまま別の糸で送り, 待たずに返ることを確かめる
    def send() -> None:
        response = client.post(url, json={"observation": observation})
        results.append(response.status_code)

    with PREDICT_LOCK:
        thread = threading.Thread(target=send)
        thread.start()
        thread.join(timeout=30)
    assert results == [200]


def test_reloads_changed_files(client: TestClient, tmp_path: Path) -> None:
    """
    コピーしたモデルの定義が変わると読み直し, 読めない重みは 400 にすることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 定義を壊すと, キャッシュした方策を使わずに読み直して理由を出す
    directory = copy_policy("cartpole", tmp_path)
    view = register(client, directory)
    (directory / "model_spec.yaml").write_text("[", encoding="utf-8")
    detail = client.get(f"/api/policies/{view['id']}").json()
    assert not detail["ok"]

    # sha256 の合う壊れた重みは, 読めない方策パッケージとして 400
    other = copy_policy("box", tmp_path)
    weights = b"not a pickle"
    (other / "policy.pt").write_bytes(weights)
    spec_path = other / "policy.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["weights_sha256"] = hashlib.sha256(weights).hexdigest()
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    response = client.post("/api/policies", json={"path": str(other)})
    assert response.status_code == 400


def array_cases(name: str, size: int) -> list[dict[str, Any]]:
    """
    期待の結果のうち, 決まった大きさの 1 次元の観測の場合を返す関数

    Parameters
    ----------
    name: str
        方策パッケージの名前
    size: int
        観測の大きさ

    Returns
    ----------
    cases: list[dict[str, Any]]
        観測 (数の並び) と期待の結果
    """
    cases = [
        {"observation": [float(v) for v in case["observation"]["values"]],
         "result": case["result"]}
        for case in EXPECTED[name]
        if case["observation"].get("kind") == "array"
        and case["observation"].get("shape") == [size]
    ]

    return cases


def test_batch_csv(client: TestClient, tmp_path: Path) -> None:
    """
    観測の CSV の行ごとに ML-Inference と同じ守りの結果を出し, 結果を残し
    て一覧から開き直し, 絞って読み, CSV で持ち出し, 消せることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 列の名前の行の付いた CSV (有限でない値も nan, inf のまま)
    view = register(client, copy_policy("cartpole", tmp_path))
    cases = array_cases("cartpole", 4)
    lines = ["x,v,theta,omega"] + [
        ",".join(repr(v) for v in case["observation"]) for case in cases
    ]
    source = tmp_path / "observations.csv"
    source.write_text("\n".join(lines) + "\n", encoding="utf-8")
    response = client.post(
        f"/api/policies/{view['id']}/batch", json={"source": str(source)}
    )
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["rows"] == len(cases)
    statuses = [case["result"]["status"] for case in cases]
    assert result["counts"]["ok"] == statuses.count("ok")
    assert result["counts"]["handover"] == statuses.count("handover")
    assert sum(result["counts"].values()) == len(cases)

    # 表は 1 件ずつ ML-Inference と同じ行動と理由
    rows = client.get(
        f"/api/policy-results/{result['id']}/rows?limit=500"
    ).json()
    assert rows["total"] == len(cases)
    for row, case in zip(rows["rows"], cases, strict=True):
        assert row["status"] == case["result"]["status"]
        assert json.loads(row["action"]) == case["result"]["action"]
        assert row["reasons"] == "".join(
            r.removesuffix("。") + "。" for r in case["result"]["reasons"]
        )

    # 一覧から開き直し, 守りの結果で絞る
    listed = client.get("/api/policy-results").json()
    assert [item["id"] for item in listed] == [result["id"]]
    assert client.get(
        f"/api/policy-results?policy={view['id']}"
    ).json() == listed
    assert client.get("/api/policy-results?policy=other").json() == []
    again = client.get(f"/api/policy-results/{result['id']}").json()
    assert again == result
    handover = client.get(
        f"/api/policy-results/{result['id']}/rows?status=handover"
    ).json()
    assert handover["total"] == statuses.count("handover")

    # CSV で持ち出し, 消す
    download = client.get(f"/api/policy-results/{result['id']}/download")
    assert download.status_code == 200
    assert download.text.lstrip("﻿").startswith(
        "index,observation,action,status,reasons"
    )
    assert client.delete(
        f"/api/policy-results/{result['id']}"
    ).status_code == 204
    assert client.get("/api/policy-results").json() == []
    assert client.get(
        f"/api/policy-results/{result['id']}"
    ).status_code == 404


def test_batch_windows_csv(client: TestClient, tmp_path: Path) -> None:
    """
    Windows の Excel で保存した観測の CSV (cp932 と, 先頭に印の付いた UTF-8) を渡し
    ても, UTF-8 の CSV と同じ行動になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    view = register(client, copy_policy("cartpole", tmp_path))
    text = "位置,速さ,角度,角速度\r\n0.01,0.02,0.03,0.04\r\n0,0.1,0,-0.1\r\n"
    source = tmp_path / "observations.csv"
    found = []
    for code in ("utf-8", "utf-8-sig", "cp932"):
        source.write_bytes(text.encode(code))
        response = client.post(
            f"/api/policies/{view['id']}/batch", json={"source": str(source)}
        )
        assert response.status_code == 201, response.text
        rows = client.get(
            f"/api/policy-results/{response.json()['id']}/rows"
        ).json()
        assert rows["total"] == 2
        found.append(rows["rows"])
    assert found[1] == found[0] and found[2] == found[0]

    # 壊れた字のある CSV は, 直し方を日本語で伝える
    source.write_bytes(text.encode() + b"0,\xff,0,0\r\n")
    response = client.post(
        f"/api/policies/{view['id']}/batch", json={"source": str(source)}
    )
    assert response.status_code == 400
    assert "Shift_JIS" in response.text and "codec" not in response.text


def test_batch_npy(client: TestClient, tmp_path: Path) -> None:
    """
    .npy の並びの観測で, 連続の行動を範囲に収めた結果を数えることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 先頭の次元を件の並びにする
    view = register(client, copy_policy("box", tmp_path))
    cases = array_cases("box", 3)
    source = tmp_path / "observations.npy"
    np.save(source, np.asarray([case["observation"] for case in cases]))
    response = client.post(
        f"/api/policies/{view['id']}/batch", json={"source": str(source)}
    )
    assert response.status_code == 201, response.text
    result = response.json()
    statuses = [case["result"]["status"] for case in cases]
    for name in ("ok", "clipped", "fallback"):
        assert result["counts"][name] == statuses.count(name)
    rows = client.get(
        f"/api/policy-results/{result['id']}/rows?limit=500"
    ).json()["rows"]
    for row, case in zip(rows, cases, strict=True):
        assert np.allclose(
            json.loads(row["action"]), decode(case["result"]["action"]),
            atol=1e-5
        )


def test_batch_refuses(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    無いファイル, 違う形式, 観測の無いファイル, 多すぎる観測, pickle の
    .npy を断り, 結果を残さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        観測の数の上限を小さくする

    Returns
    ----------
    None
    """
    view = register(client, copy_policy("cartpole", tmp_path))
    url = f"/api/policies/{view['id']}/batch"
    text = tmp_path / "observations.txt"
    text.write_text("0,0,0,0\n", encoding="utf-8")
    empty = tmp_path / "empty.csv"
    empty.write_text("x,v,theta,omega\n", encoding="utf-8")
    many = tmp_path / "many.csv"
    many.write_text("0,0,0,0\n" * 3, encoding="utf-8")
    objects = tmp_path / "objects.npy"
    np.save(objects, np.asarray([{"a": 1}], dtype=object))
    monkeypatch.setattr(policy_results, "MAX_BATCH_ROWS", 2)
    for path, word in ((tmp_path / "none.csv", "ありません"),
                       (text, ".csv か .npy"), (empty, "観測がありません"),
                       (many, "2 件まで"), (objects, "")):
        response = client.post(url, json={"source": str(path)})
        assert response.status_code == 400, (path, response.text)
        assert word in response.json()["detail"]
    assert client.get("/api/policy-results").json() == []
    missing = client.post("/api/policies/none/batch",
                          json={"source": str(many)})
    assert missing.status_code == 404


def test_batch_npy_checked_before_reading(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    .npy は中身を読む前に, ファイルの大きさ, ヘッダの形の値の数, 値の型で
    断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        中身を読まないことの確認と, 上限の差し替え

    Returns
    ----------
    None
    """
    view = register(client, copy_policy("cartpole", tmp_path))
    url = f"/api/policies/{view['id']}/batch"

    # ヘッダだけが巨大な形の小さなファイル (中身は読まない)
    huge = tmp_path / "huge.npy"
    with open(huge, "wb") as handle:
        np.lib.format.write_array_header_1_0(handle, {
            "descr": "<f8", "fortran_order": False,
            "shape": (10 ** 7, 1000),
        })

    def never(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("中身を読みました")

    with monkeypatch.context() as patch:
        patch.setattr(policy_results.np, "load", never)
        response = client.post(url, json={"source": str(huge)})
    assert response.status_code == 400
    assert "1,000,000 個まで" in response.json()["detail"]

    # 数でない型 (文字, 複素数, 構造) は理由付きで断る
    for name, array in (
        ("text", np.asarray([["a", "b", "c", "d"]])),
        ("complex", np.zeros((2, 4), dtype=complex)),
        ("record", np.zeros(2, dtype=[("x", "f8"), ("y", "f8")])),
    ):
        path = tmp_path / f"{name}.npy"
        np.save(path, array)
        response = client.post(url, json={"source": str(path)})
        assert response.status_code == 400, name
        assert "観測にできません" in response.json()["detail"], name

    # 整数と真偽値は読む
    for name, array in (("int", np.zeros((2, 4), dtype=int)),
                        ("bool", np.zeros((2, 4), dtype=bool))):
        path = tmp_path / f"{name}.npy"
        np.save(path, array)
        response = client.post(url, json={"source": str(path)})
        assert response.status_code == 201, (name, response.text)

    # 値の総数とファイルの大きさの上限 (小さくして確かめる)
    small = tmp_path / "small.npy"
    np.save(small, np.zeros((2, 4)))
    csv_file = tmp_path / "small.csv"
    csv_file.write_text("0,0,0,0\n0,0,0,0\n", encoding="utf-8")
    monkeypatch.setattr(policy_results, "MAX_BATCH_VALUES", 7)
    for path in (small, csv_file):
        response = client.post(url, json={"source": str(path)})
        assert response.status_code == 400, path
        assert "7 個まで" in response.json()["detail"]
    monkeypatch.setattr(policy_results, "MAX_NPY_BYTES", 100)
    response = client.post(url, json={"source": str(small)})
    assert response.status_code == 400
    assert "大きすぎます" in response.json()["detail"]

    # .npy の形式でないファイルは英語のエラーを出さずに断る
    broken = tmp_path / "broken.npy"
    broken.write_bytes(b"not an array")
    response = client.post(url, json={"source": str(broken)})
    assert response.status_code == 400
    assert "形式ではありません" in response.json()["detail"]


def test_batch_download_and_deleted(
    client: TestClient, tmp_path: Path
) -> None:
    """
    持ち出しの CSV は式として読まれる文字の欄の頭に ' を付け, 消した後か
    消している途中に読むと 404 にすることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 数でない欄の観測 (=1+1) は守りの外れたときの動きで, 理由に残る
    view = register(client, copy_policy("cartpole", tmp_path))
    source = tmp_path / "observations.csv"
    source.write_text("x,v,theta,omega\n=1+1,0,0,0\n0,0,0,0\n",
                      encoding="utf-8")
    result = client.post(
        f"/api/policies/{view['id']}/batch", json={"source": str(source)}
    ).json()
    response = client.get(f"/api/policy-results/{result['id']}/download")
    assert response.status_code == 200
    assert "attachment" in response.headers["content-disposition"]
    lines = list(csv.reader(io.StringIO(response.text.lstrip("﻿"))))
    assert lines[0] == policy_results.ACTION_COLUMNS
    assert all(
        not cell.startswith(policy_results.FORMULA_HEADS)
        or cell.lstrip("+-").replace(".", "", 1).isdigit()
        for line in lines for cell in line
    )
    assert policy_results.safe_cell("=1+1") == "'=1+1"
    assert policy_results.safe_cell("-1") == "-1"
    assert policy_results.safe_cell("-0.5") == "-0.5"
    assert policy_results.safe_cell("@x") == "'@x"
    assert policy_results.safe_cell("[1, 2]") == "[1, 2]"

    # 表のファイルだけが先に消えた (消している途中) 場合も 404
    place = tmp_path / "home" / "policy_results" / result["id"]
    (place / "actions.csv").unlink()
    for path in ("rows", "download"):
        response = client.get(f"/api/policy-results/{result['id']}/{path}")
        assert response.status_code == 404, path
    assert client.delete(
        f"/api/policy-results/{result['id']}"
    ).status_code == 204
    for path in ("", "/rows", "/download"):
        response = client.get(f"/api/policy-results/{result['id']}{path}")
        assert response.status_code == 404, path


@pytest.mark.parametrize(("text", "header", "rows"), [
    # 数だけの 1 行目は観測 (nan, inf, 指数, 負の数も数)
    ("1,2\n3,4\n", None, [[1, 2], [3, 4]]),
    ("nan,-inf\n-1e3,0.5\n", None, None),
    # 数にできない欄が 1 つでもあれば列の名前
    ("x,2\n3,4\n", ["x", "2"], [[3, 4]]),
    (" a , b \n1,2\n", ["a", "b"], [[1, 2]]),
    # 列の名前だけの CSV は観測が無い
    ("a,b\n", ["a", "b"], []),
    # 空の行は飛ばし, 空の欄は文字のまま
    ("\n1,\n", None, [[1, ""]]),
])
def test_csv_header_edges(
    text: str, header: Any, rows: Any
) -> None:
    """
    CSV の 1 行目を列の名前として読むかの決まりの端を確かめる関数

    Parameters
    ----------
    text: str
        CSV の中身
    header: Any
        期待の列の名前 (無ければ None)
    rows: Any
        期待の行 (None は数えるだけ)

    Returns
    ----------
    None
    """
    found, names = policy_results.csv_rows(text)
    assert names == header
    if rows is None:
        assert len(found) == 2 and all(
            isinstance(v, float) for v in found[0]
        )
    else:
        assert found == rows
