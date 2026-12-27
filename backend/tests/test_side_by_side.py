"""
2 つのモデルが作ったものを人が見比べる API のテスト
"""

import io
import json
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import ml_inference
import numpy as np
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_modelcontrol import build_model
from PIL import Image
from test_bundle_v3 import register
from test_noise_bundle import (  # noqa: F401
    client,
    create_noise,
    diffusion_files,
)

import ml_provide.side_by_side_api as api_module
import ml_provide.side_by_side_outputs as outputs_module
from ml_provide.previews import image_axes, image_png
from ml_provide.side_by_side import (
    ROUND_PAIRS,
    Comparison,
    Model,
    Pair,
    comparison_id,
    result_of,
    shuffled_pairs,
)
from ml_provide.store import Store

# 画像の 1 辺
SIZE = 8

# どれにするかの問い
CHOOSE = {"text": "部品を足すと良くなるか", "kind": "choose"}


def image_spec() -> dict[str, Any]:
    """
    ノイズを加えた画像と時刻からノイズを当てる, 小さなモデルの定義を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    spec: dict[str, Any]
        ML-ModelControl の定義
    """
    pixels = SIZE * SIZE
    spec = {
        "format_version": 1, "name": "denoiser",
        "inputs": {"noisy": {"shape": [2, 1, SIZE, SIZE]},
                   "step": {"shape": [2], "dtype": "int64",
                            "fill": "arange"}},
        "nodes": {
            "flat": {"unit": "nn.Flatten", "inputs": "noisy"},
            "x_fc": {"unit": "nn.Linear", "inputs": "flat",
                     "params": {"in_features": pixels, "out_features": 16}},
            "t_emb": {"unit": "op.SinusoidalEmbedding", "inputs": "step",
                      "params": {"embedding_dim": 16}},
            "add": {"unit": "op.Add", "inputs": {"xs": ["x_fc", "t_emb"]}},
            "head": {"unit": "nn.Linear", "inputs": "add",
                     "params": {"in_features": 16, "out_features": pixels}},
            "shape": {"unit": "nn.Unflatten", "inputs": "head",
                      "params": {"dim": 1,
                                 "unflattened_size": [1, SIZE, SIZE]}},
        },
        "outputs": {"noise": "shape"},
    }

    return spec


def image_bundle(
    client: TestClient,  # noqa: F811
    root: Path, seed: int, name: str = "image"
) -> str:
    """
    ノイズから画像を作る推論パッケージを作って登録する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    root: Path
        定義と重みを書くディレクトリ
    seed: int
        重みの乱数の種
    name: str = "image"
        推論パッケージの名前

    Returns
    ----------
    bundle_id: str
        推論パッケージの id
    """
    root.mkdir(parents=True, exist_ok=True)
    spec = image_spec()
    (root / "spec.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    torch.save(build_model(spec, seed=seed).state_dict(),
               root / f"{seed}.pt")
    made = create_noise(
        client,
        {"spec": str(root / "spec.yaml"), "weights": str(root / f"{seed}.pt")},
        name=name, form="image", output_options={"shape": [1, SIZE, SIZE]},
        inputs={"noisy": {"source": "state"}, "step": {"source": "time"}},
        procedure={"name": "ddim", "steps": 2, "seed": 0},
    )
    bundle_id: str = made["id"]

    return bundle_id


@pytest.fixture
def pair(
    client: TestClient,  # noqa: F811
    tmp_path: Path
) -> list[str]:
    """
    見比べる 2 つの推論パッケージを作る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    bundles: list[str]
        2 つの id
    """
    bundles = [image_bundle(client, tmp_path / "model", seed, name)
               for seed, name in ((0, "部品あり"), (1, "軽いモデル"))]

    return bundles


def finished(
    client: TestClient,  # noqa: F811
    name: str
) -> dict[str, Any]:
    """
    出力を作り終える (か, 止まる) まで待って, 見比べを返す関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str
        見比べの番号

    Returns
    ----------
    view: dict[str, Any]
        見比べ
    """
    for _ in range(600):
        response = client.get(f"/api/side-by-side/{name}")
        assert response.status_code == 200, response.text
        view: dict[str, Any] = response.json()
        if view["state"] != "making":
            return view
        time.sleep(0.05)
    raise AssertionError("出力を作り終えません")


def started(
    client: TestClient,  # noqa: F811
    bundles: list[str]
) -> dict[str, Any]:
    """
    見比べを始めて, 出力を作り終えるまで待つ関数

    Parameters
    ----------
    client: TestClient
        クライアント
    bundles: list[str]
        2 つの推論パッケージの id

    Returns
    ----------
    view: dict[str, Any]
        見比べ
    """
    response = client.post("/api/side-by-side", json={"bundles": bundles})
    assert response.status_code == 200, response.text
    view = finished(client, response.json()["id"])

    return view


def store_of(client: TestClient) -> Store:  # noqa: F811
    """
    クライアントのアプリの保存場所を返す関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    store: Store
        保存場所
    """
    store: Store = next(
        route.app for route in client.app.routes  # type: ignore[attr-defined]
        if getattr(route, "path", None) == "/api"
    ).state.store

    return store


def record_of(client: TestClient, name: str) -> dict[str, Any]:  # noqa: F811
    """
    保存場所にある, 見比べの記録を読む関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str
        見比べの番号

    Returns
    ----------
    record: dict[str, Any]
        記録
    """
    record: dict[str, Any] = json.loads(
        (store_of(client).home / "side_by_side" / name / "comparison.json")
        .read_text(encoding="utf-8")
    )

    return record


def lefts(client: TestClient, name: str) -> list[int]:  # noqa: F811
    """
    保存場所の記録から, 組ごとに左に置いたモデルの位置を読む関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str
        見比べの番号

    Returns
    ----------
    found: list[int]
        models の中の位置
    """
    found = [one["left"] for one in record_of(client, name)["pairs"]]

    return found


def choose(
    client: TestClient,  # noqa: F811
    name: str, winners: list[Optional[int]], start: int = 0
) -> None:
    """
    組ごとに, 決めたモデルを選ぶ関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str
        見比べの番号
    winners: list[Optional[int]]
        組ごとの, 選ぶモデルの models の中の位置 (同じくらいは None)
    start: int = 0
        最初の組の番号

    Returns
    ----------
    None
    """
    sides = lefts(client, name)
    for number, won in enumerate(winners, start):
        choice = "same" if won is None else (
            "left" if sides[number] == won else "right"
        )
        response = client.put(f"/api/side-by-side/{name}/pairs/{number}",
                              json={"choice": choice})
        assert response.status_code == 200, response.text


def test_answer_for_better_model(
    client: TestClient,  # noqa: F811
    pair: list[str]
) -> None:
    """
    30 組を見終えて数えると, 選んだモデルが分かり, 「どれにするか」に答えられる
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pair: list[str]
        2 つの推論パッケージの id

    Returns
    ----------
    None
    """
    view = started(client, pair)
    name = view["id"]
    assert view["state"] == "answering" and view["made"] == ROUND_PAIRS
    assert [model["name"] for model in view["models"]] == [
        "部品あり", "軽いモデル"
    ]
    assert view["result"] is None and view["counted"] == 0
    # 全ての組に答えるまでは数えない
    choose(client, name, [0] * 21 + [None] * 3)
    early = client.post(f"/api/side-by-side/{name}/count")
    assert early.status_code == 409 and "6 組" in early.json()["detail"]
    choose(client, name, [1] * 6, 24)
    # 数えるまでは変えられる
    choose(client, name, [0], 24)
    result = client.post(f"/api/side-by-side/{name}/count").json()["result"]
    assert [one["wins"] for one in result["models"]] == [22, 5]
    assert result["same"] == 3 and result["chosen"] == pair[0]
    assert not result["can_add"]
    assert result["gap"]["value"] == pytest.approx(17 / 30)
    assert result["limits"] == ["見た人は 1 人です。"]
    # ML-Studio が使う, 測った結果の番号から答える API でも同じ答えになる
    first, second = [one["measurement"] for one in result["models"]]
    for ids, answer in (((first, second), "first"),
                        ((second, first), "second")):
        reply = client.post("/api/measurements/answer", json={
            "question": CHOOSE, "measurement": ids[0], "other": ids[1]
        })
        assert reply.status_code == 200, reply.text
        assert reply.json()["answer"]["answer"] == answer
        assert reply.json()["answer"]["limits"] == ["見た人は 1 人です。"]
    kept = client.get(f"/api/measurements/{first}").json()
    assert kept["unit"] == "組" and len(kept["items"]) == ROUND_PAIRS
    assert kept["evaluation"]["method"] == "human"
    # 数えた後は変えられず, 数え直しても同じ番号になる
    late = client.put(f"/api/side-by-side/{name}/pairs/0",
                      json={"choice": "same"})
    assert late.status_code == 409
    again = client.post(f"/api/side-by-side/{name}/count").json()
    assert again["result"] == result
    # 決まったので, どちらのモデルかを見せる. 組は足せない
    sides = lefts(client, name)
    assert [one["left"] for one in again["pairs"]] == [
        pair[side] for side in sides
    ]
    assert client.post(f"/api/side-by-side/{name}/more").status_code == 409


def test_hidden_until_counted(
    client: TestClient,  # noqa: F811
    pair: list[str]
) -> None:
    """
    数え終えるまで, どちらのモデルが作ったかと途中の数を, API のどの返事にも
    入れないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pair: list[str]
        2 つの推論パッケージの id

    Returns
    ----------
    None
    """
    name = started(client, pair)["id"]
    view = client.put(f"/api/side-by-side/{name}/pairs/0",
                      json={"choice": "left"}).json()
    listed = client.get("/api/side-by-side").json()
    for one in (view, *listed):
        assert set(one) == {
            "id", "kind", "created_at", "models", "state", "made", "counted",
            "error", "pairs", "result",
        }
        assert one["result"] is None
        assert {found["left"] for found in one["pairs"]} == {None}
    assert view["pairs"][0]["choice"] == "left"
    # 画像の返事には, 左右のどちらでも同じヘッダーだけが付く
    answers = [client.get(f"/api/side-by-side/{name}/pairs/0/{side}")
               for side in ("left", "right")]
    assert {frozenset(one.headers) for one in answers} == {frozenset(
        {"content-length", "content-type", "cache-control"}
    )}


def test_same_noise_and_balanced_sides(
    client: TestClient,  # noqa: F811
    pair: list[str]
) -> None:
    """
    同じ種のノイズから作った 2 枚が組になり, 左右が半分ずつになることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pair: list[str]
        2 つの推論パッケージの id

    Returns
    ----------
    None
    """
    name = started(client, pair)["id"]
    sides = lefts(client, name)
    assert sides.count(0) == sides.count(1) == ROUND_PAIRS // 2
    store, record = store_of(client), record_of(client, name)
    low, high = record["settings"]["range"]
    models = [ml_inference.load_bundle(store.find(one)["path"])
              for one in pair]
    for number in (0, 7):
        for side in ("left", "right"):
            index = sides[number] if side == "left" else 1 - sides[number]
            image = ml_inference.predict(models[index], {
                "count": 1, "seed": record["settings"]["seed"] + number
            })["output"][0]
            shown = client.get(f"/api/side-by-side/{name}/pairs/{number}/"
                               f"{side}")
            assert shown.headers["content-type"] == "image/png"
            assert shown.content == image_png(np.asarray(image), low, high)
    assert client.get(
        f"/api/side-by-side/{name}/pairs/{ROUND_PAIRS}/left"
    ).status_code == 404


def test_add_pairs_once(
    client: TestClient,  # noqa: F811
    pair: list[str]
) -> None:
    """
    分からなかったときだけ, 1 度だけ組を足せて, 足したことが答えの限界に残ること
    を確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pair: list[str]
        2 つの推論パッケージの id

    Returns
    ----------
    None
    """
    name = started(client, pair)["id"]
    more = f"/api/side-by-side/{name}/more"
    assert client.post(more).status_code == 409
    choose(client, name, [0] * 15 + [1] * 10 + [None] * 5)
    counted = client.post(f"/api/side-by-side/{name}/count").json()
    assert counted["result"]["chosen"] is None
    assert counted["result"]["can_add"]
    before = [one["measurement"] for one in counted["result"]["models"]]
    # 足せるうちは, どちらのモデルかをまだ見せない
    assert {one["left"] for one in counted["pairs"]} == {None}

    # 足した分を数えるまで, 前の数も見せない. 前の答えは変えられない
    assert client.post(more).status_code == 200
    view = finished(client, name)
    assert view["state"] == "answering" and view["result"] is None
    assert view["counted"] == ROUND_PAIRS
    assert len(view["pairs"]) == view["made"] == ROUND_PAIRS * 2
    assert lefts(client, name)[ROUND_PAIRS:].count(0) == ROUND_PAIRS // 2
    assert client.put(f"/api/side-by-side/{name}/pairs/3",
                      json={"choice": "same"}).status_code == 409
    choose(client, name, [0] * 15 + [1] * 15, ROUND_PAIRS)
    result = client.post(f"/api/side-by-side/{name}/count").json()["result"]
    assert [one["wins"] for one in result["models"]] == [30, 25]
    assert result["chosen"] is None and not result["can_add"]
    assert result["limits"] == [
        "見た人は 1 人です。",
        "30 組を数えて分からなかったので、30 組足しました。",
    ]
    assert client.post(more).status_code == 409
    # 前に数えた結果と混ぜては比べられない
    after = [one["measurement"] for one in result["models"]]
    mixed = client.post("/api/measurements/answer", json={
        "question": CHOOSE, "measurement": after[0], "other": before[1]
    }).json()
    assert mixed["answer"] is None and mixed["answer_reason"]


def test_start_again_opens_same(
    client: TestClient,  # noqa: F811
    pair: list[str]
) -> None:
    """
    同じ 2 つを渡すと, 順を替えても前の続きが開き, 消した後は新しく始まることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pair: list[str]
        2 つの推論パッケージの id

    Returns
    ----------
    None
    """
    view = started(client, pair)
    choose(client, view["id"], [0, 1])
    again = started(client, pair[::-1])
    assert again["id"] == view["id"]
    assert sum(one["choice"] is not None for one in again["pairs"]) == 2
    url = f"/api/side-by-side/{view['id']}"
    assert [one["id"] for one in client.get(
        "/api/side-by-side", params={"bundle": pair[0]}
    ).json()] == [view["id"]]
    assert client.get("/api/side-by-side",
                      params={"bundle": "other"}).json() == []
    assert client.delete(url).status_code == 204
    assert client.get(url).status_code == 404
    assert client.delete(url).status_code == 404
    fresh = started(client, pair)
    assert {one["choice"] for one in fresh["pairs"]} == {None}


def test_refused(
    client: TestClient,  # noqa: F811
    pair: list[str], tmp_path: Path
) -> None:
    """
    見比べられない組み合わせを, 理由を付けて断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pair: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    vector = create_noise(client, diffusion_files(tmp_path / "vector"))["id"]
    source = Path(store_of(client).find(pair[0])["path"])  # type: ignore[index]
    shutil.copytree(source, tmp_path / "copied")
    copied = register(client, tmp_path / "copied")["id"]
    for other, status, text in (
        (pair[0], 400, "同じ推論パッケージ"), (copied, 400, "中身が同じ"),
        (vector, 400, "画像を作る"), ("none", 404, "見つかりません"),
    ):
        response = client.post("/api/side-by-side",
                               json={"bundles": [pair[0], other]})
        assert response.status_code == status, response.text
        assert text in response.json()["detail"]
    for body in ({"bundles": [pair[0]]}, {"bundles": [*pair, vector]}):
        assert client.post("/api/side-by-side",
                           json=body).status_code == 422
    assert client.get("/api/side-by-side/..%2Fresults").status_code == 404


def test_failure_can_be_retried(
    client: TestClient,  # noqa: F811
    pair: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    画像を作れなければ理由を返し, 始め直すと足りない分を作ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pair: list[str]
        2 つの推論パッケージの id
    monkeypatch: pytest.MonkeyPatch
        画像を作る関数の差し替え

    Returns
    ----------
    None
    """
    def fail(name: str, bundle: Any, seed: int) -> Any:
        raise ValueError(f"「{name}」の画像を作れません。")

    with monkeypatch.context() as patch:
        patch.setattr(outputs_module, "one_image", fail)
        view = started(client, pair)
    assert view["state"] == "stopped" and view["made"] == 0
    assert view["error"] == "「部品あり」の画像を作れません。"
    assert client.put(f"/api/side-by-side/{view['id']}/pairs/0",
                      json={"choice": "same"}).status_code == 409
    view = started(client, pair)
    assert view["state"] == "answering" and view["error"] is None


def test_delete_while_making(
    client: TestClient,  # noqa: F811
    pair: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    作っている途中で消すと, 作るのをやめて何も残さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pair: list[str]
        2 つの推論パッケージの id
    monkeypatch: pytest.MonkeyPatch
        組の間の待ち時間の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(outputs_module, "YIELD_SECONDS", 0.2)
    view = client.post("/api/side-by-side", json={"bundles": pair}).json()
    assert view["state"] == "making" and view["error"] is None
    job = next(iter(api_module.MAKING.values()))
    assert client.delete(
        f"/api/side-by-side/{view['id']}"
    ).status_code == 204
    done = job.done
    time.sleep(1)
    assert job.done <= done + 1 and not api_module.MAKING
    assert list((store_of(client).home / "side_by_side").iterdir()) == []


def test_value_range() -> None:
    """
    全ての画像に 1 つの明るさの決まりを使い, 一部の外れた画素に引きずられない
    ことを確かめる関数

    Returns
    ----------
    None
    """
    dark = np.zeros((1, 32, 32), dtype=np.float32)
    dark[0, :8] = 1.0
    stray = dark.copy()
    stray[0, 0, 0], stray[0, 9, 0] = -25.0, 40.0
    assert outputs_module.value_range([dark, stray]) == (0.0, 1.0)
    assert outputs_module.value_range([dark * 2 - 1]) == (-1.0, 1.0)
    assert outputs_module.value_range([dark * 255]) == (0.0, 255.0)
    # 暗い画像は, 引き伸ばさずに暗いまま見せる
    pixels = np.asarray(Image.open(io.BytesIO(
        image_png(dark * 0.2, 0.0, 1.0)
    )))
    assert pixels.shape == (32, 32) and pixels.max() == 51
    color = np.zeros((4, 5, 3), dtype=np.float32)
    color[..., 0] = 1.0
    for array in (color, np.moveaxis(color, -1, 0)):
        shown = Image.open(io.BytesIO(image_png(array, 0.0, 1.0)))
        assert shown.size == (5, 4) and shown.getpixel((0, 0)) == (255, 0, 0)
    assert image_axes([16]) is None and image_axes([8, 16, 16]) is None


@pytest.mark.parametrize("wins, losses, chosen", [
    (20, 10, "a"), (19, 11, None), (10, 20, "b"), (0, 0, None),
])
def test_line_for_choice(
    wins: int, losses: int, chosen: Optional[str]
) -> None:
    """
    30 組なら, 20 対 10 から言い切ることを確かめる関数

    Parameters
    ----------
    wins: int
        1 つ目のモデルを選んだ組の数
    losses: int
        2 つ目のモデルを選んだ組の数
    chosen: Optional[str]
        良いと言えるモデル

    Returns
    ----------
    None
    """
    models = [Model(name, name, None, name) for name in ("a", "b")]
    pairs = [Pair(0, "left")] * wins + [Pair(0, "right")] * losses
    pairs += [Pair(0, "same")] * (ROUND_PAIRS - len(pairs))
    comparison = Comparison("x", "image", "", models, pairs, {})
    comparison.counts = [
        api_module.Count(ROUND_PAIRS, "2026-01-01T00:00:00", ["1", "2"])
    ]
    assert result_of(comparison)["chosen"] == chosen
    assert comparison_id("image", models) == comparison_id(
        "image", models[::-1]
    )
    assert len(shuffled_pairs()) == ROUND_PAIRS
