"""
2 つのモデルが作ったものを人が見比べる API のテスト
"""

import errno
import hashlib
import io
import json
import os
import shutil
import time
from collections.abc import Sequence
from dataclasses import asdict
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

import ml_provide.measure as measure_module
import ml_provide.side_by_side_api as api_module
import ml_provide.side_by_side_outputs as outputs_module
from ml_provide.image_ranges import (
    DOUBTFUL,
    GUESSED,
    SIGNED,
    ValueRange,
    guessed_range,
    model_range,
    range_notes,
    shown_ranges,
)
from ml_provide.measure import bundle_mark
from ml_provide.previews import channel_count, image_axes, image_png
from ml_provide.side_by_side import (
    ROUND_PAIRS,
    Comparison,
    Count,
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

# 差し替える前の推論
PREDICT = ml_inference.predict


def image_spec(channels: int = 1) -> dict[str, Any]:
    """
    ノイズを加えた画像と時刻からノイズを当てる, 小さなモデルの定義を返す関数

    Parameters
    ----------
    channels: int = 1
        画像の色の数

    Returns
    ----------
    spec: dict[str, Any]
        ML-ModelControl の定義
    """
    pixels = channels * SIZE * SIZE
    spec = {
        "format_version": 1, "name": "denoiser",
        "inputs": {"noisy": {"shape": [2, channels, SIZE, SIZE]},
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
                                 "unflattened_size": [channels, SIZE,
                                                      SIZE]}},
        },
        "outputs": {"noise": "shape"},
    }

    return spec


def image_bundle(
    client: TestClient,  # noqa: F811
    root: Path, seed: int, name: str = "image", channels: int = 1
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
    channels: int = 1
        画像の色の数

    Returns
    ----------
    bundle_id: str
        推論パッケージの id
    """
    root.mkdir(parents=True, exist_ok=True)
    spec = image_spec(channels)
    (root / "spec.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    torch.save(build_model(spec, seed=seed).state_dict(),
               root / f"{seed}.pt")
    made = create_noise(
        client,
        {"spec": str(root / "spec.yaml"), "weights": str(root / f"{seed}.pt")},
        name=name, form="image", output_options={"shape": [channels, SIZE, SIZE]},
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
    name: str, winners: Sequence[Optional[int]], start: int = 0
) -> None:
    """
    組ごとに, 決めたモデルを選ぶ関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str
        見比べの番号
    winners: Sequence[Optional[int]]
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
            "id", "kind", "created_at", "data", "models", "state", "made",
            "counted", "notes", "error", "pairs", "result",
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
    ranges = record["settings"]["ranges"]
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
            assert shown.content == image_png(
                np.asarray(image), ranges[index]["low"], ranges[index]["high"]
            )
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
    color = image_bundle(client, tmp_path / "color", 0, "色付き", 3)
    for other, status, text in (
        (pair[0], 400, "同じ推論パッケージ"), (copied, 400, "中身が同じ"),
        (vector, 400, "画像を作る"),
        (color, 400, "(「部品あり」は 1 × 8 × 8、「色付き」は 3 × 8 × 8)"),
        ("none", 404, "見つかりません"),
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
    def fail(model: outputs_module.Opened, seed: int) -> Any:
        raise ValueError(f"「{model.name}」の画像を作れません。")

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


def drawing(size: int = 32) -> np.ndarray:
    """
    黒い所と白い所のある, 0 から 1 の画像を返す関数

    Parameters
    ----------
    size: int = 32
        1 辺

    Returns
    ----------
    image: np.ndarray
        (1, 1 辺, 1 辺) の画像 (上の 4 分の 1 が白)
    """
    image = np.zeros((1, size, size), dtype=np.float32)
    image[0, :size // 4] = 1.0

    return image


def test_guessed_range() -> None:
    """
    記録が無いときは, 外れた画素と崩れた画像に引きずられずに, よくある範囲から
    選ぶことを確かめる関数

    Returns
    ----------
    None
    """
    image = drawing()
    unit, signed, byte = (ValueRange([low], [high], False) for low, high in (
        (0.0, 1.0), (-1.0, 1.0), (0.0, 255.0)
    ))
    stray = image.copy()
    stray[0, 0, 0], stray[0, 9, 0] = -25.0, 40.0
    assert guessed_range(stray) == unit
    assert guessed_range(image * 2 - 1) == signed
    assert guessed_range(image * 255) == byte
    # 画素の 2 % が大きく外れても, 負の値があれば 0 から 255 とは見ない
    broken = image.copy()
    broken[0, 8, :20], broken[0, 9, 0] = 200.0, -0.1
    assert guessed_range(broken) == unit


def test_drawn_with_range() -> None:
    """
    決めた黒から白までを, チャンネルごとに, 引き伸ばさずに写すことを確かめる
    関数

    Returns
    ----------
    None
    """
    pixels = np.asarray(Image.open(io.BytesIO(
        image_png(drawing() * 0.2, [0.0], [1.0])
    )))
    assert pixels.shape == (32, 32) and pixels.max() == 51
    color = np.zeros((4, 5, 3), dtype=np.float32)
    color[..., 0], color[..., 2] = 2.0, 9.0
    for array in (color, np.moveaxis(color, -1, 0)):
        assert channel_count(array.shape) == 3
        shown = Image.open(io.BytesIO(
            image_png(array, [0.0, -1.0, 0.0], [2.0, 1.0, 5.0])
        ))
        assert shown.size == (5, 4)
        assert shown.getpixel((0, 0)) == (255, 128, 255)
    assert channel_count([8, 8]) == 1
    assert image_axes([16]) is None and image_axes([8, 16, 16]) is None


def trained(
    root: Path, steps: list[dict[str, Any]], kind: str = "image"
) -> Path:
    """
    学習のプロジェクトの中に, ML-Found と同じ形の実験とデータセットの記録を書く
    関数

    Parameters
    ----------
    root: Path
        プロジェクトのディレクトリ
    steps: list[dict[str, Any]]
        データセットの 1 件ごとの前処理 (recipe.yaml の item_steps)
    kind: str = "image"
        データセットの種類

    Returns
    ----------
    place: Path
        推論パッケージの場所
    """
    run, dataset = root / "outputs/run", root / "outputs/dataset"
    place = run / "inference"
    for folder in (place, dataset, root / "configs/default"):
        folder.mkdir(parents=True)
    content = yaml.safe_dump({"kind": kind}).encode()
    for path, text in (
        (root / "configs/default/train.yaml", "{}"),
        (run / "run.json", "{}"),
        (run / "config.yaml",
         yaml.safe_dump({"data": {"dataset": "outputs/dataset"}})),
        (run / "source.yaml", yaml.safe_dump({"dataset": {
            "path": "outputs/dataset",
            "sha256": hashlib.sha256(content).hexdigest(),
        }})),
        (dataset / "recipe.yaml", yaml.safe_dump({"item_steps": steps})),
    ):
        path.write_text(text, encoding="utf-8")
    (dataset / "dataset.yaml").write_bytes(content)

    return place


def test_range_from_record(tmp_path: Path) -> None:
    """
    学習に使ったデータセットの記録から, 学習した画像の黒と白を読むことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    image = drawing()
    unit = ValueRange([0.0], [1.0], True)
    plain = trained(tmp_path / "plain", [{"op": "resize", "size": 32}])
    assert model_range(plain, 1, image) == unit
    # 崩れた画像の値が大きく外れても, 記録の範囲は変わらない
    noise = np.random.default_rng(0).normal(0, 1, image.shape)
    for broken in (noise * 100, abs(noise) * 100):
        assert model_range(plain, 1, broken) == unit

    # 標準化したデータセットは, 平均と標準偏差から黒と白を戻す
    def normalized(name: str, mean: list[float], std: list[float]) -> Path:
        return trained(tmp_path / name, [
            {"op": "normalize", "state": {"mean": mean, "std": std}}
        ])

    place = normalized("normal", [0.5, 0.2, 0.0], [0.5, 0.1, 2.0])
    found = model_range(place, 3, np.repeat(image, 3, axis=0) * 2 - 1)
    assert found.recorded
    assert found.low == pytest.approx([-1.0, -2.0, 0.0])
    assert found.high == pytest.approx([1.0, 8.0, 0.5])

    # 学習のスクリプトが -1 から 1 に直して学んでいれば, 画像に合わせる
    assert model_range(plain, 1, image * 2 - 1) == SIGNED
    # 学習の後に書き出し直したデータセットなど, 記録から分からないときも同じ
    changed = trained(tmp_path / "changed", [])
    (tmp_path / "changed/outputs/dataset/dataset.yaml").write_text(
        "kind: image\ncreated_at: later\n", encoding="utf-8"
    )
    for place in (
        changed, tmp_path / "missing",
        trained(tmp_path / "table", [], "table"),
        trained(tmp_path / "ready", [{"op": "pretrained_image_processor"}]),
        normalized("color", [0.5] * 3, [0.5] * 3),
        normalized("flat", [0.5], [0.0]),
    ):
        assert not model_range(place, 1, image).recorded, place


def test_same_range_for_same_script(tmp_path: Path) -> None:
    """
    学習のスクリプトが -1 から 1 に直して学んだ 2 つのモデルは, 片方の学習が足り
    なくても同じ黒と白で見せ, 0 から 1 で学んだモデルとは取り違えないことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    place = trained(tmp_path, [])
    noise = np.random.default_rng(0).normal(0, 1, (1, 32, 32))
    photo = np.linspace(0, 1, 32 * 32).reshape(1, 32, 32)
    unit = ValueRange([0.0], [1.0], True)
    unclear = ValueRange([0.0], [1.0], False, doubtful=True)

    def shown(*images: np.ndarray) -> tuple[list[ValueRange], list[str]]:
        ranges = shown_ranges([place] * 2, 1, [[image] for image in images])
        return ranges, range_notes([asdict(limits) for limits in ranges])

    # 学習が足りないことは, 画像に残る雑音で表す
    for image in (photo, drawing()):
        for left in (0.05, 0.2, 0.3, 0.5):
            weak = image + noise * left
            assert shown(image, weak) == ([unit, unit], [])
            for pair in ((image * 2 - 1, weak * 2 - 1),
                         (weak * 2 - 1, image * 2 - 1)):
                assert shown(*pair) == ([SIGNED, SIGNED], [])
    # 学習のしかたが違う 2 つは, それぞれの黒と白で見せる
    assert shown(photo, photo * 2 - 1) == ([unit, SIGNED], [GUESSED])
    # 暗い所の多い画像は, 相手が無くても見分けられる
    weak = drawing() * 2 - 1 + noise * 0.5
    assert shown(weak, weak) == ([SIGNED, SIGNED], [])
    # どちらも決められなければ, 記録から読めたとは言わない
    weak = photo * 2 - 1 + noise * 0.5
    assert shown(weak, weak) == ([unclear, unclear], [DOUBTFUL])


def made_with(
    monkeypatch: pytest.MonkeyPatch, places: list[Path],
    images: list[np.ndarray]
) -> tuple[outputs_module.Made, list[np.ndarray]]:
    """
    決めた画像を作る 2 つのモデルで 1 組を作り, 見せる画素を返す関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        画像を作る関数の差し替え
    places: list[Path]
        モデルごとの推論パッケージの場所
    images: list[np.ndarray]
        モデルごとの, 作る画像

    Returns
    ----------
    found: tuple[outputs_module.Made, list[np.ndarray]]
        作った出力と, モデルごとの PNG の画素
    """
    models: list[Any] = [
        outputs_module.Opened(str(index), None, place)
        for index, place in enumerate(places)
    ]
    monkeypatch.setattr(outputs_module, "one_image",
                        lambda model, seed: images[int(model.name)])
    made = outputs_module.make_outputs(models, [0], {"seed": 0},
                                       lambda done: None)
    pixels = [np.asarray(Image.open(io.BytesIO(content)))
              for content in made.files[0]]

    return made, pixels


def test_good_image_stays_visible(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """
    片方のモデルの値が大きく外れるか, 値の範囲が違っても, 良い画像が学習した画像
    と同じ明るさで見えることを確かめる関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        画像を作る関数の差し替え
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    good = drawing()
    shown = (good[0] * 255).astype(np.uint8)
    bright = np.random.default_rng(0).uniform(1, 400, good.shape)
    missing = tmp_path / "missing"
    recorded = [trained(tmp_path / str(index), []) for index in range(2)]

    # 記録があれば, 大きく外れた画像も同じ黒と白で見せる
    made, pixels = made_with(monkeypatch, recorded, [good, bright])
    assert np.array_equal(pixels[0], shown) and pixels[1].min() == 255
    assert made.notes == []
    # 記録が無くても, 外れた画像はもう片方の明るさを変えない
    made, pixels = made_with(monkeypatch, [missing] * 2, [good, bright])
    assert np.array_equal(pixels[0], shown) and made.notes == [GUESSED]
    # 値の範囲が違う 2 つは, どちらも黒が黒, 白が白になる
    for places, notes in (([recorded[0], missing], [GUESSED]),
                          ([missing] * 2, [GUESSED])):
        made, pixels = made_with(monkeypatch, places, [good, good * 2 - 1])
        assert all(np.array_equal(one, shown) for one in pixels)
        assert made.notes == notes
    # 範囲が同じなら, 見込みでも断りは要らない
    assert made_with(monkeypatch, [missing] * 2,
                     [good, good])[0].notes == []


def test_guess_in_limits(
    client: TestClient,  # noqa: F811
    pair: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    明るさを見込みで合わせたことが, 答えている間の返事と, 答えの限界に出ることを
    確かめる関数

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
    image = drawing(SIZE)
    monkeypatch.setattr(
        outputs_module, "one_image",
        lambda model, seed: image if model.name == "部品あり" else image * 2 - 1
    )
    view = started(client, pair)
    assert view["notes"] == [GUESSED]
    choose(client, view["id"], [0] * ROUND_PAIRS)
    result = client.post(
        f"/api/side-by-side/{view['id']}/count"
    ).json()["result"]
    assert result["limits"] == ["見た人は 1 人です。", GUESSED]
    first, second = [one["measurement"] for one in result["models"]]
    assert client.post("/api/measurements/answer", json={
        "question": CHOOSE, "measurement": first, "other": second
    }).json()["answer"]["limits"] == ["見た人は 1 人です。", GUESSED]


def unsure(client: TestClient, pair: list[str]) -> str:  # noqa: F811
    """
    30 組を数えて, どちらが良いか分からなかった見比べを作る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pair: list[str]
        2 つの推論パッケージの id

    Returns
    ----------
    name: str
        見比べの番号
    """
    name: str = started(client, pair)["id"]
    choose(client, name, [0] * 15 + [1] * 10 + [None] * 5)
    view = client.post(f"/api/side-by-side/{name}/count").json()
    assert view["result"]["can_add"] and view["error"] is None

    return name


def test_added_pairs_continue(
    client: TestClient,  # noqa: F811
    pair: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    足した組は前の組と違う種から作り, 前の組と同じ黒と白で見せることを確かめる
    関数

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
    seeds: list[int] = []
    # 足した組だけは, 画像から見込むと -1 から 1 になる値にする
    images = [drawing(SIZE), drawing(SIZE) * 2 - 1]

    def fake(model: outputs_module.Opened, seed: int) -> np.ndarray:
        seeds.append(seed)
        return images[len(seeds) > ROUND_PAIRS * 2]

    monkeypatch.setattr(outputs_module, "one_image", fake)
    name = unsure(client, pair)
    before = record_of(client, name)["settings"]
    assert client.post(f"/api/side-by-side/{name}/more").status_code == 200
    finished(client, name)
    first = before["seed"]
    assert seeds == [first + number for number in range(ROUND_PAIRS * 2)
                     for _ in range(2)]
    assert record_of(client, name)["settings"] == before
    for number, image in ((0, images[0]), (ROUND_PAIRS, images[1])):
        for side in ("left", "right"):
            assert client.get(
                f"/api/side-by-side/{name}/pairs/{number}/{side}"
            ).content == image_png(image, [0.0], [1.0])


@pytest.mark.parametrize("cause", ["broken", "removed", "rebuilt", "full"])
def test_answer_when_pairs_not_added(
    client: TestClient,  # noqa: F811
    pair: list[str], monkeypatch: pytest.MonkeyPatch, cause: str
) -> None:
    """
    足す組を作れなくても, 前に数えた結果で答えられ, 足せなかったことが答えの限界
    に残ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pair: list[str]
        2 つの推論パッケージの id
    monkeypatch: pytest.MonkeyPatch
        推論の差し替え
    cause: str
        作れない理由 (値が数でない画像, 推論パッケージを消した, 推論パッケージ
        を作り直した, 画像を書いている途中でディスクの空きが無くなった)

    Returns
    ----------
    None
    """
    name = unsure(client, pair)
    url = f"/api/side-by-side/{name}"
    before = client.get(url).json()
    with monkeypatch.context() as patch:
        if cause == "removed":
            assert client.delete(f"/api/bundles/{pair[1]}").status_code == 204
            reason = "「軽いモデル」の推論パッケージが消されている"
        elif cause == "rebuilt":
            weights = [store_of(client).home / "bundles" / one
                       / "final_model.pt" for one in pair]
            shutil.copy(*weights)
            reason = "「軽いモデル」の推論パッケージが、見比べを始めた後に"
        elif cause == "full":
            patch.setattr(Path, "write_bytes", full_disk)
            reason = "ディスクの空きを確かめてください。"
        else:
            patch.setattr(ml_inference, "predict", not_finite)
            reason = "「部品あり」が作った画像に、数でない値があります"
        assert client.post(f"{url}/more").status_code == 200
        view = finished(client, name)
    assert view["state"] == "counted" and reason in view["error"]
    assert len(view["pairs"]) == view["counted"] == view["made"] == ROUND_PAIRS
    result = view["result"]
    limits = ["見た人は 1 人です。",
              "30 組を数えて分からなかったので、組を足そうとしましたが、作れません"
              "でした。"]
    assert result["limits"] == limits and result["can_add"]
    assert [one["wins"] for one in result["models"]] == [15, 10]
    # 限界の入った結果は別の番号で残し, 前の番号の結果もそのまま読める
    ids = [one["measurement"] for one in result["models"]]
    old = [one["measurement"] for one in before["result"]["models"]]
    assert not set(ids) & set(old)
    for numbers, said in ((ids, limits), (old, limits[:1])):
        answer = client.post("/api/measurements/answer", json={
            "question": CHOOSE, "measurement": numbers[0], "other": numbers[1]
        }).json()["answer"]
        assert answer["answer"] == "unknown" and answer["limits"] == said
    assert client.post(f"{url}/count").json() == view
    # 途中まで書いた画像は残さない
    folder = store_of(client).home / "side_by_side" / name
    assert len(list(folder.glob("*.png"))) == ROUND_PAIRS * 2

    # 作れるようになれば, もう一度足せる. 足せたら, 作れなかったことは残さない
    if cause in ("broken", "full"):
        assert client.post(f"{url}/more").status_code == 200
        view = finished(client, name)
        assert view["state"] == "answering" and view["error"] is None
        choose(client, name, [0] * ROUND_PAIRS, ROUND_PAIRS)
        result = client.post(f"{url}/count").json()["result"]
        assert result["chosen"] == pair[0] and result["limits"] == [
            "見た人は 1 人です。",
            "30 組を数えて分からなかったので、30 組足しました。",
        ]


def full_disk(path: Path, content: bytes) -> int:
    """
    途中の組の画像から, ディスクの空きが無くて書けない関数

    Parameters
    ----------
    path: Path
        書く場所
    content: bytes
        中身

    Returns
    ----------
    size: int
        書いたバイト数

    Raises
    ----------
    OSError
        空きが無い場合
    """
    if path.name >= f"{ROUND_PAIRS + 5:03d}":
        raise OSError(errno.ENOSPC, "No space left on device", str(path))
    with path.open("wb") as file:
        size = file.write(content)

    return size


def not_finite(bundle: Any, inputs: dict[str, Any]) -> Any:
    """
    数でない値のある画像を作った推論の代わりをする関数

    Parameters
    ----------
    bundle: Any
        推論パッケージ
    inputs: dict[str, Any]
        入力

    Returns
    ----------
    table: Any
        推論の結果の表
    """
    table = PREDICT(bundle, inputs)
    table["status"] = "error"

    return table


def test_bundle_now(
    client: TestClient,  # noqa: F811
    pair: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論パッケージの中身が始めたときと同じかを返し, 変わっていないファイルを読み
    直さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    pair: list[str]
        2 つの推論パッケージの id
    monkeypatch: pytest.MonkeyPatch
        中身を読む関数の差し替え

    Returns
    ----------
    None
    """
    name = started(client, pair)["id"]
    choose(client, name, [0] * 21 + [1] * 5 + [None] * 4)
    counted = client.post(f"/api/side-by-side/{name}/count").json()
    first, second = [store_of(client).home / "bundles" / one for one in pair]
    weights = second / "final_model.pt"
    original = weights.read_bytes()
    reads: list[Path] = []

    def reading(path: Path, found: Optional[Path]) -> str:
        reads.append(path)
        return bundle_mark(path, found)

    monkeypatch.setattr(measure_module, "bundle_mark", reading)

    def now() -> list[str]:
        view = client.get(f"/api/side-by-side/{name}").json()
        (listed,) = [one for one in client.get("/api/side-by-side").json()
                     if one["id"] == name]
        # 変わるのは今の様子だけで, 数えた結果は残る
        assert listed == view and view["result"] == counted["result"]
        return [model["bundle_now"] for model in view["models"]]

    assert now() == ["same", "same"] and reads == []
    # 書き直しても中身が同じなら同じとみなし, 読むのは変わったほうの 1 度だけ
    os.utime(weights, (1, 1))
    assert now() == ["same", "same"] and reads == [second]
    shutil.copy(first / "final_model.pt", weights)
    assert now() == ["same", "changed"] and reads == [second] * 2

    # 今の中身で始めると新しい記録になり, 前の記録は変わったまま残る
    view = started(client, pair)
    assert view["id"] != name and view["state"] == "answering"
    assert [model["bundle_now"] for model in view["models"]] == ["same"] * 2
    assert now() == ["same", "changed"]

    # 読めないか登録が無くても, 一覧ごと落とさない
    weights.unlink()
    assert now() == ["same", "missing"]
    weights.write_bytes(original)
    assert now() == ["same", "same"]
    (second / "inference.yaml").write_text("a: [", encoding="utf-8")
    assert now() == ["same", "missing"]
    assert client.delete(f"/api/bundles/{pair[0]}").status_code == 204
    assert now() == ["missing", "missing"]


def test_restart_while_adding(
    client: TestClient,  # noqa: F811
    pair: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    足す組を作っている途中でアプリが止まっても, 前に数えた結果が残り, もう一度
    足せることを確かめる関数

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
    name = unsure(client, pair)
    url = f"/api/side-by-side/{name}"
    before = client.get(url).json()
    with monkeypatch.context() as patch:
        patch.setattr(outputs_module, "YIELD_SECONDS", 0.2)
        # 作っている間は, もう一度足しても数えても, 二重には始めない
        for action in ("more", "count"):
            view = client.post(f"{url}/{action}").json()
            assert view["state"] == "making" and view["result"] is None
            assert len(view["pairs"]) == ROUND_PAIRS * 2
        assert len(api_module.MAKING) == 1
        # 止まったときと同じく, 途中の処理だけを忘れさせる
        api_module.MAKING.popitem()[1].stopped = True
        assert client.get(url).json() == before
    assert client.post(f"{url}/more").status_code == 200
    view = finished(client, name)
    assert view["state"] == "answering"
    assert view["made"] == len(view["pairs"]) == ROUND_PAIRS * 2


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
        Count(ROUND_PAIRS, "2026-01-01T00:00:00", ["1", "2"])
    ]
    assert result_of(comparison)["chosen"] == chosen
    assert comparison_id("image", models) == comparison_id(
        "image", models[::-1]
    )
    assert len(shuffled_pairs()) == ROUND_PAIRS
