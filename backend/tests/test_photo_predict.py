from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ml_inference
import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model
from test_ready_bundle import CLASSES, client, create_ready  # noqa: F401

from ml_provide.api import top_classes

# 画像の読み書き (任意の依存. 無い環境では飛ばす)
Image = pytest.importorskip("PIL.Image")


def image_bundle(root: Path) -> Path:
    """
    明るい画像と暗い画像を分ける, 学習した画像の分類の推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        作るディレクトリ

    Returns
    ----------
    bundle: Path
        推論パッケージのディレクトリ
    """
    # クラスのフォルダに分けた画像と, 書き出したデータセット
    rng = np.random.default_rng(0)
    for label, base in (("light", 200), ("dark", 50)):
        (root / "pets" / label).mkdir(parents=True)
        for index in range(4):
            pixels = np.clip(
                base + rng.normal(0, 10, (8, 8, 3)), 0, 255
            ).astype(np.uint8)
            Image.fromarray(pixels).save(
                root / "pets" / label / f"{index}.png"
            )
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "item_steps": [{"op": "resize", "width": 8, "height": 8},
                       {"op": "normalize"}],
        "split": {"method": "stratified", "valid": 0.5, "seed": 0},
    }
    export_dataset(load_data(root / "pets"), recipe, root / "ds")

    # 平らにして全結合の 1 層で分ける, 乱数の初期値のままの重みの推論パッケージ
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, 3, 8, 8]}},
        "nodes": {
            "flat": {"unit": "nn.Flatten", "inputs": "x"},
            "head": {"unit": "nn.Linear",
                     "params": {"in_features": 192, "out_features": 2},
                     "inputs": "flat"},
        },
        "outputs": {"logits": "head"},
    }
    weights = root / "w.pt"
    torch.save(build_model(spec, seed=0).state_dict(), weights)
    bundle = root / "bundle"
    ml_inference.make_bundle(bundle, spec, root / "ds", weights)

    return bundle


def write_photo(path: Path, kind: str) -> Path:
    """
    写真 1 枚を書く関数

    Parameters
    ----------
    path: Path
        書く場所
    kind: str
        PNG か JPEG

    Returns
    ----------
    path: Path
        書いた場所
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.zeros((14, 10, 3), dtype=np.uint8)
    pixels[:, :, 0] = 230
    Image.fromarray(pixels).save(path, format=kind)

    return path


def predict(client: TestClient, bundle_id: str, path: Path) -> Any:  # noqa: F811
    """
    ML-Studio と同じく, 写真の場所だけを source に渡して推論する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    bundle_id: str
        推論パッケージの id
    path: Path
        写真の場所

    Returns
    ----------
    response: Any
        応答
    """
    response = client.post(
        f"/api/bundles/{bundle_id}/predict", json={"source": str(path)}
    )

    return response


def test_photo_predict(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    写真 1 枚のファイルを source に渡すと, 学習した画像の分類と学習済みの
    モデルの推論パッケージで推論でき, 結果が確率の上位の種類を持つことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        ダミーの出どころを足したクライアント

    Returns
    ----------
    None
    """
    image = client.post(
        "/api/bundles", json={"path": str(image_bundle(tmp_path))}
    )
    assert image.status_code == 201, image.text
    ready = create_ready(client, tmp_path)
    assert ready.status_code == 201, ready.text
    cases = [
        (image.json()["id"], ["dark", "light"]),
        (ready.json()["id"], CLASSES),
    ]
    for bundle_id, classes in cases:
        for name, kind in (("photo.jpg", "JPEG"), ("photo.png", "PNG")):
            photo = write_photo(tmp_path / bundle_id / name, kind)
            response = predict(client, bundle_id, photo)
            assert response.status_code == 201, response.text
            result = response.json()

            # 1 行の予測と結論の文 (結果は推論の段階に残る)
            assert result["summary"]["predicted"] == 1
            assert result["sentences"]
            top = result["top_classes"]
            assert 1 <= len(top) <= 5
            assert {item["name"] for item in top} <= set(classes)
            values = [item["probability"] for item in top]
            assert values == sorted(values, reverse=True)
            assert all(0 <= value <= 1 for value in values)
            rows = client.get(f"/api/results/{result['id']}/rows").json()
            assert rows["rows"][0]["prediction"] == top[0]["name"]
            again = client.get(f"/api/results/{result['id']}").json()
            assert again["top_classes"] == top

            # 出し直しても上位の種類は残る
            concluded = client.post(
                f"/api/results/{result['id']}/conclude", json={"rules": {}}
            )
            assert concluded.status_code == 200, concluded.text
            assert concluded.json()["top_classes"] == top


def test_photo_predict_not_top(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    読めない写真と, 写真を並べたディレクトリの結果は上位の種類を持たない
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        ダミーの出どころを足したクライアント

    Returns
    ----------
    None
    """
    ready = create_ready(client, tmp_path)
    assert ready.status_code == 201, ready.text
    bundle_id = ready.json()["id"]

    # 読める写真は上位の種類を持つ
    photo = write_photo(tmp_path / "ok" / "photo.png", "PNG")
    assert predict(client, bundle_id, photo).json()["top_classes"]

    # 読めない写真は理由付きで飛ばし, 上位の種類は null
    broken = tmp_path / "broken" / "photo.png"
    broken.parent.mkdir()
    broken.write_bytes(b"\x89PNG\r\n\x1a\n not an image")
    response = predict(client, bundle_id, broken)
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["summary"]["skipped"] == 1
    assert result["top_classes"] is None

    # 2 枚を並べたディレクトリも null
    write_photo(tmp_path / "many" / "a.png", "PNG")
    write_photo(tmp_path / "many" / "b.png", "PNG")
    response = predict(client, bundle_id, tmp_path / "many")
    assert response.status_code == 201, response.text
    assert response.json()["top_classes"] is None


def test_photo_name_and_suffix(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    写真の種類を中身で読み, 名前と拡張子が中身と合わなくても同じ結果に
    なることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        ダミーの出どころを足したクライアント

    Returns
    ----------
    None
    """
    image = client.post(
        "/api/bundles", json={"path": str(image_bundle(tmp_path))}
    )
    assert image.status_code == 201, image.text
    ready = create_ready(client, tmp_path)
    assert ready.status_code == 201, ready.text
    for bundle_id in (image.json()["id"], ready.json()["id"]):
        for kind, right in (("JPEG", "photo.jpg"), ("PNG", "photo.png")):
            # 中身に合う拡張子の結果と, 合わない拡張子と拡張子の無い名前
            folder = tmp_path / bundle_id / kind
            expected = predict(
                client, bundle_id, write_photo(folder / right, kind)
            ).json()["top_classes"]
            assert expected
            for name in ("photo.png" if kind == "JPEG" else "photo.jpg",
                         "photo.bin", "photo"):
                response = predict(
                    client, bundle_id,
                    write_photo(folder / "other" / name, kind)
                )
                assert response.status_code == 201, response.text
                assert response.json()["top_classes"] == expected


@pytest.mark.usefixtures("legacy_rivals")
def test_learned_photos_are_not_checked(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    学習に使った写真を推論すると, 正解と比べずに判定できないと言い, 比べ
    なかった件の数を残すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    # 学習用と検証用だけの元のフォルダを推論する
    image = client.post(
        "/api/bundles", json={"path": str(image_bundle(tmp_path))}
    )
    assert image.status_code == 201, image.text
    response = predict(client, image.json()["id"], tmp_path / "pets")
    assert response.status_code == 201, response.text
    result = response.json()
    assert result["learned_rows"] == 8
    assert result["check"] is None
    assert result["brief"]["verdict"] == "unknown"
    assert "学習に使った件" in result["brief"]["reason"]


def test_top_classes_needs_probabilities() -> None:
    """
    種類ごとの確率の列が無い結果は, 上位の種類を空の並びでなく None に
    することを確かめる関数

    Returns
    ----------
    None
    """
    bundle: Any = SimpleNamespace(
        kind="ready", task="classification", column_output=True,
        classes=["cat", "dog"]
    )
    frame = pd.DataFrame({"status": ["ok"], "prediction": ["cat"]})
    assert top_classes(bundle, frame) is None
    frame["p:cat"], frame["p:dog"] = [0.3], [0.7]
    assert top_classes(bundle, frame) == [
        {"name": "dog", "probability": 0.7},
        {"name": "cat", "probability": 0.3},
    ]


def test_image_bundle_has_no_reading(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    表の列を予測するが学習のデータが画像の推論パッケージは, 画面で読み方を
    決められず (説明の readable が偽), 読めるかの確認の API も断ることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    image = client.post(
        "/api/bundles", json={"path": str(image_bundle(tmp_path))}
    )
    assert image.status_code == 201, image.text
    bundle = image.json()
    assert bundle["description"]["column_output"] is True
    assert bundle["description"]["readable"] is False
    photo = write_photo(tmp_path / "photo.png", "PNG")
    refused = client.post(
        f"/api/bundles/{bundle['id']}/reading", json={"source": str(photo)}
    )
    assert refused.status_code == 400
    assert refused.json()["detail"] == (
        "この推論パッケージは、画面で読み方を決められません。"
    )
