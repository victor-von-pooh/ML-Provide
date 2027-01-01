from pathlib import Path
from typing import Any

import ml_inference
import numpy as np
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model
from test_api import create, write_project
from test_ready_bundle import (  # noqa: F401
    LICENSE,
    client,
    create_ready,
    write_group_artifacts,
    write_images,
)

# 画像の読み書き (任意の依存. 無い環境では飛ばす)
Image = pytest.importorskip("PIL.Image")


def flat_spec(shape: list[int], classes: int) -> dict[str, Any]:
    """
    中身を平らにして全結合の 1 層で分類するモデルの定義を返す関数

    Parameters
    ----------
    shape: list[int]
        1 件の中身の形
    classes: int
        クラスの数

    Returns
    ----------
    spec: dict[str, Any]
        ML-ModelControl の定義
    """
    width = int(np.prod(shape))
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, *shape]}},
        "nodes": {
            "flat": {"unit": "nn.Flatten", "inputs": "x"},
            "head": {"unit": "nn.Linear",
                     "params": {"in_features": width,
                                "out_features": classes},
                     "inputs": "flat"},
        },
        "outputs": {"logits": "head"},
    }

    return spec


def write_image_bundle(root: Path) -> Path:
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

    # 乱数の初期値のままの重みで作った推論パッケージ
    spec = flat_spec([3, 8, 8], 2)
    weights = root / "w.pt"
    torch.save(build_model(spec, seed=0).state_dict(), weights)
    (root / "model.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    bundle = root / "bundle"
    ml_inference.make_bundle(bundle, spec, root / "ds", weights)

    return bundle


def test_accepts_photo(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    画像の分類の推論パッケージ (学習した画像のパッケージと学習済みのモデル) だけが, 写真 1 枚を
    受け付ける目印を持つことを確かめる関数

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
    # 学習した画像の分類と, 学習済みのモデルの分類
    image = client.post(
        "/api/bundles", json={"path": str(write_image_bundle(tmp_path))}
    )
    assert image.status_code == 201, image.text
    ready = create_ready(client, tmp_path)
    assert ready.status_code == 201, ready.text

    # 学習済みの埋め込みと学習済みの埋め込みの群分け, 表の分類
    images = write_images(tmp_path / "images")
    artifacts = write_group_artifacts(tmp_path, images)
    ml_inference.make_group_bundle(
        tmp_path / "group", artifacts, data=images, license=LICENSE
    )
    others = []
    for name in ("embedder", "group"):
        response = client.post(
            "/api/bundles", json={"path": str(tmp_path / name)}
        )
        assert response.status_code == 201, response.text
        others.append(response.json()["id"])
    others.append(create(client, write_project(tmp_path / "table"))["id"])

    # 一覧と推論パッケージの説明で同じ目印 (種類の名前は説明の classes)
    views = {view["id"]: view for view in client.get("/api/bundles").json()}
    photo = [image.json()["id"], ready.json()["id"]]
    for bundle_id in photo:
        assert views[bundle_id]["accepts_photo"] is True
        one = client.get(f"/api/bundles/{bundle_id}").json()
        assert one["accepts_photo"] is True
    assert views[photo[0]]["description"]["classes"] == ["dark", "light"]
    for bundle_id in others:
        assert views[bundle_id]["accepts_photo"] is False
        one = client.get(f"/api/bundles/{bundle_id}").json()
        assert one["accepts_photo"] is False

    # 読めなくなった推論パッケージも偽
    (tmp_path / "bundle" / "inference.yaml").unlink()
    broken = client.get(f"/api/bundles/{photo[0]}").json()
    assert broken["ok"] is False
    assert broken["accepts_photo"] is False
