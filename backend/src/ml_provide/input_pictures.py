"""
推論に使った元の画像を, 結果の出力の横に並べる形にする仕組みと API

どのファイルを使ったかは, ML-Inference の説明の材料から決める. 2 つの画像を使う式では
2 枚とも, 組で学習して片方だけを使う式では, 使った側だけを並べる
"""
from typing import Any, Optional

import ml_inference
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi import Path as FastPath

from ml_provide.api import (
    PREVIEW_SLOTS,
    artifact_file,
    find_result_meta,
    get_store,
    readable_result_bundle,
)
from ml_provide.array_items import cell_text, item_input
from ml_provide.given_sides import paired_sides
from ml_provide.pictures_api import result_frame
from ml_provide.previews import drawn_channels, image_axes, painted, thin_grid

router = APIRouter()

# 元の画像を並べる種類
IMAGE = "image"

# 絵にできない形の画像の代わりに出す文
NOT_DRAWN = "入力の画像 {place} は、形 {shape} の配列なので、絵にできません。"

# 0 から 255 でない画像 (深度など) の描き方の文
STRETCHED = "入力は、この 1 枚の最小の値を黒、最大の値を白にして描いています。"


def used_columns(bundle: ml_inference.Bundle) -> dict[Optional[str], Any]:
    """
    推論に使う画像の, 場所を書いた列を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    columns: dict[Optional[str], Any]
        結果の表の列の名前 (件のファイルは None) から, 組の中での名前 (組で学習して
        いなければ None). 画像を使わない推論パッケージなら空
    """
    if bundle.kind != IMAGE or bundle.dataset is None:
        return {}
    materials = ml_inference.describe_bundle(bundle).get("materials")
    used = [None] if materials is None else [
        item.get("column") for item in materials if item["kind"] == IMAGE
    ]
    sides = paired_sides(bundle.dataset.info)
    columns = {column: sides.get(column, {}).get("name") for column in used}

    return columns


def picture_of(item: np.ndarray) -> Optional[dict[str, Any]]:
    """
    入力の画像を画面で描く形にする関数

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 高さ, 幅) の画像

    Returns
    ----------
    picture: Optional[dict[str, Any]]
        shape と, 間引いた 0 から 255 の格子 image と, 引き伸ばして描いたか
        stretched. 絵にできない形は None
    """
    axes = image_axes(item.shape)
    if axes is None:
        return None
    drawn = drawn_channels(thin_grid(item, axes), axes)
    plain = item.dtype == np.uint8
    low, high = (0.0, 255.0) if plain else (
        float(np.nanmin(drawn)), float(np.nanmax(drawn))
    )
    picture = {
        "shape": [*item.shape], "stretched": not plain,
        "image": painted(drawn, [low], [max(high, low + 1e-12)]).tolist(),
    }

    return picture


def input_pictures(
    meta: dict[str, Any], frame: Any, row: int, bundle: ml_inference.Bundle
) -> list[dict[str, Any]]:
    """
    結果の行の推論に使った画像を, 画面で並べる形にする関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    frame: Any
        結果の予測の表
    row: int
        行の位置
    bundle: ml_inference.Bundle
        推論した推論パッケージ

    Returns
    ----------
    pictures: list[dict[str, Any]]
        画像ごとの name (組の中での名前. 無ければ None), place (渡したファイルの場
        所), picture (picture_of の値. 出せなければ None), note (出せない理由か, 推
        論した後に書き換えられたことなどの断り. 無ければ None)
    """
    pictures = []
    for column, name in used_columns(bundle).items():
        place = cell_text(frame, column or "path", row)
        item, note = item_input(meta, frame, row, bundle, column)
        picture = None if item is None else picture_of(item)
        if item is not None and picture is None:
            note = NOT_DRAWN.format(place=place, shape=item.shape)
        if picture is not None and picture["stretched"]:
            note = f"{STRETCHED}{note or ''}"
        pictures.append({"name": name, "place": place or None,
                         "picture": picture, "note": note})

    return pictures


@router.get("/results/{result_id}/inputs/{row}/pictures")
def get_input_pictures(
    request: Request, result_id: str, row: int = FastPath(ge=0)
) -> dict[str, Any]:
    """
    結果の行の推論に使った元の画像を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    row: int = FastPath(ge=0)
        行の位置

    Returns
    ----------
    view: dict[str, Any]
        row と pictures (input_pictures の一覧. 画像を使わない推論パッケージの結果
        と, 推論パッケージを読めない結果では空)

    Raises
    ----------
    HTTPException
        配列の結果でない場合, 行が無い場合, 推論しなかった行の場合は 404. 結果の表
        か入力を読めない場合は 400
    """
    place, meta = find_result_meta(request, result_id)
    artifact_file(place, row)
    bundle = readable_result_bundle(meta, get_store(request))
    pictures: list[dict[str, Any]] = []
    if bundle is not None:
        frame = result_frame(place)
        with PREVIEW_SLOTS:
            try:
                pictures = input_pictures(meta, frame, row, bundle)
            except (OSError, ValueError) as error:
                raise HTTPException(400, str(error)) from error
    view = {"row": row, "pictures": pictures}

    return view
