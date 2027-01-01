"""
推論に使った元の画像と音声を, 結果の出力の横に並べる形にする仕組みと API

どのファイルを使ったかは, ML-Inference の説明の入力データから決める. 2 つの画像を使う式では
2 枚とも, 写真と音を使う式ではその両方を, 組で学習して片方だけを使う式では, 使った側だ
けを並べる

深度などの画像は, ファイルに入っている数の一番小さい値を黒, 一番大きい値を白にする. 出
力の深度の絵 (shades.py) と同じ向きなので, 並べて見比べられる
"""
from typing import Any, Optional

import ml_inference
import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi import Path as FastPath
from fastapi.responses import FileResponse

from ml_provide.api import (
    PREVIEW_SLOTS,
    artifact_file,
    find_result_meta,
    get_store,
    readable_result_bundle,
    sound_response,
)
from ml_provide.array_items import cell_text, item_input, number_step
from ml_provide.briefs import count_text, value_text
from ml_provide.given_sides import paired_sides
from ml_provide.image_ranges import UNIT_RANGE
from ml_provide.pictures_api import result_frame
from ml_provide.previews import (
    drawn_channels,
    dtype_problem,
    image_axes,
    painted,
    thin_grid,
)
from ml_provide.shades import share_text, value_ends
from ml_provide.sounds import input_audio, part_label

router = APIRouter()

# 元の画像を並べる種類 (配列は, 深度のように画像の形をしたものだけ)
IMAGE, ARRAY = "image", "array"

# 元の音声を聞けるようにする種類
AUDIO = "audio"

# 画像とみなす配列の, 縦と横の画素の数の下限. カメラの向き (4x4) などの小さな行列は,
# 絵にしても読めない
LEAST_SIDE = 16

# 絵にできない形の画像の代わりに出す文
NOT_DRAWN = "入力の画像 {place} は、形 {shape} の配列なので、絵にできません。"

# ファイルに入っている数で描いた画像の, 描き方の文
RANGED = (
    "ファイルに入っている数の {low} を黒、{high} を白にして描いている。この 1 枚だけ"
    "の範囲にしている。"
)

# 描いた数と, 計算に使う値の違いを伝える文. 元の数で使う手順が無い画像は, 読み込みが縮
# めた画素を使う
SCALED = "計算には、この数に {scale} を掛けた値を使っている。"
SHRUNK = "計算には、この数を 0 から 255 に縮めた画素を使っている。"

# 測れなかった所の文. lost は何を測れなかった所とみなしたか. 手順の有る無しによらず,
# 読み込みと手順が 0 にする
LOST = (
    "測れなかった所 ({lost}) が {count} 個 (全体の {share}) あり、黒で描いている。計算"
    "には 0 として使っている。"
)
ALL_LOST = (
    "どこも測れなかった所 ({lost}) なので、全体を黒で描いている。計算には 0 として使っ"
    "ている。"
)


def used_materials(
    bundle: ml_inference.Bundle, kinds: tuple[str, ...] = (IMAGE, ARRAY)
) -> list[tuple[Optional[str], Optional[dict[str, Any]]]]:
    """
    推論に使うファイルのうち, 決まった種類のものを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    kinds: tuple[str, ...] = (IMAGE, ARRAY)
        返す種類

    Returns
    ----------
    used: list[tuple[Optional[str], Optional[dict[str, Any]]]]
        組の中での名前 (組で学習していないか, 記録に無ければ None) と, 組の相手の入力データ
        (件のファイルは None). その種類を使わない推論パッケージなら空
    """
    if bundle.dataset is None:
        return []
    materials = ml_inference.describe_bundle(bundle).get("materials")
    if materials is None:
        materials = [{"kind": bundle.kind}]
    sides = paired_sides(bundle.dataset.info)
    used = [
        (sides.get(item.get("column"), {}).get("name"),
         item if item.get("column") else None)
        for item in materials if item["kind"] in kinds
    ]

    return used


def is_drawn(item: np.ndarray, partner: bool) -> bool:
    """
    配列を画像とみなして並べるかを返す関数

    Parameters
    ----------
    item: np.ndarray
        1 件の配列
    partner: bool
        組の相手のファイルか

    Returns
    ----------
    drawn: bool
        縦と横が LEAST_SIDE 画素以上の画像の形なら True. 件のファイルの 2 次元の配列
        は, チャンネルごとの波形なので除く
    """
    axes = image_axes(item.shape)
    if axes is None or dtype_problem(item) or not partner and item.ndim < 3:
        return False
    drawn: bool = min(item.shape[axis] for axis in axes) >= LEAST_SIDE

    return drawn


def picture_of(
    item: np.ndarray, step: Optional[dict[str, Any]] = None
) -> Optional[dict[str, Any]]:
    """
    入力の画像を画面で描く形にする関数

    Parameters
    ----------
    item: np.ndarray
        (チャンネル, 高さ, 幅) の画像. 深度などは, ファイルに入っている数 (測れなかった
        所は NaN か無限大)
    step: Optional[dict[str, Any]] = None
        元の数で使う手順の設定 (number_step の値. 手順の無い画像は空. 縮めずに使う数値
        の配列は None)

    Returns
    ----------
    picture: Optional[dict[str, Any]]
        shape と, 間引いた 0 から 255 の格子 image と, どの値を黒と白にしたかの文
        shade (画素が元から 0 から 255 なら None) と, 測れなかった所の文 lost (無け
        れば None). 絵にできない形は None
    """
    axes = image_axes(item.shape)
    if axes is None:
        return None
    drawn = drawn_channels(thin_grid(item, axes), axes)
    if item.dtype == np.uint8:
        return {"shape": [*item.shape], "shade": None, "lost": None,
                "image": painted(drawn, [0.0], [255.0]).tolist()}
    ends = value_ends(item)
    low, high = ends or UNIT_RANGE
    high = high if high > low else low + 1.0
    shade = RANGED.format(low=value_text(low), high=value_text(high))
    scale = float((step or {}).get("scale") or 1.0)
    if step == {}:
        shade += SHRUNK
    elif scale != 1.0:
        shade += SCALED.format(scale=value_text(scale))
    picture = {
        "shape": [*item.shape], "shade": None if ends is None else shade,
        "lost": lost_text(item, step),
        "image": painted(
            np.where(np.isfinite(drawn), drawn, low), [low], [high]
        ).tolist(),
    }

    return picture


def lost_text(
    item: np.ndarray, step: Optional[dict[str, Any]]
) -> Optional[str]:
    """
    測れなかった所があることを伝える文を返す関数

    Parameters
    ----------
    item: np.ndarray
        1 件の画像
    step: Optional[dict[str, Any]]
        元の数で使う手順の設定 (number_step の値)

    Returns
    ----------
    text: Optional[str]
        文 (数でない値も無限大も無ければ None)
    """
    count = int(np.sum(~np.isfinite(item)))
    if count == 0:
        return None
    mark = (step or {}).get("missing")
    lost = "数でない値か無限大" if mark is None else (
        f"印の {value_text(float(mark))}、数でない値、無限大のどれか"
    )
    text = (ALL_LOST if count == item.size else LOST).format(
        lost=lost, count=count_text(count),
        share=share_text(count, item.size),
    )

    return text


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
        論した後に書き換えられたことの断り. 無ければ None). 画像の形でない配列は除く
    """
    pictures = []
    for name, partner in used_materials(bundle):
        place = cell_text(frame, (partner or {}).get("column", "path"), row)
        item, note = item_input(meta, frame, row, bundle, partner)
        kind = str((partner or {}).get("kind", bundle.kind))
        if kind == ARRAY and item is not None and (
            not is_drawn(item, partner is not None)
        ):
            continue
        step = number_step(bundle, partner) if kind == IMAGE else None
        picture = None if item is None else picture_of(item, step)
        if item is not None and picture is None:
            note = NOT_DRAWN.format(place=place, shape=item.shape)
        pictures.append({"name": name, "place": place or None,
                         "picture": picture, "note": note})

    return pictures


def input_sounds(
    meta: dict[str, Any], frame: Any, row: int, bundle: ml_inference.Bundle
) -> list[dict[str, Any]]:
    """
    結果の行の推論に使った音声を, 画面で並べる形にする関数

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
    sounds: list[dict[str, Any]]
        音声ごとの name (組の中での名前. 無ければ None), column (場所を書いた列. 件
        のファイルは None), place (渡したファイルの場所), note (聞けない理由. 聞けれ
        ば None)
    """
    sounds = []
    for name, partner in used_materials(bundle, (AUDIO,)):
        column = None if partner is None else str(partner["column"])
        place = cell_text(frame, column or "path", row)
        _, note = input_audio(meta, frame, row, partner)
        sounds.append({"name": name, "column": column,
                       "place": part_label(place) or None, "note": note})

    return sounds


@router.get("/results/{result_id}/inputs/{row}/pictures")
def get_input_pictures(
    request: Request, result_id: str, row: int = FastPath(ge=0)
) -> dict[str, Any]:
    """
    結果の行の推論に使った元の画像と音声を返す関数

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
        row, pictures (input_pictures の一覧), sounds (input_sounds の一覧). 使わな
        い種類は空. 推論パッケージを読めない結果では, どちらも空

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
    sounds: list[dict[str, Any]] = []
    if bundle is not None:
        frame = result_frame(place)
        with PREVIEW_SLOTS:
            try:
                pictures = input_pictures(meta, frame, row, bundle)
            except (OSError, ValueError) as error:
                raise HTTPException(400, str(error)) from error
        sounds = input_sounds(meta, frame, row, bundle)
    view = {"row": row, "pictures": pictures, "sounds": sounds}

    return view


@router.get("/results/{result_id}/inputs/{row}/sound")
def get_input_sound(
    request: Request, result_id: str, row: int = FastPath(ge=0),
    column: Optional[str] = Query(None)
) -> FileResponse:
    """
    結果の行の推論に使った音声の 1 つを, 画面で鳴らす形で返す関数

    結果に記録した推論したデータの場所の中の, 計算に使った音声だけを返す

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    row: int = FastPath(ge=0)
        行の位置
    column: Optional[str] = Query(None)
        場所を書いた列 (get_input_pictures の sounds の column. 省略すると件のファイ
        ル)

    Returns
    ----------
    response: FileResponse
        音声のファイル (録音の区間なら, その区間だけ)

    Raises
    ----------
    HTTPException
        配列の結果でない場合, 行が無い場合, 推論しなかった行の場合, 計算に使った音声で
        ない場合, ファイルが見つからない場合は 404. 音声を取り出せない場合は 400
    """
    place, meta = find_result_meta(request, result_id)
    artifact_file(place, row)
    bundle = readable_result_bundle(meta, get_store(request))
    partners = [] if bundle is None else [
        item for _, item in used_materials(bundle, (AUDIO,))
        if (item or {}).get("column") == column
    ]
    if not partners:
        raise HTTPException(404, "計算に使った入力は音声ではありません。")
    [partner, *_] = partners
    frame = result_frame(place)
    path, note = input_audio(meta, frame, row, partner)
    if path is None:
        raise HTTPException(404, note)
    response = sound_response(
        path, cell_text(frame, column or "path", row), row
    )

    return response
