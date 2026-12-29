"""
結果の画像を, 画面と同じ絵の .png で渡す API

1 枚ずつと, 全ての件をまとめた zip の 2 つ. zip には, 件ごとに, 黒と白にした値と, 範囲の
外なので切った値の数を書いた一覧も入れる
"""
import csv
import io
import json
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import quote

import ml_inference
import numpy as np
import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi import Path as FastPath
from fastapi.responses import FileResponse, Response
from starlette.background import BackgroundTask

from ml_provide.api import (
    PREVIEW_SLOTS,
    artifact_file,
    find_result_meta,
    get_store,
    open_artifact,
)
from ml_provide.array_items import cell_text
from ml_provide.previews import image_png
from ml_provide.shades import (
    Shade,
    cut_values,
    item_shade,
    picture_channels,
    result_shade,
)

router = APIRouter()

# zip に入れる一覧の名前と列
LIST_NAME = "一覧.csv"
LIST_COLUMNS = ["#", "件", "画像", "黒にした値", "白にした値",
                "黒か白に切った値の数", "値の数"]

# ファイルの名前に使えない文字 (Windows でも開けるように) と, 名前の長さの上限
UNSAFE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
NAME_LIMIT = 100

# 受け取った後の画面に, 枚数と切った画像の数を伝える見出し
TOLD_HEADER = "X-Pictures"

# 断る理由 (画面の文)
NOT_PICTURE = (
    "この結果の出力は、白黒か 3 色の画像ではないので、.png では受け取れません。"
    ".npy で受け取ってください。"
)


def picture_shade(
    request: Request, place: Path, meta: dict[str, Any]
) -> Shade:
    """
    結果の画像の, 黒と白にする値を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    shade: Shade
        黒と白にする値

    Raises
    ----------
    HTTPException
        画像の結果でなければ 404
    """
    shade = result_shade(place, meta, get_store(request))
    if shade is None:
        raise HTTPException(404, NOT_PICTURE)

    return shade


def picture_names(frame: Any) -> list[str]:
    """
    件ごとの, .png の名前を決める関数

    Parameters
    ----------
    frame: Any
        結果の予測の表 (pd.DataFrame)

    Returns
    ----------
    names: list[str]
        拡張子の無い名前. 渡したファイルの場所から作り, 無ければ行の番号. 大文字と小文
        字を区別しないと同じになる名前には, 番号を足す
    """
    names: list[str] = []
    used = {Path(LIST_NAME).stem}
    for row in range(len(frame)):
        given = re.sub(r"\.[A-Za-z0-9]{1,5}$", "",
                       cell_text(frame, "path", row).strip())
        name = UNSAFE.sub("_", given).strip(" ._")
        if not name or len(name) > NAME_LIMIT:
            name = f"{row:06d}"
        if name.lower() in used:
            name = f"{name}_{row:06d}"
        used.add(name.lower())
        names.append(name)

    return names


def result_frame(place: Path) -> Any:
    """
    結果の予測の表を読む関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ

    Returns
    ----------
    frame: Any
        予測の表 (pd.DataFrame)

    Raises
    ----------
    HTTPException
        読めない場合は 400
    """
    try:
        frame = ml_inference.read_result(place)["frame"]
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise HTTPException(400, str(error)) from error

    return frame


def open_picture(place: Path, row: int) -> np.ndarray:
    """
    行の位置の画像を読む関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    row: int
        行の位置

    Returns
    ----------
    array: np.ndarray
        1 件の画像

    Raises
    ----------
    HTTPException
        推論しなかった行と, 画像の形でない行の場合は 404
    """
    array = open_artifact(artifact_file(place, row))
    if picture_channels(array.shape) is None:
        raise HTTPException(404, NOT_PICTURE)

    return array


@router.get("/results/{result_id}/artifacts/{row}/picture")
def get_picture(
    request: Request, result_id: str, row: int = FastPath(ge=0)
) -> Response:
    """
    結果の行の位置の画像を, 画面と同じ絵の .png で返す関数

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
    response: Response
        PNG (間引かない)

    Raises
    ----------
    HTTPException
        画像の結果でない場合と, 推論しなかった行の場合は 404
    """
    place, meta = find_result_meta(request, result_id)
    shade = picture_shade(request, place, meta)
    with PREVIEW_SLOTS:
        array = open_picture(place, row)
        used = item_shade(array, shade)
        content = image_png(array, used.low, used.high)
    # 日本語の名前も伝わる形の見出し
    name = quote(f"{picture_names(result_frame(place))[row]}.png")
    response = Response(content, media_type="image/png", headers={
        "Content-Disposition": f"attachment; filename*=UTF-8''{name}"
    })

    return response


@router.get("/results/{result_id}/pictures")
def get_pictures(request: Request, result_id: str) -> FileResponse:
    """
    結果の全ての画像を, 画面と同じ絵の .png にして, 1 つの zip で返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id

    Returns
    ----------
    response: FileResponse
        zip. TOLD_HEADER に, 画像の枚数 count, 値を切った画像の枚数 cut, 切った値の数
        values, 推論しなかった件の数 skipped を書く

    Raises
    ----------
    HTTPException
        画像の結果でない場合は 404
    """
    place, meta = find_result_meta(request, result_id)
    shade = picture_shade(request, place, meta)
    frame = result_frame(place)
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as made:
        path = Path(made.name)
    try:
        told = write_pictures(path, place, frame, shade)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    response = FileResponse(
        path, media_type="application/zip", filename=f"{result_id}-png.zip",
        headers={TOLD_HEADER: json.dumps(told)},
        background=BackgroundTask(path.unlink, missing_ok=True)
    )

    return response


def write_pictures(
    path: Path, place: Path, frame: Any, shade: Shade
) -> dict[str, int]:
    """
    推論した全ての画像と一覧を, zip に書く関数

    Parameters
    ----------
    path: Path
        書く zip
    place: Path
        結果のディレクトリ
    frame: Any
        結果の予測の表 (pd.DataFrame)
    shade: Shade
        黒と白にする値

    Returns
    ----------
    told: dict[str, int]
        count (画像の枚数), cut (値を切った画像の枚数), values (切った値の数), skipped
        (推論しなかった件の数)
    """
    listed, cuts = [], []
    # (PNG はもう縮めてあるので, zip では縮めない)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for row, name in enumerate(picture_names(frame)):
            if not cell_text(frame, "artifact", row):
                continue
            with PREVIEW_SLOTS:
                array = open_picture(place, row)
                used = item_shade(array, shade)
                content = image_png(array, used.low, used.high)
                cuts.append(cut_values(array, used))
            archive.writestr(f"{name}.png", content)
            ends = [" ".join(f"{value:g}" for value in values)
                    for values in (used.low, used.high)]
            listed.append([row, cell_text(frame, "path", row), f"{name}.png",
                           *ends, cuts[-1], array.size])
        table = io.StringIO()
        writer = csv.writer(table, lineterminator="\n")
        writer.writerows([LIST_COLUMNS, *listed])
        # (表計算のソフトが文字の種類を見分けられるように, BOM を付ける)
        archive.writestr(LIST_NAME, table.getvalue().encode("utf-8-sig"))
    told = {"count": len(cuts), "cut": sum(count > 0 for count in cuts),
            "values": sum(cuts), "skipped": len(frame) - len(cuts)}

    return told
