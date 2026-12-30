"""
結果の 1 件から取り出した立体を STL, 平面の形を DXF (図面) のファイルで渡す API

ファイルは保存した配列から求められたときに作る. 全ての件の分を先に作ると, 件が多い結果
で保存に時間がかかり, 場所も取るため
"""
import tempfile
from pathlib import Path
from typing import Any, NamedTuple, Union

from fastapi import APIRouter, HTTPException, Request
from fastapi import Path as FastPath
from fastapi.responses import FileResponse
from ml_modelcontrol.shapes import SUFFIXES, Shape, Surface, shape_of
from starlette.background import BackgroundTask

from ml_provide.api import (
    PREVIEW_SLOTS,
    artifact_file,
    find_result_meta,
    open_artifact,
)
from ml_provide.pictures_api import picture_names, result_frame
from ml_provide.solids import solid_view

router = APIRouter()

# 断る理由 (画面の文)
NOT_SHAPE = (
    "この結果は立体や平面の形を取り出す式の結果ではないので、STL や DXF では"
    "受け取れません。.npy で受け取ってください。"
)


class Found(NamedTuple):
    # 結果のディレクトリ, ファイルの拡張子, 取り出した形 (決まらなければ理由の文)
    place: Path
    suffix: str
    shape: Union[Shape, str]


def find_shape(request: Request, result_id: str, row: int) -> Found:
    """
    結果の行の位置の配列から, 立体か平面の形を取り出す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    row: int
        行の位置

    Returns
    ----------
    found: Found
        取り出した形

    Raises
    ----------
    HTTPException
        形を取り出す式の結果でない場合と, 推論しなかった行の場合は 404
    """
    place, meta = find_result_meta(request, result_id)
    hint = (meta.get("formula") or {}).get("shape")
    if not hint:
        raise HTTPException(404, NOT_SHAPE)
    shape: Union[Shape, str]
    with PREVIEW_SLOTS:
        array = open_artifact(artifact_file(place, row))
        try:
            shape = shape_of(array, hint)
        except ValueError as error:
            shape = str(error)
    found = Found(place, SUFFIXES[hint["form"]], shape)

    return found


@router.get("/results/{result_id}/artifacts/{row}/shape")
def get_shape(
    request: Request, result_id: str, row: int = FastPath(ge=0)
) -> dict[str, Any]:
    """
    結果の行の位置から取り出した形の, 大きさと, 使う前に知っておくことの文と, 立体なら
    回して見る図の値を返す関数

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
    told: dict[str, Any]
        suffix (ファイルの拡張子), sentences (文), made (ファイルを作れるか. 作れなけれ
        ば sentences は理由), solid (立体の図の値. 平面の形と, 形が決まらない件では
        None)

    Raises
    ----------
    HTTPException
        形を取り出す式の結果でない場合と, 推論しなかった行の場合は 404
    """
    found = find_shape(request, result_id, row)
    shape = found.shape
    surface = shape.found if isinstance(shape, Shape) else None
    told = {
        "suffix": found.suffix, "made": isinstance(shape, Shape),
        "sentences": shape.sentences if isinstance(shape, Shape) else [shape],
        "solid": solid_view(surface)
        if isinstance(surface, Surface) else None
    }

    return told


@router.get("/results/{result_id}/artifacts/{row}/shape/file")
def get_shape_file(
    request: Request, result_id: str, row: int = FastPath(ge=0)
) -> FileResponse:
    """
    結果の行の位置から取り出した形を, STL か DXF のファイルで返す関数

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
    response: FileResponse
        立体は STL, 平面の形は DXF

    Raises
    ----------
    HTTPException
        形を取り出す式の結果でない場合と, 推論しなかった行の場合は 404, 形が決まらない
        場合は 400
    """
    found = find_shape(request, result_id, row)
    if not isinstance(found.shape, Shape):
        raise HTTPException(400, found.shape)
    name = picture_names(result_frame(found.place))[row]
    with tempfile.NamedTemporaryFile(
        suffix=found.suffix, delete=False
    ) as made:
        path = Path(made.name)
    try:
        found.shape.save(path)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    response = FileResponse(
        path, media_type="application/octet-stream",
        filename=f"{name}{found.suffix}",
        background=BackgroundTask(path.unlink, missing_ok=True)
    )

    return response
