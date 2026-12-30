"""
推論するデータの中の, どの配列が入力と正解かを選ぶための API
"""
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ml_provide.api import (
    USER_ERRORS,
    bundle_error,
    find_bundle,
)
from ml_provide.array_choice import array_choices
from ml_provide.cache import read_bundle
from ml_provide.sentences import inner

router = APIRouter()


class ArraysRequest(BaseModel):
    source: str
    options: Optional[dict[str, Any]] = None


@router.post("/bundles/{bundle_id}/arrays")
def find_arrays(
    request: Request, bundle_id: str, body: ArraysRequest
) -> dict[str, Any]:
    """
    推論するデータの中で, 入力と正解に選べる配列を返す関数

    配列の名前が学習のときと違って推論できないか, 正解と比べられなかった後に, 画面
    で選び直すために呼ぶ

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id
    body: ArraysRequest
        source (推論するデータの場所. ~ から書ける) と options (推論に渡した読み
        込みの設定)

    Returns
    ----------
    choices: dict[str, Any]
        array_choices の値

    Raises
    ----------
    HTTPException
        場所が無い場合と, 読めない場合は 400
    """
    entry = find_bundle(request, bundle_id)
    try:
        bundle = read_bundle(str(entry["path"]))
    except (OSError, *USER_ERRORS) as error:
        raise bundle_error(str(entry["path"]), error) from error
    source = Path(body.source).expanduser().resolve()
    if not source.exists():
        raise HTTPException(400, f"{source} がありません。")
    try:
        choices = array_choices(bundle, source, body.options or {})
    except (OSError, *USER_ERRORS) as error:
        raise HTTPException(
            400, f"{source.name} の中の配列を調べられません。{inner(error)}"
        ) from error

    return choices
