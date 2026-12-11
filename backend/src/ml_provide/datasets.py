from pathlib import Path
from typing import Any

import ml_inference
import yaml
from fastapi import APIRouter, HTTPException

from ml_provide.sentences import inner

router = APIRouter()

# データセットを読めないときの例外
READ_ERRORS = (
    OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError
)


@router.get("/datasets/describe")
def describe_dataset(path: str) -> dict[str, Any]:
    """
    推論パッケージを作る画面のために, データセットのバージョンとファイルの組の項目を返す
    関数

    Parameters
    ----------
    path: str
        データセットのディレクトリ (dataset.yaml を持つ. ~ から書ける)

    Returns
    ----------
    description: dict[str, Any]
        path, format_version. バージョン 2 とバージョン 3 なら ML-Inference の
        describe_items の欄 (name, role, target, entries, splits, classes,
        normalized, items, problem)

    Raises
    ----------
    HTTPException
        dataset.yaml の無い場所は 404, 読めないデータセットは 400
    """
    # バージョンだけを見て, バージョン 1 は make_bundle に任せる (列の
    # データセット)
    root = Path(path).expanduser().resolve()
    file = root / "dataset.yaml"
    if not file.is_file():
        raise HTTPException(
            404, f"データセット {root} が見つかりません (dataset.yaml がありません)。"
        )
    try:
        info = yaml.safe_load(file.read_text(encoding="utf-8"))
    except READ_ERRORS as error:
        message = f"dataset.yaml を読めません: {inner(error)}。"
        raise HTTPException(400, message) from error
    version = info.get("format_version") if isinstance(info, dict) else None
    if version == 1:
        description: dict[str, Any] = {
            "path": str(root), "format_version": 1
        }
        return description

    # バージョン 2 とバージョン 3 (と知らないバージョン) は ML-Inference の説明
    # (ML-EDA の読み込みで確かめる)
    try:
        found = ml_inference.describe_items(root)
    except READ_ERRORS as error:
        message = str(error) or type(error).__name__
        raise HTTPException(400, message) from error
    description = {"path": str(root), **found}

    return description
