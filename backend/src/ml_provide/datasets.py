from pathlib import Path
from typing import Any, Optional

import ml_inference
import yaml
from fastapi import APIRouter, HTTPException

from ml_provide.sentences import inner

router = APIRouter()

# データセットを読めないときの例外
READ_ERRORS = (
    OSError, ValueError, TypeError, KeyError, AttributeError, yaml.YAMLError
)


def array_target(info: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    正解が数値の配列のデータセットの, 正解の名前と形を返す関数

    推論パッケージを作る画面が, 予測の値の単位を選ぶ欄を出すかを決めるのに使う

    Parameters
    ----------
    info: dict[str, Any]
        dataset.yaml の中身

    Returns
    ----------
    target: Optional[dict[str, Any]]
        name (配列の名前), shape (チャンネル, 空間... の並びの形), channels
        (チャンネルの名前). 正解が数値の配列でなければ None
    """
    arrays = info.get("arrays")
    side = arrays.get("target") if isinstance(arrays, dict) else None
    if info.get("kind") != "array" or not isinstance(side, dict):
        return None
    target = {
        "name": side.get("name"), "shape": list(side.get("shape") or []),
        "channels": [str(name) for name in side.get("channels") or []],
    }

    return target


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
        path, format_version. バージョン 1 なら array_target (正解が数値の
        配列のときの array_target の値. 他は None). バージョン 2 と
        バージョン 3 なら ML-Inference の describe_items の欄 (name, role,
        target, entries, splits, classes, normalized, items, problem)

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
            "path": str(root), "format_version": 1,
            "array_target": array_target(info)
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
