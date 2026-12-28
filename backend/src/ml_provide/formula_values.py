"""
書いた式で学習した実験の, 使う値ごとの推論パッケージを引く関数

1 回の学習から, 学習の後に使う値 (画像を縮めた数, 戻した画像など) の数だけ
推論パッケージができる. どの値の推論パッケージを開いていても, ほかの値へ移れる
ように, 同じ学習の値を並べる
"""
import logging
from pathlib import Path
from typing import Any, Optional

import ml_inference
from ml_inference.formula_bundles import LIST_FILE

LOGGER = logging.getLogger(__name__)


def list_folder(entry: dict[str, Any]) -> Optional[Path]:
    """
    値ごとの推論パッケージをまとめたディレクトリを返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    folder: Optional[Path]
        登録の場所かコピー元の 1 つ上で, 値の一覧を持つディレクトリ (値
        ごとに作ったものでなければ None)
    """
    for key in ("path", "copied_from"):
        if not isinstance(entry.get(key), str):
            continue
        folder = Path(entry[key]).parent
        if (folder / LIST_FILE).is_file():
            return folder

    return None


def same_training(
    entries: list[dict[str, Any]], target: dict[str, Any]
) -> set[str]:
    """
    推論パッケージと同じ学習から値ごとに作った, 推論パッケージの識別子を返す
    関数

    Parameters
    ----------
    entries: list[dict[str, Any]]
        推論パッケージの登録
    target: dict[str, Any]
        元にする登録

    Returns
    ----------
    ids: set[str]
        同じ学習の値ごとの推論パッケージの識別子 (元にする登録も入る. 値
        ごとに作ったものでなければ, 元にする登録だけ)
    """
    folder, ids = list_folder(target), {str(target.get("id"))}
    if folder is not None:
        ids |= {
            str(entry.get("id")) for entry in entries
            if list_folder(entry) == folder
        }

    return ids


def formula_values(
    entry: dict[str, Any], entries: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    推論パッケージと同じ学習の, 使う値の一覧を返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        開いている推論パッケージの登録
    entries: list[dict[str, Any]]
        全ての登録

    Returns
    ----------
    values: list[dict[str, Any]]
        設定に書いた順の, name (値の名前), formula (式), bundle_id (登録した
        推論パッケージの識別子. 登録していなければ None), reason (推論
        パッケージを作れなかった理由. 作れていれば None), current (開いて
        いる推論パッケージか). 値ごとに作ったものでないか, 一覧を読めなけれ
        ば空
    """
    folder = list_folder(entry)
    if folder is None:
        return []
    try:
        rows = ml_inference.read_formula_bundles(folder)
    except (OSError, ValueError) as error:
        LOGGER.warning("使う値の一覧を読めません", exc_info=error)
        return []
    places = {
        str(Path(one[key]).resolve()): str(one["id"])
        for one in entries for key in ("copied_from", "path")
        if isinstance(one.get(key), str)
    }
    values = []
    for row in rows:
        found = None if row["bundle"] is None else places.get(
            str(Path(row["bundle"]).resolve())
        )
        values.append({
            "name": row["name"], "formula": row["formula"],
            "bundle_id": found, "reason": row["reason"],
            "current": found is not None and found == str(entry["id"]),
        })

    return values
