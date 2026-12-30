"""
点群の 1 点ずつの値 (面の圧力や部位の番号など) を求めた結果を, 渡した点群の図の色分け
で見せる仕組み

予測は (点の数, 1 点の値の数) の配列で, 渡した点群の点と同じ順に並ぶ. 配列のままで
は, どの点の値かが分からないので, 推論したデータから点の位置を読んで組にする. 位置は
array_items と同じく, 結果に記録した場所の中だけから読む
"""
from pathlib import Path
from typing import Any, Optional

import ml_inference
import numpy as np
from ml_inference.arrays import item_shape

from ml_provide.array_items import (
    RESTORE,
    REWRITTEN,
    cell_text,
    data_row,
    happened,
    inside_source,
    result_data,
    rewritten,
)
from ml_provide.array_view import finite_range, to_cells
from ml_provide.previews import MAX_LABELS, drawn_rows, rounded_points
from ml_provide.value_units import ARRAY_FORM

# 点群の推論パッケージの種類
CLOUD_KIND = "pointcloud"

# 点の位置を読めないか, 答えと組にできない理由
GONE = (
    "点群 {given} が、推論したデータの場所 {source} の中に見つかりません (推論した"
    "後にデータが変わった可能性があります)。"
)
UNREAD = "点群 {given} を読めません。{why}"
UNPAIRED = (
    "求めた値は {values:,} 点分で、点群 {given} の点の数 {points:,} と違うので、"
    "色分けできません (推論した後にデータが変わった可能性があります)。"
)

# 複素数の値の見せ方の断り
SIZES = "複素数の値は、大きさ (絶対値) で色分けしています。"


def point_shape(bundle: ml_inference.Bundle) -> Optional[list[int]]:
    """
    点群の 1 点ずつの値を求める推論パッケージの, 1 点の値の形を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    shape: Optional[list[int]]
        1 点の値の軸 (1 つの数なら空, 3 つの値なら [3], 3 行 3 列の行列なら [3, 3]).
        点ごとの値で学習した式でないか, 答えが学習の点と同じ数だけ並んでいなければ None
    """
    if bundle.kind != CLOUD_KIND or bundle.form != ARRAY_FORM:
        return None
    recipe = getattr(bundle.dataset, "recipe", None) or {}
    columns = {
        item.get("column") for item in recipe.get("materials") or []
        if item.get("kind") == "array" and item.get("align")
    }
    info = bundle.dataset.info
    learned = item_shape(info)
    made = bundle.info["output"].get("target_shape") or []
    if not columns or not learned or len(made) != 3 or (
        list(made[:2]) != [1, learned[0]]
    ):
        return None

    # 行列の値は 1 列に並べて学習するので, 元の行と列の数を, 組の記録から戻す
    parts = int(made[2])
    records = (info.get("source") or {}).get("paired_arrays") or []
    known = {
        tuple(item["value_shape"]) for item in records
        if item["column"] in columns and item.get("value_shape")
        and np.prod(item["value_shape"]) == parts
    }
    plain = [] if parts == 1 else [parts]
    shape = [int(size) for size in known.pop()] if (
        len(known) == 1 and parts > 1
    ) else plain

    return shape


def given_points(
    meta: dict[str, Any], frame: Any, row: int,
    bundle: Optional[ml_inference.Bundle]
) -> tuple[Optional[np.ndarray], Optional[str]]:
    """
    結果の行の, 推論に渡した点群の点の位置を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    frame: Any
        結果の予測の表 (path の列に, 点群の場所)
    row: int
        行の位置 (表の中にあること)
    bundle: Optional[ml_inference.Bundle]
        推論した推論パッケージ (登録から外したか読めなければ None)

    Returns
    ----------
    found: tuple[Optional[np.ndarray], Optional[str]]
        (点の数, 3) の位置 (渡した順. 数でない位置もそのまま) と, 読めなければその理
        由. 読めても, 推論したときと同じかを確かめられなければその断り
    """
    data, reason = result_data(meta, bundle, "点群")
    if data is None:
        return None, reason
    column = data.roles.get("path", "path")
    given = cell_text(frame, column, row)
    # 推論した後に件が足されると, 行の位置の件が別の件になるので, 名前で探す
    found = data_row(data, column, given)
    source = Path(str(meta["source_path"])).expanduser()
    if found is None or not inside_source(source, given):
        gone = GONE.format(given=given or "(場所なし)", source=source)
        return None, f"{gone}{RESTORE}"
    try:
        points = np.asarray(data.load_item(found)["points"])[:, :3]
    except Exception as error:
        unread = UNREAD.format(given=given, why=happened(error))
        return None, f"{unread}{RESTORE}"
    note = REWRITTEN.format(what="点群") if rewritten(
        meta, source, given
    ) else None

    return points, note


def shown_values(
    raw: np.ndarray, part: Optional[int]
) -> np.ndarray:
    """
    点ごとの値から, 色分けに使う数を 1 つずつ取り出す関数

    Parameters
    ----------
    raw: np.ndarray
        (点の数, 1 点の値の数) の予測
    part: Optional[int]
        使う値の番号 (行列の値は行ごとに数える. None なら, 1 点の値が 1 つならその値, 2
        つ以上なら, 二乗の和の平方根)

    Returns
    ----------
    values: np.ndarray
        点ごとの数 (複素数は大きさ)

    Raises
    ----------
    ValueError
        番号が範囲の外の場合
    """
    table = np.abs(raw) if np.iscomplexobj(raw) else raw
    parts = table.shape[1]
    if part is not None and part >= parts:
        raise ValueError(
            f"1 点の値は {parts} 個なので、番号 {part} の値はありません。"
        )
    values: np.ndarray = np.linalg.norm(table, axis=1) if (
        part is None and parts > 1
    ) else table[:, part or 0]

    return values


def number_counts(values: np.ndarray) -> Optional[list[dict[str, int]]]:
    """
    種類の番号とみなせる値の, 番号ごとの点の数を返す関数

    Parameters
    ----------
    values: np.ndarray
        点ごとの数 (数でない値は数えない)

    Returns
    ----------
    labels: Optional[list[dict[str, int]]]
        label と count (番号の小さい順). 整数でない値があるか, 番号が多すぎて色で見分
        けられなければ None (大きさのある値として色分けする)
    """
    known = values[np.isfinite(values)]
    if not known.size or (known != np.round(known)).any():
        return None
    found, counts = np.unique(known.astype(np.int64), return_counts=True)
    labels = [
        {"label": int(label), "count": int(count)}
        for label, count in zip(found, counts, strict=True)
    ] if len(found) <= MAX_LABELS else None

    return labels


def point_view(
    meta: dict[str, Any], frame: Any, row: int,
    bundle: Optional[ml_inference.Bundle], raw: np.ndarray,
    part: Optional[int]
) -> dict[str, Any]:
    """
    1 件の点ごとの値を, 点群の図の色分けで見せる形にする関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (point_shape は 1 点の値の形)
    frame: Any
        結果の予測の表
    row: int
        行の位置
    bundle: Optional[ml_inference.Bundle]
        推論した推論パッケージ
    raw: np.ndarray
        (点の数, 1 点の値の数) の予測
    part: Optional[int]
        色分けに使う値の番号 (shown_values を参照)

    Returns
    ----------
    view: dict[str, Any]
        shape (1 点の値の形), points (描く点の位置. 位置を読めなければ None), values
        (描く点の値. 数でなければ None), low と high (全ての点の最小と最大. 数の値が無け
        れば None), labels (種類の番号とみなせる値なら, 番号ごとの点の数. ほかは None),
        total (予測の点の数), lost (位置が数でないので描けない点の数), note (位置を読め
        ない理由か断り)

    Raises
    ----------
    ValueError
        番号が範囲の外の場合
    """
    values = shown_values(raw, part)
    low, high = finite_range(values)
    points, note = given_points(meta, frame, row, bundle)
    if points is not None and len(points) != len(raw):
        unpaired = UNPAIRED.format(
            values=len(raw), points=len(points),
            given=cell_text(frame, "path", row)
        )
        points, note = None, f"{unpaired}{RESTORE}"
    if np.iscomplexobj(raw):
        note = f"{SIZES}{note or ''}"
    rows = np.arange(0) if points is None else drawn_rows(points)
    view = {
        "shape": meta["point_shape"],
        "points": None if points is None else rounded_points(points[rows]),
        "values": to_cells(values[rows]),
        "low": low, "high": high,
        # (2 つ以上の値をまとめた大きさは, 整数でも番号ではない)
        "labels": None if part is None and raw.shape[1] > 1 else (
            number_counts(values)
        ),
        "total": len(raw), "lost": 0 if points is None else int(
            (~np.isfinite(points).all(axis=1)).sum()
        ),
        "note": note or None,
    }

    return view
