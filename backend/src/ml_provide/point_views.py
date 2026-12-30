"""
点群の 1 点ずつの値 (面の圧力や部位の番号など) を求めた結果を, 渡した点群の図の色分け
で見せる仕組み

予測は (点の数, 1 点の値の数) の配列で, 渡した点群の点と同じ順に並ぶ. 配列のままで
は, どの点の値かが分からないので, 推論したデータから点の位置を読んで組にする. 学習で正解
とそのまま比べた値を, 正解も入ったデータで推論した結果では, 正解と, 求めた値との差も, 同
じ図で見せる. 位置と正解は array_items と同じく, 結果に記録した場所の中だけから読む
"""
import importlib
import importlib.util
import math
from pathlib import Path, PurePosixPath
from typing import Any, Optional

import ml_inference
import numpy as np
from ml_inference.arrays import item_shape

from ml_provide.array_items import (
    ERROR_NAMES,
    LEARNED_NOTE,
    RESTORE,
    REWRITTEN,
    SAME_ERROR,
    cell_text,
    channel_errors,
    data_row,
    happened,
    inside_source,
    recorded_value,
    result_data,
    rewritten,
    wide,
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

# 図の色にするもの (求めた値, 正解, 求めた値と正解の差)
PREDICTION, TARGET, DIFF = "prediction", "target", "diff"

# 件と組にした正解の値を読む, ML-Inference の部品. 無い版では求めた値だけを見せる
TRUTH_READER = "ml_inference.paired_scores"

# 正解を見せられない理由
NO_SIDE = "この結果には、求めた値と見比べる正解がありません。"
NO_TARGET = "この件には正解がありません。"
LOST_TARGET = (
    "正解の値 {given} が、推論したデータの場所 {source} の中に見つかりません (推論し"
    "た後にデータが変わった可能性があります)。"
)
OTHER_TARGET = (
    "正解の値 {given} の形 {theirs} が、求めた値の形 {ours} と違うので、見比べられま"
    "せん (推論した後にデータが変わった可能性があります)。"
)
UNMATCHED = (
    "正解の値 {given} と求めた値の誤差が、推論したときに数えた誤差と合わないので、正解"
    "を見せられません (推論した後に正解が変わったか、求めた値が点の順に並んでいない可能"
    "性があります)。"
)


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


def shown_sides(meta: dict[str, Any]) -> list[str]:
    """
    結果の点群の図で, 色に選べるものを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    sides: list[str]
        求めた値. 学習で正解とそのまま比べた値の結果で, 渡したデータに正解があれば, 正解
        と差も
    """
    truth = (meta.get("formula") or {}).get("paired_truth")
    column = (meta.get("truth_metric") or {}).get("column")
    known = bool(truth and column) and (
        importlib.util.find_spec(TRUTH_READER) is not None
    )
    sides = [PREDICTION, TARGET, DIFF] if known else [PREDICTION]

    return sides


def given_target(
    meta: dict[str, Any], frame: Any, row: int,
    bundle: Optional[ml_inference.Bundle], raw: np.ndarray
) -> tuple[Optional[np.ndarray], Optional[str]]:
    """
    結果の行の, 点ごとの正解の値を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (shown_sides が正解も返すもの)
    frame: Any
        結果の予測の表 (正解の場所の列と, 比べた行の誤差の列)
    row: int
        行の位置 (表の中にあること)
    bundle: Optional[ml_inference.Bundle]
        推論した推論パッケージ (登録から外したか読めなければ None)
    raw: np.ndarray
        (点の数, 1 点の値の数) の予測

    Returns
    ----------
    found: tuple[Optional[np.ndarray], Optional[str]]
        raw と同じ形の正解 (渡した点の順) と, 出せなければその理由. 出せても, 推論した
        ときと同じかを確かめられなければその断り
    """
    column = meta["truth_metric"]["column"]
    given = cell_text(frame, column, row)
    if not given:
        return None, NO_TARGET
    data, reason = result_data(meta, bundle, "正解")
    if data is None or bundle is None:
        return None, reason
    path = data.roles.get("path", "path")
    at = data_row(data, path, cell_text(frame, path, row))
    source = Path(str(meta["source_path"])).expanduser()

    # 点群のファイルの中の値の場所は, 点群の場所の後ろに値の名前が付く
    held = any(
        inside_source(source, str(place))
        for place in (given, PurePosixPath(given).parent)
    )
    if at is None or not held or cell_text(data.frame, column, at) != given:
        lost = LOST_TARGET.format(given=given, source=source)
        return None, f"{lost}{RESTORE}"
    recorded = recorded_value(frame, "rmse", row)
    try:
        read = importlib.import_module(TRUTH_READER).read_target
        target = np.asarray(read(
            bundle.dataset, data, at, meta["formula"]["paired_truth"], True
        ))
    except Exception as error:
        # 推論したときから読めない正解は, データを戻しても読めない
        why = happened(error)
        moved = recorded is not None or rewritten(meta, source, given)
        return None, f"{why}{RESTORE}" if moved else why
    if target.shape != raw.shape or (
        np.iscomplexobj(target) != np.iscomplexobj(raw)
    ):
        other = OTHER_TARGET.format(
            given=given, theirs=" x ".join(map(str, target.shape)),
            ours=" x ".join(map(str, raw.shape))
        )
        return None, f"{other}{RESTORE}"

    # 推論のときの誤差に合わなければ, 別の値を並べることになる
    now = target_errors(raw, target, None)["rmse"]
    if recorded is not None and (now is None or not math.isclose(
        now, recorded, rel_tol=SAME_ERROR, abs_tol=1e-12
    )):
        return None, f"{UNMATCHED.format(given=given)}{RESTORE}"
    note = REWRITTEN.format(what="正解") if recorded is None and rewritten(
        meta, source, given
    ) else None

    return target, note


def target_errors(
    raw: np.ndarray, target: np.ndarray, part: Optional[int]
) -> dict[str, Optional[float]]:
    """
    1 件の, 求めた値と正解の誤差を返す関数

    Parameters
    ----------
    raw: np.ndarray
        (点の数, 1 点の値の数) の予測 (位置が数でない点は, 値も数でない)
    target: np.ndarray
        raw と同じ形の正解
    part: Optional[int]
        比べる値の番号 (None なら, 1 点の全ての値をまとめて)

    Returns
    ----------
    errors: dict[str, Optional[float]]
        rmse, mae, relative_l2 (channel_errors と同じ)
    """
    known = np.isfinite(raw).all(axis=1)
    pair = [
        (item[known] if part is None else item[known, part]).reshape(1, -1)
        for item in (raw, target)
    ]
    errors: dict[str, Optional[float]] = channel_errors(
        pair[0], pair[1], 0
    ) if known.any() else dict.fromkeys(ERROR_NAMES)

    return errors


def side_values(
    raw: np.ndarray, target: Optional[np.ndarray], part: Optional[int],
    side: str
) -> dict[str, Any]:
    """
    選んだものの点ごとの数と, その色の範囲を返す関数

    Parameters
    ----------
    raw: np.ndarray
        (点の数, 1 点の値の数) の予測
    target: Optional[np.ndarray]
        raw と同じ形の正解 (無ければ None)
    part: Optional[int]
        使う値の番号 (shown_values を参照)
    side: str
        見せるもの (shown_sides の 1 つ. 正解が無ければ求めた値だけ)

    Returns
    ----------
    colors: dict[str, Any]
        values (点ごとの数. 差は, 求めた値 − 正解. 2 つ以上の値をまとめたものと複素数
        では, 差の大きさ), low と high (求めた値と正解は, 2 つを合わせた最小と最大で,
        見比べられるように同じ範囲. 正負のある差は, 0 が真ん中になる範囲. 差の大きさは
        0 から), labels (求めた値も正解も種類の番号とみなせるときの, 番号ごとの点の数)
    """
    many = part is None and raw.shape[1] > 1
    if side == DIFF and target is not None:
        values = shown_values(wide(raw) - target, part)
        largest = finite_range(np.abs(values))[1]
        sized = many or np.iscomplexobj(raw)
        low = 0.0 if sized or not largest else -largest
        gap = {"values": values, "low": None if largest is None else low,
               "high": largest, "labels": None}

        return gap
    pair = {PREDICTION: shown_values(raw, part)}
    if target is not None:
        pair[TARGET] = shown_values(target, part)
    # (求めた値の無い, 位置が数でない点は描かないので, 正解の範囲にも数えない)
    known = np.isfinite(pair[PREDICTION])
    low_high = finite_range(np.concatenate([
        values[known] for values in pair.values()
    ]))
    # (2 つ以上の値をまとめた大きさは, 整数でも番号ではない)
    labels = {name: None if many else number_counts(values)
              for name, values in pair.items()}
    colors = {
        "values": pair[side], "low": low_high[0], "high": low_high[1],
        "labels": None if None in labels.values() else labels[side],
    }

    return colors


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
    part: Optional[int], side: str = PREDICTION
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
    side: str = PREDICTION
        色にするもの (shown_sides の 1 つ)

    Returns
    ----------
    view: dict[str, Any]
        shape (1 点の値の形), side と sides (見せているものと, 選べるもの), points (描
        く点の位置. 位置か, 選んだ正解を読めなければ None), values (描く点の値. 数で
        なければ None), low と high (色の範囲. 数の値が無ければ None), labels (種類の番
        号とみなせる値なら, 番号ごとの点の数. ほかは None), errors (この件の誤差. 正解
        を読めなければ, どれも None), total (予測の点の数), lost (位置が数でないので描
        けない点の数), note (位置か正解を読めない理由か断り)

    Raises
    ----------
    ValueError
        番号が範囲の外の場合か, 正解の無い結果で正解か差を選んだ場合
    """
    sides = shown_sides(meta)
    if side not in sides:
        raise ValueError(NO_SIDE)
    target, told = given_target(meta, frame, row, bundle, raw) if (
        len(sides) > 1
    ) else (None, None)
    lacks = side != PREDICTION and target is None
    colors = side_values(raw, target, part, PREDICTION if lacks else side)
    points, note = (None, told) if lacks else given_points(
        meta, frame, row, bundle
    )
    if points is not None and len(points) != len(raw):
        unpaired = UNPAIRED.format(
            values=len(raw), points=len(points),
            given=cell_text(frame, "path", row)
        )
        points, note = None, f"{unpaired}{RESTORE}"
    if points is not None:
        learned = target is not None and cell_text(frame, "learned", row)
        note = "".join([
            SIZES if np.iscomplexobj(raw) else "",
            LEARNED_NOTE if learned else "", note or "",
            told or "" if target is not None else "",
        ])
    rows = np.arange(0) if points is None else drawn_rows(points)
    view = {
        "shape": meta["point_shape"], "side": side, "sides": sides,
        "points": None if points is None else rounded_points(points[rows]),
        "values": to_cells(colors["values"][rows]),
        "low": colors["low"], "high": colors["high"],
        "labels": colors["labels"],
        "errors": dict.fromkeys(ERROR_NAMES) if target is None else (
            target_errors(raw, target, part)
        ),
        "total": len(raw), "lost": 0 if points is None else int(
            (~np.isfinite(points).all(axis=1)).sum()
        ),
        "note": note or None,
    }

    return view
