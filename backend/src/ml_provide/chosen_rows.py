"""
結果の行を, 結論が選んだ行に絞り, 判断に使った値で並べ, 行の題を決める関数

課題の結論 (「150 本のうち 30 本を読む。」) を見た人が, その 30 本はどれかを
すぐ見られるようにするためのもの (docs/DESIGN.md の「選ばれた行と題の列」)
"""

import re
import warnings
from collections.abc import Iterable
from typing import Any, Optional

import numpy as np
import pandas as pd

# 種類の列とみなす, 違う値の数の上限と, 行の数に対する割合の上限 (5% 未満.
# 分野やプランのような種類の列を題にしないため. 全ての値が違う列は種類の列
# でない)
CATEGORY_COUNT = 20
CATEGORY_SHARE = 0.05

# 題の列を決めるときに見る, 先頭の行の数 (呼び出しのたびに全ての行を読まない
# ため)
TITLE_ROWS = 200

# 日付の列とみなす, 日付として読める値の割合の下限
DATE_SHARE = 0.9

# 日付の形 (2026-12-03, 2026/12/3 など)
DATE_TEXT = re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}")

# ID の列とみなす列の名前 (id, user_id, user id, 会員ID, 論文番号 など. width
# や paid のように id で終わるだけの語は含めない)
ID_NAME = re.compile(r"(^|[_\s])[iI][dD]$|ID$|番号$")


def acting_flags(column: pd.Series) -> pd.Series:
    """
    意思決定の行動の列 (action) を, 行動する行かの真偽値にする関数

    選ぶ意思決定と振り分ける意思決定は真偽値, 量を決める意思決定は数の値
    なので, 真か 0 より大きい数を行動する行とする (ML-Inference の summary の
    acting と同じ数え方). 決めなかった行 (欠けた値) は行動しない

    Parameters
    ----------
    column: pd.Series
        行動の列

    Returns
    ----------
    flags: pd.Series
        行動する行か (列と同じ index)
    """
    # 真偽値は 1 と 0 に, 数はそのまま, 他は欠けた値 (NumPy の型も同じ)
    def amount(value: Any) -> float:
        if isinstance(value, (bool, np.bool_)):
            return float(value)
        if isinstance(value, (int, float, np.integer, np.floating)):
            return float(value)
        return float("nan")

    numbers = pd.to_numeric(column.map(amount), errors="coerce")
    flags = numbers.fillna(0.0) > 0

    return flags


def is_date_text(values: pd.Series) -> bool:
    """
    文字の列が日付の列かを返す関数

    9 割以上の値が日付の形 (2026-12-03 など) か, pandas で日付として読める
    なら日付の列

    Parameters
    ----------
    values: pd.Series
        欠けた値を除いた文字の値

    Returns
    ----------
    dated: bool
        日付の列か
    """
    # 形で見て, 当たらなければ pandas で読む (読めない値の警告は出さない)
    if values.str.match(DATE_TEXT).mean() >= DATE_SHARE:
        return True
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    dated = bool(parsed.notna().mean() >= DATE_SHARE)

    return dated


def score_column(
    meta: dict[str, Any], columns: Iterable[str]
) -> Optional[str]:
    """
    結論の判断に使った値の列を返す関数

    選ぶ意思決定は行動した場合の見込みの得 (gain_if_acted), 振り分ける意思
    決定は当たりの確率 (p:<当たり>), 量を決める意思決定は決めた量 (action).
    意思決定の無い結果と, 列が表に無い結果は None

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    columns: Iterable[str]
        表の列の名前

    Returns
    ----------
    column: Optional[str]
        列の名前 (無ければ None)
    """
    # 意思決定の型ごとに, 行動する行を選ぶときに比べた値
    decided = (meta.get("decision") or {}).get("decision") or {}
    kind = decided.get("type")
    names = set(columns)
    candidates = {
        "select": ["gain_if_acted", f"p:{decided.get('positive')}"],
        "triage": [f"p:{decided.get('positive')}"],
        "quantity": ["action"],
    }.get(str(kind), [])
    column = next((name for name in candidates if name in names), None)

    return column


def is_category(values: pd.Series) -> bool:
    """
    文字の列が種類の列かを返す関数

    全ての値が違う列は種類の列でない. それ以外は, 違う値が 20 個以下で行の
    数の半分以下か, 違う値が行の数の 5% 未満なら種類の列 (行の少ない表で,
    題が 1 つ重なるだけで種類の列にしないため)

    Parameters
    ----------
    values: pd.Series
        欠けた値を除いた全ての行の値

    Returns
    ----------
    category: bool
        種類の列か
    """
    # 違う値の数と行の数を比べる
    count = int(values.nunique())
    rows = len(values)
    category = count < rows and (
        (count <= CATEGORY_COUNT and count <= rows / 2)
        or count < CATEGORY_SHARE * rows
    )

    return category


def title_text(value: Any) -> Optional[str]:
    """
    題の値を文字にする関数 (欠けた値は None, 整数で表せる数は整数の形)

    ID の整数の列に欠けた値があると, 列が小数の型になり「184.0」と出る
    ため, 整数で表せる値は整数で書く

    Parameters
    ----------
    value: Any
        題の列の値

    Returns
    ----------
    text: Optional[str]
        文字 (欠けた値は None)
    """
    # 小数の型の整数は整数の形に
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    text = str(value)

    return text


def title_column(
    frame: pd.DataFrame, meta: dict[str, Any], skipped: Iterable[str]
) -> Optional[str]:
    """
    行の題に使う列を決める関数

    データの文字の列から, 文字の数の平均が一番短い列を選ぶ (論文なら要旨で
    なく題). 種類の列 (is_category), 日付の列, 文字の数が全て同じ列 (符号の
    ように題にならない列), ID の列は選ばない. 文字の列が無ければ ID の列
    (前処理で外した ID の列を戻したもの, 次に名前が id や番号で終わり, 値が
    行ごとに違う列). どちらも無ければ None. API を呼ぶたびに全ての行を
    読まないように, 先頭の 200 行で候補を絞り, 残った列だけ全ての行で種類の
    列かを数える. 先頭の 200 行が全て欠けた列は候補にならない

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (絞る前の全ての行)
    meta: dict[str, Any]
        result.yaml の中身
    skipped: Iterable[str]
        データの列でない列 (行の位置, 予測と判断の列)

    Returns
    ----------
    column: Optional[str]
        列の名前 (無ければ None)
    """
    # 予測と判断の列, 種類ごとの確率の列, ID の列は文字の列の候補にしない.
    # 文字の型でない列は値を見ずに飛ばす
    ids = [str(name) for name in
           ((meta.get("ids") or {}).get("columns") or [])]
    left = set(skipped) | set(ids)
    data = [name for name in frame.columns
            if name not in left and not str(name).startswith("p:")]
    head = frame.head(TITLE_ROWS)
    best: Optional[tuple[float, str]] = None
    for name in data:
        if ID_NAME.search(str(name)) or not (
            pd.api.types.is_object_dtype(head[name])
            or pd.api.types.is_string_dtype(head[name])
        ):
            continue
        values = head[name].dropna()
        if values.empty or not values.map(
            lambda value: isinstance(value, str)
        ).all():
            continue
        lengths = values.str.len()
        if (len(values) > 1 and lengths.nunique() == 1) or is_date_text(
            values
        ):
            continue
        # 種類の列かは, 先頭で残った列だけ全ての行で数える (先頭に偏った値
        # だけで決めないため)
        if is_category(frame[name].dropna()):
            continue
        length = float(lengths.mean())
        if best is None or length < best[0]:
            best = (length, name)
    if best is not None:
        return best[1]

    # 文字の列が無ければ ID の列
    for name in ids:
        if name in frame.columns:
            return name
    column = next((name for name in data
                   if ID_NAME.search(str(name))
                   and frame[name].notna().all()
                   and frame[name].is_unique), None)

    return column
