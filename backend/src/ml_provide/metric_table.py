"""
指標の表 (ML-Quest の METRICS) から, 結論の文に出す指標の名前と向き, 画面に出す向きと意味の文を引く

問題の設定と学習・評価の段階と同じ表を読み, 同じ指標を段階をまたいで同じ
名前, 向き, 意味で読めるようにする (docs/DESIGN.md の「指標の名前, 向き, 意味の文」)
"""

from functools import cache
from typing import Any, Literal, Optional

import ml_quest

# 指標の向き (大きいほど良いか小さいほど良いか)
Better = Literal["higher", "lower"]

# 推論の結果を正解と比べるときに数える指標 (量は MAE, 分類は accuracy.
# 数え方はこのリポジトリが決めるのでキーはここに置き, 名前と向きは表から引く)
AMOUNT_METRIC = "mae"
CLASS_METRIC = "accuracy"


def table_key(metric: str) -> str:
    """
    指標の名前から, 分割の前置きを除き, 別名を読み替えた表の値を返す関数

    Parameters
    ----------
    metric: str
        指標の名前 (valid/mae のように分割が付けば最後の / の後で引く)

    Returns
    ----------
    key: str
        表の値 (METRIC_ALIASES の別名は読み替えた先)
    """
    plain = metric.rsplit("/", 1)[-1]
    key = str(ml_quest.METRIC_ALIASES.get(plain, plain))

    return key


@cache
def table_directions() -> dict[str, Better]:
    """
    指標の表の値から, 向きへの辞書を返す関数

    同じ値の行で向きが食い違う値と, 向きの無い other は除く (表から
    1 つに決まらない向きで判定しないため). 表は動いている間に変わらない
    ので 1 回だけ作る (呼ぶ側は返した辞書を書き換えない)

    Parameters
    ----------
    None

    Returns
    ----------
    directions: dict[str, Better]
        METRICS の値から, higher か lower への辞書
    """
    found: dict[str, set[Any]] = {}
    for item in ml_quest.METRICS:
        found.setdefault(item["value"], set()).add(item.get("better"))
    directions: dict[str, Better] = {}
    for value, betters in found.items():
        if betters == {"higher"}:
            directions[value] = "higher"
        elif betters == {"lower"}:
            directions[value] = "lower"

    return directions


def metric_directions() -> dict[str, Better]:
    """
    画面に渡す指標の向きの辞書を返す関数

    table_directions の値に, 別名 (METRIC_ALIASES) を読み替えた先の向きを
    足す (画面は別名でもそのまま引くため). 向きの無い指標は入れない

    Parameters
    ----------
    None

    Returns
    ----------
    directions: dict[str, Better]
        METRICS の値と別名から, higher か lower への辞書
    """
    directions = dict(table_directions())
    for alias, value in ml_quest.METRIC_ALIASES.items():
        if value in directions:
            directions[str(alias)] = directions[value]

    return directions


def metric_name(metric: str) -> str:
    """
    結論の文に出す指標の名前を, 指標の表から引く関数

    Parameters
    ----------
    metric: str
        指標の名前 (別名と分割の前置きは読み替えてから引く)

    Returns
    ----------
    name: str
        METRIC_NAMES の名前. 表に無ければ元の名前のまま
    """
    name = str(ml_quest.METRIC_NAMES.get(table_key(metric), metric))

    return name


def spaced_name(metric: str, lead: bool = True) -> str:
    """
    指標の名前を, 文の中に置く形にして返す関数

    空白の決め方は ML-Quest の verdict.spaced と particle_ready と同じ
    (英数字で始まる名前は前に, 終わる名前は後ろに空白を置く). 呼ぶ側は
    名前の前後に空白を書かない

    Parameters
    ----------
    metric: str
        指標の名前 (metric_name で表の名前を引く)
    lead: bool = True
        前に空白を置いてよいか (文の頭と,「、」や「(」の直後では False)

    Returns
    ----------
    text: str
        前後に要るだけの空白を置いた名前
    """
    name = metric_name(metric)
    text = name
    if lead and name[:1].isascii():
        text = " " + text
    if name[-1:].isascii():
        text += " "

    return text


def metric_better(metric: str) -> Optional[Better]:
    """
    指標の向きを, 指標の表から引く関数

    Parameters
    ----------
    metric: str
        指標の名前 (別名と分割の前置きは読み替えてから引く)

    Returns
    ----------
    better: Optional[Better]
        表の向き. 表に無いか向きが 1 つに決まらなければ None
    """
    better = table_directions().get(table_key(metric))

    return better


def beats(metric: str, value: float, base: float) -> bool:
    """
    指標の値が比べる値を表の向きで上回るかを返す関数

    Parameters
    ----------
    metric: str
        指標の名前 (表に向きのある指標)
    value: float
        モデルの値
    base: float
        比べる値 (相手の値やでたらめに選んだ場合の値)

    Returns
    ----------
    beaten: bool
        表の向きで上回れば True. 同じ値は False

    Raises
    ----------
    ValueError
        表に向きの無い指標のとき (比べる指標を誤って渡した作りの誤り)
    """
    better = metric_better(metric)
    if better is None:
        raise ValueError(f"指標の表に {metric} の向きがありません")
    beaten = value > base if better == "higher" else value < base

    return beaten


def inflated_word(metric: str) -> str:
    """
    学習に使った件が混ざったときに, 指標の値がどちらにずれるかの語を返す
    関数 (良く見える向き. 表の向きから決める)

    Parameters
    ----------
    metric: str
        指標の名前 (表に向きのある指標)

    Returns
    ----------
    word: str
        大きいほど良い指標は「高く」, 小さいほど良い指標は「小さく」
    """
    word = "高く" if beats(metric, 1.0, 0.0) else "小さく"

    return word


@cache
def metric_notes() -> dict[str, str]:
    """
    画面に出す指標の意味の文を, ML-Quest の metric_note で引いて返す関数

    問題の設定は渡さない (画面は役割をまたいで同じ文を出すため. 役割で
    意味の違う loss は, どの役割にも当てはまる文になる). 表は動いている
    間に変わらないので 1 回だけ作る (呼ぶ側は返した辞書を書き換えない)

    Parameters
    ----------
    None

    Returns
    ----------
    notes: dict[str, str]
        METRICS の値, METRIC_ALIASES の別名, METRIC_EXTRA_NOTES の指標から,
        意味の文への辞書 (文の無い other は除く)
    """
    # 引く指標の名前 (表の並びの順)
    keys = list(dict.fromkeys(
        [str(item["value"]) for item in ml_quest.METRICS]
        + [str(key) for key in ml_quest.METRIC_ALIASES]
        + [str(key) for key in ml_quest.METRIC_EXTRA_NOTES]
    ))
    found = {key: ml_quest.metric_note(key) for key in keys}
    notes = {key: note for key, note in found.items()
             if isinstance(note, str)}

    return notes
