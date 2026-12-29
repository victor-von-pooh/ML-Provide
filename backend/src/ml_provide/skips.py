"""
推論しなかった件の理由を数え, 結果の先頭に出す文にする関数

理由は ML-Inference が予測の表の reason の列に, 1 件ごとに書く文. 表を探さなく
ても, 何を直して渡し直せばよいかが分かるように, 多い順にまとめる
"""
from collections import Counter
from typing import Any, Optional

import pandas as pd

# 先頭に出す理由の種類の数 (多い順). これを超えた分は件数だけを言う
SHOWN = 3

# 先頭に出すグラフの名前の数 (表の上から). ML-Inference が答えの表に行の無いグラフを
# 言う数に合わせる. これを超えた分は枚数だけを言う
SHOWN_NAMES = 5


def skip_reasons(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """
    推論しなかった件の理由を, 多い順に数える関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (status が skipped の行の reason が理由)

    Returns
    ----------
    reasons: list[dict[str, Any]]
        理由の文 reason と件の数 count. 多い順に SHOWN 個まで (理由にファイル
        の名前が入ると件ごとに違う文になるので, 全ては残さない)
    """
    if not {"status", "reason"} <= set(frame.columns):
        return []
    texts = frame.loc[frame["status"] == "skipped", "reason"].dropna()
    counts = Counter(str(text).strip() for text in texts)
    counts.pop("", None)
    reasons = [
        {"reason": reason, "count": count}
        for reason, count in counts.most_common(SHOWN)
    ]

    return reasons


def skipped_graphs(
    frame: pd.DataFrame, formula: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    推論しなかった行のあるグラフの名前を集める関数

    頂点ごとや辺ごとの答えでは, 計算しなかったグラフの行が表に残る. 行の数だけ
    を言うと, どのグラフを直せばよいかが分からない

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表
    formula: dict[str, Any]
        書いた式の記録 (グラフの表を渡す式は tables を持ち, 答えの表の item が
        グラフの名前の列)

    Returns
    ----------
    graphs: Optional[dict[str, Any]]
        始めの SHOWN_NAMES 枚の名前 names と, 全ての枚数 count (グラフの答えで
        ないか, 名前の列か推論しなかった行が無ければ None)
    """
    column = next((item.get("item") for item in formula.get("tables") or []
                   if item.get("answer")), None)
    if not {column, "status"} <= set(frame.columns):
        return None
    texts = frame.loc[frame["status"] == "skipped", column].dropna()
    names = [str(name) for name in texts.unique()]
    graphs = {
        "names": names[:SHOWN_NAMES], "count": len(names)
    } if names else None

    return graphs


def graphs_text(meta: dict[str, Any], skipped: float) -> str:
    """
    推論しなかった件の数に続ける, グラフの名前の文を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (skipped_graphs は skipped_graphs の値)
    skipped: float
        推論しなかった件の数

    Returns
    ----------
    text: str
        括弧に入れた名前 (名前の記録の無い結果は空). 1 行が 1 枚のグラフの答え
        では, 枚数は件の数と同じなので繰り返さない
    """
    graphs = meta.get("skipped_graphs")
    if not graphs:
        return ""
    names, count = graphs["names"], int(graphs["count"])
    more = "" if count <= len(names) else (
        " など" if count == skipped else f" など {count:,} 枚"
    )
    text = f" ({'、'.join(names)}{more})"

    return text


def skip_text(meta: dict[str, Any], skipped: float, unit: str = "件") -> str:
    """
    推論しなかった件の数の文の後ろに続ける, 理由の文を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (skip_reasons は skip_reasons の値)
    skipped: float
        推論しなかった件の数
    unit: str = "件"
        件の数え方 (写真は枚, ユーザーは人)

    Returns
    ----------
    text: str
        画面に出す文 (理由の記録の無い結果は空)
    """
    kept = meta.get("skip_reasons") or []
    if not kept:
        return ""
    first = str(kept[0]["reason"]).rstrip("。")
    rest = int(skipped) - sum(int(item["count"]) for item in kept)
    if len(kept) == 1 and rest <= 0:
        return f"理由: {first}。"
    parts = "、".join(
        f"{int(item['count']):,} {unit}は「{str(item['reason']).rstrip('。')}」"
        for item in kept
    )
    text = f"理由: {parts}。"
    if rest > 0:
        text += (
            f"ほかの {rest:,} {unit}の理由は「詳しく見る」の中の表にあります。"
        )

    return text
