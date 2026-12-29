"""
推論しなかった件の理由を数え, 結果の先頭に出す文にする関数

理由は ML-Inference が予測の表の reason の列に, 1 件ごとに書く文. 表を探さなく
ても, 何を直して渡し直せばよいかが分かるように, 多い順にまとめる
"""
from collections import Counter
from typing import Any

import pandas as pd

# 先頭に出す理由の種類の数 (多い順). これを超えた分は件数だけを言う
SHOWN = 3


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
