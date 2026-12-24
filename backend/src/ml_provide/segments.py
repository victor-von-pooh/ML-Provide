"""
時間の区間の推論パッケージ (出力の形 segments) の結果に残す設定と数
"""
from typing import Any, Optional

import pandas as pd

# 推論した行の目印 (ML-Inference の predict の status)
OK_STATUS = "ok"


def segments_meta(
    bundle: Any, frame: pd.DataFrame
) -> Optional[dict[str, Any]]:
    """
    時間の区間の結果に残す, 区間に戻した設定と区間の無い件の数を返す関数

    推論パッケージを消した後も, 結果の画面で区間の決め方を出せるように
    コピーする

    Parameters
    ----------
    bundle: Any
        読んだ推論パッケージ (ML-Inference の Bundle)
    frame: pd.DataFrame
        推論した予測の表 (1 行が 1 つの区間. 区間の無い件と推論しなかった
        件は区間の列が空の 1 行)

    Returns
    ----------
    segments: Optional[dict[str, Any]]
        classes (クラスの名前の並び), step (モデルの出力の 1 刻みの秒),
        threshold (区間にする確率の境目), min_seconds (除く短い区間と隙間の
        秒), empty (推論したのに区間が 1 つも無かった件の数). 時間の区間の
        推論パッケージでなければ None
    """
    # 区間の無い件は, 推論した行のうち区間の列が空の行 (件ごとに 1 行)
    if bundle.form != "segments":
        return None
    output = bundle.output_info
    empty = (frame["status"] == OK_STATUS) & frame["label"].isna()
    segments = {
        "classes": [str(name) for name in output["classes"]],
        "step": float(output["step"]),
        "threshold": float(output["threshold"]),
        "min_seconds": float(output["min_seconds"]),
        "empty": int(empty.sum()),
    }

    return segments
