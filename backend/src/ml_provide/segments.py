"""
時間の区間の推論パッケージ (出力の形 segments) の結果に残す設定
"""
from typing import Any, Optional

from ml_eda.segments import segment_seconds


def segments_meta(bundle: Any) -> Optional[dict[str, Any]]:
    """
    時間の区間の結果に残す, 区間に戻した設定を返す関数

    推論パッケージを消した後も, 結果の画面で区間の決め方を出せるようにコピー
    する. 音声をそろえた秒も残す (推論でも音声の先頭からこの秒までしか見ない
    ことを結論で伝えるため)

    Parameters
    ----------
    bundle: Any
        読んだ推論パッケージ (ML-Inference の Bundle)

    Returns
    ----------
    segments: Optional[dict[str, Any]]
        classes (クラスの名前の並び), step (モデルの出力の 1 刻みの秒),
        threshold (区間にする確率の境目), min_seconds (除く短い区間と隙間の
        秒), seconds (音声をそろえた秒). 時間の区間の推論パッケージでなければ
        None
    """
    # 推論パッケージの出力の設定と, データセットのレシピのそろえた秒
    if bundle.form != "segments":
        return None
    output = bundle.output_info
    try:
        seconds: Optional[float] = segment_seconds(
            bundle.dataset.recipe.get("item_steps") or []
        )
    except ValueError:
        seconds = None
    segments = {
        "classes": [str(name) for name in output["classes"]],
        "step": float(output["step"]),
        "threshold": float(output["threshold"]),
        "min_seconds": float(output["min_seconds"]),
        "seconds": seconds,
    }

    return segments
