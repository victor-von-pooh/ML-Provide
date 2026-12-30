"""
長さの違う配列をそろえて学習した推論パッケージの結果で, 1 件の配列から, 渡したファイ
ルにあった所だけを取り出す関数

学習で 1 件を 300 コマにそろえたモデルでは, 推論のときの読み込みも, 200 コマの件の後
ろを埋め, 400 コマの件を 300 コマに切る. 埋めた所は渡したファイルに無く, 書き出した予
測にも無いので, 並べる前に除く. そろえ方は ML-EDA の読み込みの記録にある
"""
from typing import Any, Optional

import ml_eda
import numpy as np
import pandas as pd

# 切った件で残した位置の呼び方 (ML-EDA の length_cut)
PLACES = {"start": "先頭", "center": "真ん中"}

# 切った件で, 一部だけを並べていることの断り
PART_NOTES = {
    "input": "入力の長さは {count:,} なので、答えに使った{place}の {size:,} だけを"
             "並べています。",
    "target": "正解の長さは {count:,} なので、予測のある{place}の {size:,} だけを"
              "並べています。",
}


def fitted_side(side: Optional[dict[str, Any]]) -> dict[str, Any]:
    """
    配列の説明から, 長さのそろえ方を返す関数

    Parameters
    ----------
    side: Optional[dict[str, Any]]
        読み込みの記録の, 1 種類の配列の説明 (無ければ None)

    Returns
    ----------
    fitted: dict[str, Any]
        axis (元の並びの軸の番号), length, cut, column (元の長さの列). 長さをそろえ
        ていなければ空
    """
    fitted: dict[str, Any] = (side or {}).get("fitted") or {}

    return fitted


def fitted_axis(side: dict[str, Any]) -> int:
    """
    長さをそろえた軸の, (チャンネル, 空間...) の並びでの番号を返す関数

    Parameters
    ----------
    side: dict[str, Any]
        fitted_side が空でない, 配列の説明

    Returns
    ----------
    axis: int
        軸の番号
    """
    # 元の並びでチャンネルが先頭に無い配列は, 読むときに軸を先頭に 1 つ足すか移す
    axis: int = fitted_side(side)["axis"] + int(side["channel_axis"] != 0)

    return axis


def own_part(
    data: ml_eda.Data, key: str, row: Optional[int], item: np.ndarray
) -> tuple[np.ndarray, Optional[int]]:
    """
    読んだ 1 件から, 埋めた所を除く関数

    Parameters
    ----------
    data: ml_eda.Data
        推論のときと同じ読み込みで読んだデータ
    key: str
        配列の種類 (input か target)
    row: Optional[int]
        データの行の位置 (分からなければ None)
    item: np.ndarray
        (チャンネル, 空間...) の 1 件

    Returns
    ----------
    found: tuple[np.ndarray, Optional[int]]
        ファイルにあった所だけの配列と, 学習でそろえた長さに切った件なら元の長さ (切
        っていなければ None). 長さをそろえていないデータでは, 渡したもの
    """
    side = (data.source.get("arrays") or {}).get(key) or {}
    fitted = fitted_side(side)
    if not fitted or row is None:
        return item, None
    count = pd.to_numeric(
        data.frame[fitted["column"]], errors="coerce"
    ).iloc[row]
    if not np.isfinite(count):
        return item, None
    part = item[(slice(None),) * fitted_axis(side) + (slice(int(count)),)]

    return part, int(count) if count > fitted["length"] else None


def answered_part(
    data: ml_eda.Data, truth: np.ndarray, prediction: np.ndarray
) -> np.ndarray:
    """
    正解の配列から, 予測のある所だけを取り出す関数

    Parameters
    ----------
    data: ml_eda.Data
        推論のときと同じ読み込みで読んだデータ
    truth: np.ndarray
        (チャンネル, 空間...) の, 学習と同じ長さと格子の正解
    prediction: np.ndarray
        (チャンネル, 空間...) の予測 (埋めた所への答えは無い)

    Returns
    ----------
    part: np.ndarray
        そろえた軸だけを予測の長さにした正解. 長さをそろえていないデータでは, 渡し
        たもの
    """
    side = (data.source.get("arrays") or {}).get("target") or {}
    if not fitted_side(side) or truth.ndim != prediction.ndim:
        return truth
    axis = fitted_axis(side)
    part = truth[(slice(None),) * axis + (slice(prediction.shape[axis]),)]

    return part


def part_note(data: ml_eda.Data, key: str, count: Optional[int]) -> str:
    """
    切った件の一部だけを並べていることの断りを返す関数

    Parameters
    ----------
    data: ml_eda.Data
        推論のときと同じ読み込みで読んだデータ
    key: str
        配列の種類 (input か target)
    count: Optional[int]
        own_part が返す元の長さ

    Returns
    ----------
    note: str
        画面に出す文 (切っていなければ空)
    """
    if count is None:
        return ""
    fitted = fitted_side(data.source["arrays"][key])
    note = PART_NOTES[key].format(
        count=count, size=fitted["length"], place=PLACES[fitted["cut"]]
    )

    return note
