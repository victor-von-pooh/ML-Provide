"""
推論パッケージの種類から, 段をつなぐ推論の段に使えるかと, 画面で読み方を
決められるかを決める

設計は docs/DESIGN.md の「15. 段に分けた問題の推論」の「ファイルの読み方」
"""
import ml_inference

# 画面で読み方を決められる学習のデータの種類 (表に整える設定で読むもの)
READABLE_KINDS = ("table", "timeseries")


def column_bundle(bundle: ml_inference.Bundle) -> bool:
    """
    表の列を予測する推論パッケージかを返す関数

    段をつなぐ推論の段に使えるのは, これだけ (異常スコア, 効果, 値段,
    需要, 検索, ノイズだけの推論パッケージは除く)

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    column: bool
        表の列を予測する推論パッケージか
    """
    column = bool(bundle.column_output) and not any((
        bundle.from_anomaly, bundle.from_uplift, bundle.from_price,
        bundle.from_demand, bundle.from_search, bundle.from_noise
    ))

    return column


def readable_bundle(bundle: ml_inference.Bundle) -> bool:
    """
    推論パッケージ 1 つの画面で, 推論するファイルの読み方を決められるかを
    返す関数

    表の列を予測する推論パッケージのうち, 学習のデータが表か時系列のもの
    だけ (画像や文の列の予測は, 表に整える設定で読まないため)

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    readable: bool
        読み方を決められるか
    """
    kind = bundle.dataset.info.get("kind") if bundle.dataset else None
    readable = column_bundle(bundle) and kind in READABLE_KINDS

    return readable
