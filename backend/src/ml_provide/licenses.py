"""
推論パッケージが使う既製の重みのライセンスを, 画面に出す形で集める

重みごとのまとめ (分からない理由, 確認の手順, クレジットの例) は ML-Inference の
weight_licenses が作る. ここでは分類の名前 (ML-ModelControl の
LICENSE_STATUS_NAMES) を足し, 段をつないだ推論では全ての段の重みを集める
"""

from collections.abc import Iterable
from typing import Any

import ml_inference
from ml_modelcontrol import LICENSE_STATUS_NAMES


def named_license(entry: dict[str, Any]) -> dict[str, Any]:
    """
    重みのライセンスのまとめ 1 つに, 分類の名前を足す関数

    Parameters
    ----------
    entry: dict[str, Any]
        ML-Inference の weight_licenses の 1 つ

    Returns
    ----------
    named: dict[str, Any]
        status_name (画面に出す分類の名前) を足したもの
    """
    # 知らない分類は分からないものの名前
    status = str(entry.get("status"))
    named = {
        **entry,
        "status_name": LICENSE_STATUS_NAMES.get(
            status, LICENSE_STATUS_NAMES["unknown"]
        ),
    }

    return named


def named_licenses(entries: Any) -> list[dict[str, Any]]:
    """
    説明の licenses の全てに, 分類の名前を足す関数

    Parameters
    ----------
    entries: Any
        説明の licenses (無い古い説明は None)

    Returns
    ----------
    named: list[dict[str, Any]]
        分類の名前を足したまとめ (辞書でないものは除く)
    """
    # キャッシュした古い説明には licenses が無い
    named = [
        named_license(entry) for entry in entries or []
        if isinstance(entry, dict)
    ]

    return named


def bundle_licenses(
    bundles: Iterable[ml_inference.Bundle],
) -> list[dict[str, Any]]:
    """
    推論に使った推論パッケージの既製の重みのライセンスを集める関数

    Parameters
    ----------
    bundles: Iterable[ml_inference.Bundle]
        推論に使った推論パッケージ (段をつないだ推論は 1 段目からの全ての段)

    Returns
    ----------
    entries: list[dict[str, Any]]
        重みごとのまとめに分類の名前を足したもの. 同じ重み (名前, ノード,
        学習した重みの元か) は 1 つだけ
    """
    # 段の順に集め, 前の段と同じ重みは除く
    entries: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for bundle in bundles:
        for entry in ml_inference.weight_licenses(bundle.info):
            key = (entry.get("name"), entry.get("node"), entry.get("trained"))
            if key in seen:
                continue
            seen.add(key)
            entries.append(named_license(entry))

    return entries
