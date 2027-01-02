"""
推論したフォルダに, 外のファイルを指すリンクを並べていたときの, 件のファイルの場所

リンクの先も読む設定で学習した推論パッケージの結果だけで使う. 推論のときに読んだ
ファイルを, 画面でも聞くか見るかできるようにするため
"""
from pathlib import Path
from typing import Any, Optional

from ml_eda.frames import frame_file
from ml_eda.loaders import option_flag

# 外を指すリンクの先も読む, 読み込みの設定 (ML-EDA の名前)
FOLLOW_LINKS = "follow_links"


def follows_links(meta: dict[str, Any]) -> bool:
    """
    外を指すリンクの先も読んだ結果かを返す関数

    推論パッケージが持つ設定だけを信じる. 推論を頼むときに足した設定では, 推論した
    データの場所の外を画面に出さない

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (grouping に推論パッケージの設定の写し)

    Returns
    ----------
    follows: bool
        推論パッケージの設定がリンクの先も読み, 推論のときに止めていなければ True
    """
    kept = (meta.get("grouping") or {}).get(FOLLOW_LINKS) is True
    follows = kept and option_flag(
        meta.get("options") or {}, FOLLOW_LINKS, True
    )

    return follows


def linked_file(
    root: Path, given: str, suffixes: tuple[str, ...]
) -> Optional[Path]:
    """
    推論したフォルダの中の場所を, リンクをたどらずに確かめて返す関数

    Parameters
    ----------
    root: Path
        推論したフォルダ
    given: str
        結果の表の件の場所 (フォルダからの場所. 後ろに区間の秒が付くことがある)
    suffixes: tuple[str, ...]
        件の種類の拡張子

    Returns
    ----------
    path: Optional[Path]
        フォルダの中の場所 (リンクのまま). 絶対の場所か .. を含む場所, 拡張子が違う
        場所, ファイルの無い場所は None
    """
    spot = frame_file(Path(given))
    if spot.anchor or ".." in spot.parts:
        return None
    path: Path = root / spot
    if spot.suffix.lower() not in suffixes or not path.is_file():
        return None

    return path
