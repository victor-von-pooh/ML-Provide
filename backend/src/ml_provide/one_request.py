"""
1 回の要求の間だけ, 同じ計算の答えを使い回す仕組み

進みを 1 件読む間に, 同じファイルと同じ場所を何度も調べる. 途中のフォルダの
リンクの張り替えのように, 変わったことを安く確かめられないものがあるので,
要求をまたいでは残さない (古い値を返さないため)
"""

import os
import stat
from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Optional, TypeVar

Answer = TypeVar("Answer")

# 今の要求の中で出した答え (one_request の外では None で, 何も残さない)
ANSWERS: ContextVar[Optional[dict[Hashable, Any]]] = ContextVar(
    "ml_provide_answers", default=None
)


@contextmanager
def one_request() -> Iterator[None]:
    """
    中にいる間だけ, once と real_place の答えを残す関数

    読むだけの要求で使う (書いた後に前の答えを使わないため)

    Parameters
    ----------
    None

    Returns
    ----------
    iterator: Iterator[None]
        with で使う. 抜けると全ての答えを捨てる
    """
    token = ANSWERS.set({})
    try:
        yield
    finally:
        ANSWERS.reset(token)


def once(key: Hashable, make: Callable[[], Answer]) -> Answer:
    """
    1 回の要求の中で, 同じ計算を 1 回だけ行う関数

    Parameters
    ----------
    key: Hashable
        計算の名前と, 答えを決める値の組
    make: Callable[[], Answer]
        計算

    Returns
    ----------
    answer: Answer
        計算の答え (one_request の外では毎回計算する. 例外は残さない).
        同じものを何度も返すので, 受け取った側で書き換えない
    """
    answers = ANSWERS.get()
    if answers is None:
        return make()
    if key not in answers:
        answers[key] = make()
    answer: Answer = answers[key]

    return answer


def real_place(place: Path) -> Path:
    """
    Path.resolve と同じ実際のパスを返す関数

    推論パッケージの場所は上のフォルダのほとんどが同じなので, 1 回の要求の
    中では, 一度調べたフォルダを調べ直さない

    Parameters
    ----------
    place: Path
        場所 (無くてもよい)

    Returns
    ----------
    real: Path
        リンクを全てたどった場所. 循環したリンクなどの例外も Path.resolve と
        同じ
    """
    # 上のフォルダから順に直せない場所は, 標準の直し方
    answers = ANSWERS.get()
    parts = place.parts
    if answers is None or os.name != "posix" or ".." in parts or (
        not place.is_absolute()
    ):
        return place.resolve()

    text, real = "", ""
    try:
        for name in parts[1:]:
            text = f"{text}/{name}"
            key = ("real_place", text)
            if key not in answers:
                answers[key] = real_child(text, f"{real}/{name}")
            real = answers[key]
    except (RuntimeError, ValueError):
        # 途中のフォルダでなく, 渡した場所の例外にする
        return place.resolve()

    return Path(real or "/")


def real_child(text: str, child: str) -> str:
    """
    上のフォルダを直した後の場所を, 最後の名前まで直す関数

    Parameters
    ----------
    text: str
        元の場所
    child: str
        上のフォルダを実際のパスに直した場所

    Returns
    ----------
    real: str
        実際のパス. 最後の名前がリンクでなければ child のまま (調べられない
        場所も, Path.resolve と同じくリンクでないとみなす)
    """
    try:
        linked = stat.S_ISLNK(os.lstat(child).st_mode)
    except OSError:
        linked = False
    real = str(Path(text).resolve()) if linked else child
    # (根を指すリンクは, 下の名前を足せるように空にする)
    real = "" if real == "/" else real

    return real
