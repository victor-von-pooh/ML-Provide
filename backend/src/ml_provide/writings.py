"""
言語モデルに全ての件を書かせる処理を, 裏で動かすための記録

1 件に 1 秒ほどかかるので, 件数の多いファイルは数分から数時間かかる. 画面を離れて
も書き続け, 進みを見て途中で止められるようにする
"""
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import pandas as pd
from ml_inference.language import STOPPED


class NothingWritten(Exception):
    """1 件も書かないうちに止められたので, 結果を残さない合図"""


class Writing:
    """
    裏で書かせている処理 1 つ

    count は書き終えた件の数, total は書く件の数 (モデルを読み込むまでは None),
    spent は 1 件目を書き始めてからの秒 (ほかの推論を待った時間を除く), stopping
    は止めるように頼まれたか, running は動いているか, result は残した結果の id,
    error は書けなかった理由
    """

    def __init__(self, source: str):
        self.source = source
        self.count = 0
        self.total: Optional[int] = None
        self.spent = 0.0
        self.stopping = False
        self.running = True
        self.result: Optional[str] = None
        self.error: Optional[str] = None
        self.began = 0.0
        self.waited = 0.0

    def told(
        self, count: int, total: int,
        give_way: Optional[Callable[[], None]] = None
    ) -> bool:
        """
        書き終えた件の数を受け取り, 続けて書かせるかを返す関数

        Parameters
        ----------
        count: int
            書き終えた件の数
        total: int
            書く件の数
        give_way: Optional[Callable[[], None]] = None
            次の件の前に, ほかの推論を先に通す関数 (省けば, 続けて書く)

        Returns
        ----------
        goes_on: bool
            続けて書かせるなら True

        Raises
        ----------
        NothingWritten
            1 件も書かないうちに止められた場合
        """
        now = time.perf_counter()
        # (GPU で書けないときは, CPU で初めから書き直す)
        if count == 0:
            self.began, self.waited = now, 0.0
        self.count, self.total = count, total
        self.spent = now - self.began - self.waited
        if count < total and give_way is not None:
            give_way()
            self.waited += time.perf_counter() - now
        if self.stopping and count == 0:
            raise NothingWritten

        return not self.stopping

    def each(self) -> Optional[float]:
        """
        1 件を書くのにかかった秒を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        seconds: Optional[float]
            書き終えた件の平均の秒 (1 件も書き終えていなければ None)
        """
        seconds = self.spent / self.count if self.count else None

        return seconds

    def view(self) -> dict[str, Any]:
        """
        進みを, 画面に返す形にする関数

        Parameters
        ----------
        None

        Returns
        ----------
        view: dict[str, Any]
            running, stopping, count, total, source, result, error と, 残りの件に
            かかる秒の見込み left (1 件も書き終えていなければ None)
        """
        seconds = self.each()
        left = (
            None if seconds is None or self.total is None
            else round(seconds * (self.total - self.count), 1)
        )
        view = {
            "running": self.running, "stopping": self.stopping,
            "count": self.count, "total": self.total, "left": left,
            "source": self.source, "result": self.result,
            "error": self.error,
        }

        return view


# 裏で書かせている処理と, 終わって結果をまだ開いていない処理. 保存場所と推論パッ
# ケージの id から引く
WRITINGS: dict[tuple[Path, str], Writing] = {}


def is_writing() -> bool:
    """
    裏で書かせている途中かを返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    writing: bool
        動いている処理が 1 つでもあれば True
    """
    writing = any(job.running for job in list(WRITINGS.values()))

    return writing


def stop_writing(home: Path, bundle_id: str) -> None:
    """
    裏で書かせている処理に, 書いている 1 件が終わったら止めるように頼む関数

    Parameters
    ----------
    home: Path
        保存場所
    bundle_id: str
        推論パッケージの id

    Returns
    ----------
    None
    """
    job = WRITINGS.get((home, bundle_id))
    if job is not None:
        job.stopping = True


def stopped_count(frame: pd.DataFrame) -> int:
    """
    途中で止めたので書かなかった件の数を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        言語モデルの予測の表

    Returns
    ----------
    count: int
        件の数
    """
    count = int((frame["reason"] == STOPPED).sum())

    return count
