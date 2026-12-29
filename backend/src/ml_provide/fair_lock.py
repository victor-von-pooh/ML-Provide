"""
待っている順に渡す鍵

threading.Lock は, 放してすぐ取り直すと, 待っているほかの処理より先に取れることがあ
る. 長い処理が 1 件ごとに鍵を譲るときに, 待っている処理が必ず先に進めるようにする
"""
import threading
from collections import deque


class FairLock:
    """threading.Lock と同じ使い方の, 待っている順に渡す鍵"""

    def __init__(self) -> None:
        self.guard = threading.Condition()
        # 取りに来た順の並び (先頭が, 鍵を持っている処理)
        self.turns: deque[object] = deque()

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        """
        自分の番まで待って, 鍵を取る関数

        Parameters
        ----------
        blocking: bool = True
            待つか (待たなければ, すぐに取れるときだけ取る)
        timeout: float = -1
            待つ秒の上限 (負なら, いつまでも待つ)

        Returns
        ----------
        taken: bool
            取れたか
        """
        turn = object()
        limit = 0 if not blocking else None if timeout < 0 else timeout
        with self.guard:
            self.turns.append(turn)
            taken = self.guard.wait_for(
                lambda: self.turns[0] is turn, timeout=limit
            )
            if not taken:
                self.turns.remove(turn)

        return taken

    def release(self) -> None:
        """
        鍵を放し, 次に待っている処理に渡す関数

        Parameters
        ----------
        None

        Returns
        ----------
        None
        """
        with self.guard:
            self.turns.popleft()
            self.guard.notify_all()

    def locked(self) -> bool:
        """
        誰かが鍵を持っているかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        locked: bool
            持っていれば True
        """
        return bool(self.turns)

    def __enter__(self) -> bool:
        return self.acquire()

    def __exit__(self, *_: object) -> None:
        self.release()
