"""
問題のデータを, 評価に使う行と次の問題に渡す残りの行に分けて書き出す API

書き出す場所は, 呼ぶ側 (ML-Studio) が決める. 取り分けた行は後の問いでも使う
ので, 推論パッケージを消しても残るように, このアプリの保存場所には置かない.
読めるファイルと同じく場所は限らず, 起動ごとのトークンで守る
"""

import contextlib
import shutil
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import ml_inference
from fastapi import APIRouter, HTTPException, Request
from ml_inference.evaluation import path_version
from pydantic import BaseModel

from ml_provide.api import (
    USER_ERRORS,
    bundle_error,
    find_bundle,
    get_store,
    user_code_error,
)
from ml_provide.cache import read_bundle
from ml_provide.measure import data_mark, missing_columns
from ml_provide.reasons import read_reason, user_reason

router = APIRouter()

# 取り分けと, 取り分けた行に列を足すことを 1 つずつにする鍵 (大きな表でメモリ
# を使い切らないように. 同じ場所に 2 つが同時に書かないためにも要る). モデルは
# 動かさないので, 推論の鍵は取らずに, 推論を待たせない
SET_ASIDE_LOCK = threading.Lock()

# 断る理由 (画面の文)
NO_SOURCE = "取り分けるデータのファイルを指定してください。"
NO_DIRECTORY = "取り分けた行を書き出すフォルダを指定してください。"
EXISTS = "{directory} は既にあります。まだ無いフォルダを指定してください。"
INSIDE = (
    "推論パッケージのフォルダの中には書き出せません。別の場所を指定してくだ"
    "さい。"
)
UNWRITABLE = (
    "{directory} に書き出せません。書き込める場所か、名前が長すぎないか、"
    "ディスクに空きがあるかを確認してください。"
)
NO_COLUMNS = (
    "モデルが予測に使う列 ({names}) がデータに無いので、評価に使う行を取り分けら"
    "れません。学習に使ったデータと同じ列があるデータを選んでください。"
)
CHANGED = (
    "取り分けている間にデータが書き換わりました。もう一度取り分けてください。"
)
REBUILT = (
    "取り分けている間に推論パッケージが作り直されたか、消されました。もう一度"
    "取り分けてください。"
)


class SetAsideRequest(BaseModel):
    # 問題のデータの場所と, 読み込みの設定 (推論パッケージの設定に上書きする)
    source: str
    options: Optional[dict[str, Any]] = None
    # 2 つの CSV を書き出すフォルダ (まだ無い場所)
    directory: str


@dataclass(frozen=True)
class Watched:
    # 読むファイルかフォルダと, 読む前に取った中身の印
    path: Path
    mark: str
    # 書き出している間に変わったときの, 画面の文
    changed: str

    def is_same(self) -> bool:
        """
        中身が, 印を取ったときから変わっていないかを返すメソッド

        Returns
        ----------
        same: bool
            同じ中身か (消えたか, 読めなくなっていれば偽)
        """
        try:
            same = bool(path_version(self.path) == self.mark)
        except OSError:
            same = False

        return same


def absolute_path(text: str, empty: str) -> Path:
    """
    リクエストの場所を絶対パスにする関数

    Parameters
    ----------
    text: str
        場所
    empty: str
        空のときの画面の文

    Returns
    ----------
    path: Path
        絶対パス

    Raises
    ----------
    HTTPException
        空の場合は 400
    """
    if not text.strip():
        raise HTTPException(400, empty)

    return Path(text).expanduser().resolve()


def writable_directory(request: Request, text: str) -> Path:
    """
    行を書き出す場所を確かめる関数

    Parameters
    ----------
    request: Request
        リクエスト
    text: str
        書き出すフォルダ

    Returns
    ----------
    directory: Path
        絶対パス

    Raises
    ----------
    HTTPException
        空か, 推論パッケージの中に書き出す場合は 400
    """
    directory = absolute_path(text, NO_DIRECTORY)
    # 中に書くと, 推論パッケージが作り直されたことになり, 消すと一緒に消える
    if any(directory.is_relative_to(entry["path"])
           for entry in get_store(request).read()):
        raise HTTPException(400, INSIDE)

    return directory


def opened_bundle(
    entry: dict[str, Any], changed: str
) -> tuple[ml_inference.Bundle, Watched]:
    """
    推論パッケージを, 読む前の中身の印と一緒に開く関数

    印を後に取ると, 間に作り直されたことに気付けない

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    changed: str
        書き出している間に変わったときの, 画面の文

    Returns
    ----------
    opened: tuple[ml_inference.Bundle, Watched]
        推論パッケージと, その場所と印

    Raises
    ----------
    HTTPException
        読めない場合は 400
    """
    path = str(entry["path"])
    try:
        mark = path_version(Path(path))
        bundle = read_bundle(path)
    except (OSError, *USER_ERRORS) as error:
        raise bundle_error(path, error) from error

    return bundle, Watched(bundle.path, mark, changed)


@contextlib.contextmanager
def tidy_parents(directory: Path) -> Iterator[None]:
    """
    書き出すために新しく作った上のフォルダを, 何も書き出さなかったときに
    消す関数

    Parameters
    ----------
    directory: Path
        書き出すフォルダ

    Returns
    ----------
    iterator: Iterator[None]
        書き出している間
    """
    # まだ無い上のフォルダ (深い順. 中に何かあれば, 消さずに残る)
    parents = [place for place in directory.parents if not place.exists()]
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            for place in parents:
                place.rmdir()


def written_sides(
    write: Callable[[], dict[str, Any]], directory: Path,
    watched: list[Watched]
) -> dict[str, Any]:
    """
    行を書き出し, 途中で元が変わっていれば断る関数

    Parameters
    ----------
    write: Callable[[], dict[str, Any]]
        行を書き出す関数 (evaluation と reason を持つ値を返す)
    directory: Path
        書き出すフォルダ
    watched: list[Watched]
        読むファイルと推論パッケージ (先のものから, 変わったかを確かめる)

    Returns
    ----------
    result: dict[str, Any]
        write の値

    Raises
    ----------
    ValueError
        データが無いか読めないか, 途中で推論パッケージかデータが変わった場合
    OSError
        書き出せない場合
    """
    result: dict[str, Any] = {}
    failure: Optional[Exception] = None
    with tidy_parents(directory):
        try:
            result = write()
        except Exception as error:
            failure = error

        # 途中で変わったために起きた失敗と理由は, 元の文では直し方が分から
        # ないので, 変わったことを先に知らせる
        changed = next(
            (one.changed for one in watched if not one.is_same()), None
        )
        if changed is not None:
            if result.get("evaluation") is not None:
                shutil.rmtree(directory)
            raise ValueError(changed) from failure
        if failure is not None:
            raise failure

    return result


def write_error(
    error: Exception, directory: Path, bundle: ml_inference.Bundle,
    files: list[Path], no_columns: str
) -> HTTPException:
    """
    行を書き出せなかった失敗を, 画面に出す 400 の例外にする関数

    Parameters
    ----------
    error: Exception
        起きた失敗
    directory: Path
        書き出すフォルダ
    bundle: ml_inference.Bundle
        列の要るモデルの推論パッケージ
    files: list[Path]
        読んだファイル
    no_columns: str
        モデルが使う列がデータに無いときの文 (names に列の名前を入れる)

    Returns
    ----------
    exception: HTTPException
        400 の例外
    """
    if isinstance(error, OSError):
        return HTTPException(400, UNWRITABLE.format(directory=directory))
    failed = user_code_error(error)
    names = missing_columns(bundle, error)
    if names is not None:
        failed.detail = no_columns.format(names=names)
    elif isinstance(error, ValueError):
        reason = next(filter(None, (
            read_reason(error, path) for path in files
        )), None)
        # read_reason は, 読み方の欄がこのアプリの画面にあるものとして案内
        # を書き換えるので, 書き換える前の文があれば使う
        if reason is not None:
            failed.detail = user_reason(error.__cause__) or reason

    return failed


@router.post("/bundles/{bundle_id}/set-aside")
def set_aside(
    request: Request, bundle_id: str, body: SetAsideRequest
) -> dict[str, Any]:
    """
    問題のデータを, 推論パッケージが学習に使っていない評価の行と, 次の問題に
    渡す残りの行に分けて, 2 つの CSV に書き出す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id
    body: SetAsideRequest
        データの場所, 読み込みの設定, 書き出す場所

    Returns
    ----------
    result: dict[str, Any]
        ml_inference.set_aside_rows の値. evaluation と rest (path, rows,
        options), どちらにも入れなかった行の数 excluded, 取り分けられない
        理由の reason. 取り分けられないのは普通に起きるので, エラーには
        しない. options の None は, 学習のときの設定を打ち消す値なので,
        除かずに返す

    Raises
    ----------
    HTTPException
        推論パッケージが無い場合は 404. データが無いか読めない場合, 書き出せ
        ない場合, 途中で推論パッケージかデータが変わった場合は 400
    """
    entry = find_bundle(request, bundle_id)
    source = absolute_path(body.source, NO_SOURCE)
    directory = writable_directory(request, body.directory)
    with SET_ASIDE_LOCK:
        bundle, watched = opened_bundle(entry, REBUILT)
        # 順番を待つ間に, 前の取り分けが同じ場所に書いていることがある
        if directory.exists():
            raise HTTPException(400, EXISTS.format(directory=directory))
        try:
            # フォルダは必ず理由が返る. 印を取るために, 中の画像などを全て
            # 読まない
            files = [] if source.is_dir() else [
                Watched(source, data_mark(bundle, source), CHANGED)
            ]
            result = written_sides(
                lambda: ml_inference.set_aside_rows(
                    bundle, source, directory, body.options
                ), directory, [watched, *files]
            )
        except Exception as error:
            raise write_error(
                error, directory, bundle, [source], NO_COLUMNS
            ) from error

    return result
