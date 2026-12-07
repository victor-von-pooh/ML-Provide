"""
実験の評価のファイル (evaluations/trivial_<分割>.json) を読んで, 結果の良し
悪しを判定する

判定の計算と文は ml_quest.verdict が持つ. ここは ML-Dashboard の評価の
読み方と同じ決まりでファイルを読み, 評価の表にして渡すだけ
"""

import json
import math
import os
import re
import stat
from pathlib import Path
from typing import Any, Optional

from ml_quest.verdict import (
    NOT_RECORDED,
    UNREADABLE,
    VERDICT_EVALUATIONS,
    Evaluation,
    Verdict,
    unknown,
    verdict_of,
)

# 評価の保存場所のディレクトリ (実験のディレクトリから)
EVALUATIONS_DIR = "evaluations"

# 読む評価のファイルの大きさの上限 (ML-Found の load_evaluations と同じ)
MAX_EVALUATION_BYTES = 20 * 1024 * 1024

# 1 つの評価で残す行の上限 (ML-Dashboard と同じ. 多い場合は先頭だけ)
MAX_EVALUATION_ROWS = 2000

# 評価の名前の決まり (ML-Found の docs/FORMAT.md)
EVALUATION_NAME = re.compile(r"[A-Za-z0-9_@-][A-Za-z0-9_.@-]*")

# 評価のファイルを, リンクを辿らず (O_NOFOLLOW) 待たずに (O_NONBLOCK) 開くフラグと,
# ディレクトリをリンクを辿らずに開くフラグ. フラグの無い環境では 0
FILE_FLAGS = (
    os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_BINARY", 0)
)
DIR_FLAGS = (
    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
)


def text_or_none(value: Any) -> Optional[str]:
    """
    文字の値だけを取り出す関数

    Parameters
    ----------
    value: Any
        ファイルの値

    Returns
    ----------
    text: Optional[str]
        空でない文字, それ以外は None
    """
    text = value if isinstance(value, str) and value != "" else None

    return text


def to_cell(value: Any) -> Any:
    """
    評価の表の値を, 判定に渡す値にする関数 (ML-Dashboard と同じ)

    Parameters
    ----------
    value: Any
        JSON の値

    Returns
    ----------
    cell: Any
        数, 文字, 真偽値, None. nan と無限大は None, 辞書や並びは文字
    """
    cell: Any
    if value is None or isinstance(value, (bool, int, str)):
        cell = value
    elif isinstance(value, float):
        cell = value if math.isfinite(value) else None
    else:
        cell = json.dumps(value, ensure_ascii=False, default=str)

    return cell


def has_evaluation_shape(data: dict[str, Any]) -> bool:
    """
    評価のファイルの中身の形 (名前, 列, 行) を確かめる関数

    Parameters
    ----------
    data: dict[str, Any]
        evaluations/<名前>.json の中身

    Returns
    ----------
    shaped: bool
        名前 (空でない文字), 列 (文字のリスト), 行 (辞書のリスト) を
        持つかどうか
    """
    columns = data.get("columns")
    rows = data.get("rows")
    shaped = (
        text_or_none(data.get("name")) is not None
        and isinstance(columns, list)
        and all(isinstance(column, str) for column in columns)
        and isinstance(rows, list)
        and all(isinstance(row, dict) for row in rows)
    )

    return shaped


def same_file(first: Path, second: Path) -> bool:
    """
    2 つのパスが同じ普通のファイルを指すかを判定する関数

    Parameters
    ----------
    first: Path
        1 つ目のパス
    second: Path
        2 つ目のパス

    Returns
    ----------
    same: bool
        どちらもリンクでない普通のファイルで, デバイスと i-node が同じか
    """
    try:
        first_stat = first.lstat()
        second_stat = second.lstat()
    except OSError:
        return False
    same = (
        stat.S_ISREG(first_stat.st_mode)
        and (first_stat.st_dev, first_stat.st_ino)
        == (second_stat.st_dev, second_stat.st_ino)
    )

    return same


def evaluation_problem(
    folder: Path, stem: str, data: dict[str, Any]
) -> Optional[str]:
    """
    評価のファイルの形と名前の問題を返す関数 (ML-Dashboard と同じ決まり)

    Parameters
    ----------
    folder: Path
        evaluations/ (大文字と小文字を区別しない保存場所で, 名前の大文字と
        小文字だけが違う同じファイルを確かめるため)
    stem: str
        ファイルの名前 (.json を除く)
    data: dict[str, Any]
        evaluations/<名前>.json の中身

    Returns
    ----------
    problem: Optional[str]
        形が違う, 中の name がファイルの名前と違う, 名前が決まりに合わない
        のどれか. 問題が無ければ None
    """
    if not has_evaluation_shape(data):
        return "形が違います"
    name: str = data["name"]

    # 大文字と小文字だけが違い, 同じファイルを指す名前は同じ名前とみなす
    same = name == stem or (
        name.casefold() == stem.casefold()
        and EVALUATION_NAME.fullmatch(name) is not None
        and same_file(folder / f"{stem}.json", folder / f"{name}.json")
    )
    problem: Optional[str] = None
    if not same:
        problem = "中の name がファイルの名前と違います"
    elif EVALUATION_NAME.fullmatch(name) is None:
        problem = "名前が決まりに合っていません"

    return problem


def to_evaluation(data: dict[str, Any]) -> Evaluation:
    """
    形を確かめた評価のファイルの中身を, 判定に渡す形にする関数

    Parameters
    ----------
    data: dict[str, Any]
        evaluation_problem で問題の無かった evaluations/<名前>.json の中身

    Returns
    ----------
    evaluation: Evaluation
        列だけに絞った行を持つ評価 (曲線は横軸の列がある場合だけ)
    """
    columns: list[str] = data["columns"]
    rows: list[dict[str, Any]] = data["rows"]
    x = text_or_none(data.get("x"))
    kind = (
        "curve" if data.get("kind") == "curve" and x in columns else "table"
    )
    kept = [
        {column: to_cell(row.get(column)) for column in columns}
        for row in rows[:MAX_EVALUATION_ROWS]
    ]
    evaluation = Evaluation(
        name=data["name"], split=text_or_none(data.get("split")),
        kind=kind, rows=kept, total_rows=len(rows)
    )

    return evaluation


def can_use_dir_fd() -> bool:
    """
    ディレクトリをリンクを辿らずに開き, dir_fd から開けるかを判定する関数

    Parameters
    ----------
    None

    Returns
    ----------
    usable: bool
        os.open が dir_fd を使え, O_NOFOLLOW があるか (Windows などは偽)
    """
    usable = os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW")

    return usable


def dir_identity(folder: Path) -> Optional[tuple[int, int]]:
    """
    リンクでないディレクトリのデバイスと i-node を返す関数

    Parameters
    ----------
    folder: Path
        ディレクトリ

    Returns
    ----------
    identity: Optional[tuple[int, int]]
        デバイスと i-node. リンクか, ディレクトリでないか, 無ければ None
    """
    try:
        folder_stat = folder.lstat()
    except OSError:
        return None
    identity = (
        (folder_stat.st_dev, folder_stat.st_ino)
        if stat.S_ISDIR(folder_stat.st_mode) else None
    )

    return identity


def open_plain_dir(folder: Path) -> Optional[int]:
    """
    ディレクトリをリンクを辿らずに開く関数

    Parameters
    ----------
    folder: Path
        ディレクトリ

    Returns
    ----------
    dir_fd: Optional[int]
        開いたディレクトリ. dir_fd を使えない環境と開けない場合は None
    """
    dir_fd: Optional[int] = None
    if not can_use_dir_fd():
        return dir_fd
    try:
        dir_fd = os.open(folder, DIR_FLAGS)
    except (OSError, NotImplementedError):
        dir_fd = None

    return dir_fd


def read_plain_file(
    path: Path, dir_fd: Optional[int], limit: int
) -> Optional[bytes]:
    """
    普通のファイルを, 上限の大きさまで読む関数 (ML-Dashboard と同じ読み方)

    確かめてから読むまでの間にリンクや FIFO に置き換えられても外を読まず
    止まらないように, リンクを辿らず待たずに開き, 開いたものが普通の
    ファイルかを確かめてから読む. dir_fd を使えない環境では, lstat で
    確かめたファイルと開いたファイルが同じかも比べる

    Parameters
    ----------
    path: Path
        ファイルのパス
    dir_fd: Optional[int]
        開いた親のディレクトリ (使えない環境では None)
    limit: int
        読む大きさの上限 (バイト)

    Returns
    ----------
    content: Optional[bytes]
        中身. リンク, 普通でないファイル, 上限を超えるファイル, 読めない
        ファイルは None
    """
    # 開く先 (dir_fd があれば名前, 無ければ lstat で確かめたパス)
    expected: Optional[tuple[int, int]] = None
    try:
        if dir_fd is not None:
            fd = os.open(path.name, FILE_FLAGS, dir_fd=dir_fd)
        else:
            link_stat = path.lstat()
            if not stat.S_ISREG(link_stat.st_mode):
                return None
            expected = (link_stat.st_dev, link_stat.st_ino)
            fd = os.open(path, FILE_FLAGS)
    except (OSError, NotImplementedError):
        return None

    # 上限 + 1 バイトまでの読み込み (超えれば None)
    chunks: list[bytes] = []
    total = 0
    try:
        opened = os.fstat(fd)
        if not stat.S_ISREG(opened.st_mode) or (
            expected is not None
            and (opened.st_dev, opened.st_ino) != expected
        ):
            return None
        while total <= limit:
            chunk = os.read(fd, min(1024 * 1024, limit + 1 - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
    except OSError:
        return None
    finally:
        os.close(fd)
    content = b"".join(chunks) if total <= limit else None

    return content


def verdict_files(folder: Path) -> list[Path]:
    """
    evaluations/ から判定に使う名前の評価のファイルを集める関数

    Parameters
    ----------
    folder: Path
        evaluations/

    Returns
    ----------
    files: list[Path]
        trivial_test.json と trivial_valid.json (大文字と小文字を区別しない.
        一時ファイルとディレクトリを除く. リンクは読まずに飛ばすため含める).
        evaluations/ が無いか, リンクなら空
    """
    files: list[Path] = []
    if folder.is_symlink() or not folder.is_dir():
        return files
    names = {f"{name}.json".casefold() for name, _ in VERDICT_EVALUATIONS}
    files = sorted(
        path for path in folder.glob("*.json")
        if path.name.casefold() in names
        and not path.name.startswith(".")
        and (path.is_symlink() or not path.is_dir())
    )

    return files


def load_evaluations(folder: Path, files: list[Path]) -> list[Evaluation]:
    """
    評価のファイルを読み, 読めて形と名前の合うものだけを返す関数

    ML-Dashboard の load_checked_evaluations と同じく, 悪いファイル (リンク,
    普通でないファイル, 上限を超えるファイル, 読めないファイル, JSON の
    辞書でないファイル, 形か名前の合わないファイル) だけを飛ばす

    Parameters
    ----------
    folder: Path
        evaluations/
    files: list[Path]
        verdict_files が集めたファイル

    Returns
    ----------
    evaluations: list[Evaluation]
        ファイルの名前の順の評価
    """
    # evaluations/ もリンクを辿らずに開き, 中のファイルはその dir_fd から.
    # dir_fd を使えない環境では, evaluations/ の入れ替わりをデバイスと
    # i-node で確かめる
    evaluations: list[Evaluation] = []
    dir_fd = open_plain_dir(folder)
    identity = dir_identity(folder) if dir_fd is None else None
    if dir_fd is None and (can_use_dir_fd() or identity is None):
        return evaluations
    names = {path.name for path in files}
    try:
        for path in files:
            content = (
                read_plain_file(path, dir_fd, MAX_EVALUATION_BYTES)
                if dir_fd is not None or dir_identity(folder) == identity
                else None
            )
            if content is None:
                continue
            try:
                data = json.loads(content.decode("utf-8"))
            except (ValueError, RecursionError):
                continue
            if not isinstance(data, dict):
                continue
            # 大文字と小文字だけが違う name は, <name>.json が別にあれば同じ
            # とみなさない (2 回数えないため)
            stem = path.stem
            problem = evaluation_problem(folder, stem, data)
            if problem is None and data["name"] != stem and (
                f"{data['name']}.json" in names
            ):
                problem = "中の name がファイルの名前と違います"
            if problem is None:
                evaluations.append(to_evaluation(data))
    finally:
        if dir_fd is not None:
            os.close(dir_fd)

    return evaluations


def read_verdict(run_dir: Path) -> Verdict:
    """
    実験の評価のファイル (evaluations/trivial_<分割>.json) だけを読んで
    結果の良し悪しを判定する関数 (ML-Dashboard の read_verdict と同じ読み方)

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    verdict: Verdict
        読めて形の合う評価で判定した結果. 悪いファイルは飛ばし, 判定に
        使う名前のファイルが無ければ記録していない. 調べられない場所と
        深すぎる入れ子などの思わないエラーは判定できない
    """
    folder = run_dir / EVALUATIONS_DIR
    try:
        files = verdict_files(folder)
        if not files:
            return unknown(NOT_RECORDED)
        evaluations = load_evaluations(folder, files)
    except (OSError, ValueError, RecursionError):
        return unknown(UNREADABLE)
    verdict = verdict_of(evaluations)

    return verdict
