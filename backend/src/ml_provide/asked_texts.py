"""
言語モデルに渡すファイルの, どの列を文として読むかを決める処理

文の列の名前は, 学習に使ったデータと同じとは限らない. 1 件に 1 秒ほどかかるので,
どの列を文として読むかと, 全ての件にかかる時間が分かってから始められるようにする.
資料と質問のように 2 つ以上の列をつないで学習したモデルでは, どれがどの列かを選び
違えないように, 学習のときと同じ名前の列だけを読む
"""
import importlib.util
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple, Optional, Union

import ml_eda
import ml_inference
import pandas as pd
from ml_eda.loaders import guess_encoding, read_head, split_lines
from ml_inference.language import LOST_COLUMNS, asked_talk, joined_texts

# 先頭だけを見せる文の数
SAMPLES = 3

# 見せる文の長さの上限の文字の数
LONGEST_SAMPLE = 300

# 1 行に 1 つの文を書いたファイルの拡張子
LINES = ".txt"

# 列の名前の行に区切りが無ければ, 列が 1 つの表と分かる拡張子と, その区切り
SEPARATORS = {".csv": ",", ".tsv": "\t"}

# 言語モデルを動かすのに要るライブラリ
LIBRARY = "transformers"

# 断る理由 (画面の文)
NO_COLUMN = "列 {column} がありません。ファイルの列は、{columns} です。"
UNCHOSEN = (
    "学習に使った列 {trained} が、このファイルにありません。文の入っている列"
    "を選んでください。ファイルの列は、{columns} です。"
)
NOT_TEXTS = (
    "{name} には文の列がありません。文の列を持つ表か、1 行に 1 つの文を書いた "
    ".txt を選んでください。"
)
LOOSE_COMMAS = (
    "{name} の列の名前の行 (「{column}」) は 1 列なのに、下の行は {sep}で 2 列"
    "以上に分かれています。文の中の{sep}なら、文を \" で囲むか、列の名前の行を"
    "消して .txt で保存すると読めます。"
)
NOT_COLUMNS = (
    "{name} には、学習に使った列がありません。列「{columns}」を持つ表を選んで"
    "ください。"
)
ONE_TEXT = (
    "このモデルには、列「{columns}」の文を、列ごとに分けて渡してください。"
)
NO_COLUMNS = (
    "このモデルは 1 つの文だけを読むので、列ごとに分けた文は渡せません。"
)
WRONG_FIRST = (
    "先頭の件数を決められるのは、言語モデルにファイルを渡すときだけです。1 以上"
    "の整数にしてください。"
)


class Asked(NamedTuple):
    """
    渡すファイルの読み方. columns はファイルの列 (列の無いファイルは空), column
    は文として読む列, data は読んだ表, texts はモデルに渡す文 (列を決められなけれ
    ば, 3 つとも None). 2 つ以上の列をつなぐモデルでは, column はつないだ名前,
    texts はつないだ文で, lost は学習に使った列のうちファイルに無いもの
    """

    columns: list[str]
    column: Optional[str]
    data: Optional[ml_eda.Data]
    texts: Optional[pd.Series]
    lost: tuple[str, ...] = ()


def joined_columns(bundle: ml_inference.Bundle) -> list[str]:
    """
    言語モデルが, つないで 1 つの文にして読む列の名前を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        言語モデルの推論パッケージ

    Returns
    ----------
    columns: list[str]
        つなぐ順に並べた列の名前 (1 つの列だけを読むモデルなら空)
    """
    columns = list(bundle.info["language"].get("columns") or [])

    return columns


def missing_library(description: dict[str, Any]) -> Optional[str]:
    """
    推論に要るライブラリのうち, 入っていないものの名前を返す関数

    推論を始めてからでなく, 始める前に入れ方を伝えるために使う

    Parameters
    ----------
    description: dict[str, Any]
        推論パッケージの説明 (ML-Inference の describe_bundle)

    Returns
    ----------
    library: Optional[str]
        ライブラリの名前 (入っているか, 要らなければ None)
    """
    if not isinstance(description.get("language"), dict):
        return None
    library = None if importlib.util.find_spec(LIBRARY) else LIBRARY

    return library


def shown_lines(path: Path) -> list[str]:
    """
    文字のファイルの, 先頭の空でない行の並びを返す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    lines: list[str]
        行 (改行を除く)
    """
    head = read_head(path)
    text = head.decode(guess_encoding(head), errors="replace")
    lines = [line for line in split_lines(text) if line.strip()]

    return lines


def first_line(path: Path) -> str:
    """
    文字のファイルの, 先頭の空でない行を返す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    line: str
        行 (改行を除く. 空のファイルは空)
    """
    line = next(iter(shown_lines(path)), "")

    return line


def alone(path: Path) -> bool:
    """
    列の名前の行に区切りが無く, 列が 1 つだけの表かを返す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    alone: bool
        区切り文字の表で, 列の名前が 1 つだけなら True
    """
    if path.suffix.lower() not in SEPARATORS:
        return False
    line = first_line(path)
    alone = bool(line) and not any(mark in line for mark in ",\t;|")

    return alone


def text_lines(path: Path, names: list[str]) -> bool:
    """
    1 行に 1 つの文を書いたファイルかを返す関数

    英語の文はカンマを含むので, 中身からは表と見分けられないことがある. 先頭の行
    に文の列の名前が無ければ, 表ではなく文の並びとして読む

    Parameters
    ----------
    path: Path
        ファイル
    names: list[str]
        文の列の名前の候補

    Returns
    ----------
    lines: bool
        文の並びとして読むなら True
    """
    if path.suffix.lower() != LINES:
        return False
    first = first_line(path)
    cells = [
        cell.strip().strip('"') for mark in ",\t"
        for cell in first.split(mark) if mark in first
    ]
    lines = not any(name in cells for name in names)

    return lines


def read_table(path: Path, **options: Any) -> ml_eda.Data:
    """
    表を, 列の数を確かめて読む関数

    Parameters
    ----------
    path: Path
        ファイル
    **options: Any
        ML-EDA の読み込みの設定

    Returns
    ----------
    data: ml_eda.Data
        読んだデータ

    Raises
    ----------
    ValueError
        読めない場合
    """
    if not alone(path):
        return ml_eda.load_data(path, **options)

    # 列が 1 つの表には区切りが無い. 推定すると, 英語の文の空白を区切りと取り違
    # える
    sep = SEPARATORS[path.suffix.lower()]
    try:
        data = ml_eda.load_data(path, sep=sep, **options)
    except ValueError as error:
        column = first_line(path)
        if not any(sep in line for line in shown_lines(path)):
            raise
        raise ValueError(LOOSE_COMMAS.format(
            name=path.name, column=column,
            sep="カンマ" if sep == "," else "タブ"
        )) from error

    return data


def read_asked(
    bundle: ml_inference.Bundle, path: Path, column: Optional[str] = None
) -> Asked:
    """
    言語モデルに渡すファイルを, 文として読む列を決めて読む関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        言語モデルの推論パッケージ
    path: Path
        ファイルか, 文のファイルを並べたフォルダ
    column: Optional[str] = None
        文として読む列 (無ければ, 学習に使った列か, 1 つだけある列). 2 つ以上の
        列をつなぐモデルでは使わない

    Returns
    ----------
    asked: Asked
        読み方

    Raises
    ----------
    ValueError
        読めない場合と, 選んだ列が無い場合
    """
    if joined_columns(bundle):
        return read_joined(bundle, path)
    trained = str(bundle.info["language"]["column"])
    if path.is_dir() or text_lines(path, [column or trained, trained]):
        data = ml_eda.load_data(
            path, loader=None if path.is_dir() else "text_lines"
        )
        if data.kind != "text":
            raise ValueError(NOT_TEXTS.format(name=path.name))
        name = data.roles["text"]
        return Asked([], name, data, data.frame[name])

    # 列の名前だけを先に読み, 文の列を決める
    table = read_table(path, kind="table")
    if table.frame is None or table.kind != "table":
        raise ValueError(NOT_TEXTS.format(name=path.name))
    columns = [str(name) for name in table.frame.columns]
    if column is not None and column not in columns:
        raise ValueError(NO_COLUMN.format(
            column=column, columns="、".join(columns)
        ))
    chosen = column or (
        trained if trained in columns
        else columns[0] if len(columns) == 1 else None
    )
    if chosen is None:
        return Asked(columns, None, None, None)

    # 番号の列の頭の 0 なども, 書いてあるまま結果に残す
    data = read_table(path, text_column=chosen, as_written=columns)

    return Asked(columns, chosen, data, data.frame[chosen])


def read_joined(bundle: ml_inference.Bundle, path: Path) -> Asked:
    """
    2 つ以上の列をつないで読む言語モデルに渡す表を読む関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        言語モデルの推論パッケージ
    path: Path
        ファイル

    Returns
    ----------
    asked: Asked
        読み方. 列は名前で合わせるので, 並びは違ってよい

    Raises
    ----------
    ValueError
        読めない場合と, 表でない場合
    """
    language = bundle.info["language"]
    wanted = joined_columns(bundle)

    # 1 行に 1 つの文を書いたファイルでは, どこまでがどの列の文かが分からない
    unnamed = NOT_COLUMNS.format(name=path.name, columns="」「".join(wanted))
    if path.is_dir() or text_lines(path, wanted):
        raise ValueError(unnamed)
    table = read_table(path, kind="table")
    if table.frame is None or table.kind != "table":
        raise ValueError(unnamed)
    columns = [str(name) for name in table.frame.columns]
    lost = tuple(name for name in wanted if name not in columns)
    if lost:
        return Asked(columns, None, None, None, lost)

    # 番号の列の頭の 0 なども, 書いてあるまま結果に残す
    data = read_table(path, text_column=wanted[0], as_written=columns)
    texts = joined_texts(language, data.frame)

    return Asked(columns, str(language["column"]), data, texts)


def written_rows(
    columns: list[str], texts: Sequence[Union[str, dict[str, str]]]
) -> list[dict[str, str]]:
    """
    画面に列ごとに書いた文を, 件ごとの列の値にする関数

    Parameters
    ----------
    columns: list[str]
        つなぐ順に並べた列の名前
    texts: Sequence[Union[str, dict[str, str]]]
        件ごとの, 列の名前と文の辞書

    Returns
    ----------
    rows: list[dict[str, str]]
        どの列も空の件を除いた, 列の値

    Raises
    ----------
    ValueError
        列ごとに分けていない文か, 列の足りない件がある場合
    """
    rows: list[dict[str, str]] = []
    for text in texts:
        if not isinstance(text, dict) or set(text) != set(columns):
            raise ValueError(ONE_TEXT.format(columns="」「".join(columns)))
        if any(value.strip() for value in text.values()):
            rows.append({name: text[name] for name in columns})

    return rows


def first_rows(data: ml_eda.Data, count: Optional[int]) -> ml_eda.Data:
    """
    読んだ文の, 先頭の件だけを持つデータを返す関数

    Parameters
    ----------
    data: ml_eda.Data
        読んだ文
    count: Optional[int]
        件の数 (無ければ全て)

    Returns
    ----------
    head: ml_eda.Data
        先頭の件だけのデータ
    """
    if count is None:
        return data
    frame = data.frame.head(count)
    texts = frame[data.roles["text"]]
    head = ml_eda.Data(
        kind=data.kind, frame=frame, roles=data.roles, source=data.source,
        item_loader=lambda index: texts.iloc[index]
    )

    return head


def asked_source(
    bundle: ml_inference.Bundle, path: Path, column: Optional[str],
    first: Optional[int]
) -> tuple[ml_eda.Data, str, int]:
    """
    推論に渡す文を, ファイルから読む関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        言語モデルの推論パッケージ
    path: Path
        ファイルか, 文のファイルを並べたフォルダ
    column: Optional[str]
        文として読む列 (画面で選んでいなければ None)
    first: Optional[int]
        先頭だけを渡す件の数 (無ければ全て)

    Returns
    ----------
    source: tuple[ml_eda.Data, str, int]
        渡す文, 文として読んだ列, ファイルにある件の数

    Raises
    ----------
    ValueError
        読めない場合と, 文の列を決められない場合
    """
    asked = read_asked(bundle, path, column)
    if asked.lost:
        raise ValueError(LOST_COLUMNS.format(
            lost="」「".join(asked.lost), given="、".join(asked.columns),
            columns="、".join(joined_columns(bundle))
        ))
    if asked.data is None or asked.column is None:
        raise ValueError(UNCHOSEN.format(
            trained=bundle.info["language"]["column"],
            columns="、".join(asked.columns)
        ))

    return first_rows(asked.data, first), asked.column, len(asked.data.frame)


def seconds_before(
    metas: list[tuple[str, dict[str, Any]]], bundle_id: str
) -> Optional[float]:
    """
    この推論パッケージが, 前に 1 件を書くのにかかった秒を返す関数

    Parameters
    ----------
    metas: list[tuple[str, dict[str, Any]]]
        結果の id と result.yaml の中身 (新しい順)
    bundle_id: str
        推論パッケージの id

    Returns
    ----------
    seconds: Optional[float]
        一番新しい結果の値 (測った結果が無ければ None)
    """
    for _, meta in metas:
        written = meta.get("written")
        if meta.get("bundle_id") != bundle_id or not isinstance(
            written, dict
        ):
            continue
        seconds = written.get("seconds")
        if isinstance(seconds, (int, float)):
            return float(seconds)

    return None


def sample_texts(texts: pd.Series) -> list[dict[str, Any]]:
    """
    読んだ文の先頭の数件を, 画面で確かめる形で返す関数

    Parameters
    ----------
    texts: pd.Series
        モデルに渡す文

    Returns
    ----------
    samples: list[dict[str, Any]]
        件ごとの text (長ければ先頭だけ) と talk (会話なら, モデルに渡す発言の並
        び. 会話でなければ None)
    """
    samples: list[dict[str, Any]] = []
    for value in texts.head(SAMPLES):
        text = "" if value is None or value != value else str(value)
        samples.append({
            "text": text if len(text) <= LONGEST_SAMPLE
            else f"{text[:LONGEST_SAMPLE]}…",
            "talk": asked_talk(value)[0],
        })

    return samples
