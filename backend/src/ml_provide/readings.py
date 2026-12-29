"""
推論するファイルの読み方を見せ, 変えた読み方で読めるかを確認する API

段をつなぐ推論と, 推論パッケージ 1 つの推論の両方で使う
"""
from pathlib import Path
from typing import Any, Optional

import ml_eda
import ml_inference
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ml_provide.api import (
    USER_ERRORS,
    all_metas,
    bundle_error,
    find_bundle,
    get_store,
)
from ml_provide.asked_texts import (
    joined_columns,
    read_asked,
    sample_texts,
    seconds_before,
)
from ml_provide.bundle_kinds import readable_bundle
from ml_provide.cache import open_bundle
from ml_provide.chains import chain_problem, needed_columns, part_bundles
from ml_provide.devices import writes_language
from ml_provide.reasons import read_input, screen_hint, without_reading_hint
from ml_provide.sentences import inner

router = APIRouter()

# ML-EDA の表に整える設定のうち, 画面で見せて変える設定
SHAPE_KEYS = ("header_row", "data_start", "columns", "names", "headers")

# 画面で見せて変える, 文字コードと区切り文字の設定
TEXT_KEYS = ("encoding", "sep")

# 生の行を見せる行の数
SHAPE_LINES = 15

# 値の例を見せる数
SHAPE_SAMPLES = 3

# 言語モデルでない推論パッケージを断る理由 (画面の文)
NOT_LANGUAGE = (
    "渡す文を先に見られるのは、言語モデルの推論パッケージだけです。"
)


class BundleReadingCheck(BaseModel):
    source: Optional[str] = Field(default=None, max_length=4096)
    # 学習のときの読み方に重ねる設定 (画面の「読み方を決める」で決めたとき.
    # 無ければ学習のときの読み方のまま)
    options: Optional[dict[str, Any]] = None


class AskedFile(BaseModel):
    source: Optional[str] = Field(default=None, max_length=4096)
    # 文として読む列 (無ければ, 学習に使った列か, 1 つだけある列)
    column: Optional[str] = Field(default=None, max_length=1000)


class ReadingCheck(BaseModel):
    # 段の名前から推論パッケージの id
    bundles: dict[str, str] = Field(default_factory=dict)
    source: Optional[str] = Field(default=None, max_length=4096)
    # 学習のときの読み方に重ねる設定 (画面の「読み方を決める」で決めたとき.
    # 無ければ段ごとの学習のときの読み方のまま)
    options: Optional[dict[str, Any]] = None


def recorded_shape(bundle: ml_inference.Bundle) -> dict[str, Any]:
    """
    推論パッケージに記録した学習のときの読み方から, 表に整える設定だけを
    返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    shape: dict[str, Any]
        header_row, data_start, columns, names, headers と, 学習のときに
        選んだ encoding, sep のうち記録にあるもの (無ければ空. 推定した
        文字コードと区切り文字は記録に無い)
    """
    options = trained_options(bundle)
    shape = {key: options[key] for key in (*SHAPE_KEYS, *TEXT_KEYS)
             if key in options and options[key] not in (None, "")}

    return shape


def trained_options(bundle: ml_inference.Bundle) -> dict[str, Any]:
    """
    推論パッケージに記録した学習のときの読み込みの設定を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    options: dict[str, Any]
        データセットの説明の source.options (無ければ空)
    """
    source = (bundle.dataset.info.get("source") or {}) if bundle.dataset \
        else {}
    options = source.get("options") or {}
    options = options if isinstance(options, dict) else {}

    return options


def text_options(
    bundle: ml_inference.Bundle, options: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """
    読み方の案に使う文字コードと区切り文字を返す関数

    重ねる設定にあればその値, 無ければ学習のときに選んだ値にする. どちらにも
    無ければ入れない (ML-EDA が推定する)

    Parameters
    ----------
    bundle: ml_inference.Bundle
        1 段目の推論パッケージ
    options: Optional[dict[str, Any]]
        学習のときの読み方に重ねる設定

    Returns
    ----------
    text: dict[str, Any]
        encoding と sep のうち決まっているもの
    """
    trained = trained_options(bundle)
    given = options or {}
    text: dict[str, Any] = {}
    for key in TEXT_KEYS:
        value = given.get(key) if key in given else trained.get(key)
        if isinstance(value, str) and value != "":
            text[key] = value

    return text


def file_needs(
    chain: dict[str, Any], bundles: list[tuple[dict[str, Any],
                                               ml_inference.Bundle]]
) -> list[dict[str, Any]]:
    """
    推論するファイルに要る列を, 段の順に返す関数

    前の段からつなぐ列は, ファイルに無くてもよいので除く

    Parameters
    ----------
    chain: dict[str, Any]
        ML-Quest の chain_of
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]]
        段の順の (推論パッケージの登録, 推論パッケージ)

    Returns
    ----------
    needs: list[dict[str, Any]]
        列ごとの {"column": 列の名前, "parts": 使う段の名前の並び}
    """
    # 段の順に, つなぎでない入力の列
    order: dict[str, list[str]] = {}
    for link, (_, bundle) in zip(chain["parts"], bundles, strict=True):
        linked = {str(item["column"]) for item in link["inputs"]}
        for column in needed_columns(bundle) or []:
            if column in linked:
                continue
            order.setdefault(column, [])
            if link["id"] not in order[column]:
                order[column].append(str(link["id"]))
    needs = [{"column": column, "parts": parts}
             for column, parts in order.items()]

    return needs


def file_answers(
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]]
) -> list[str]:
    """
    推論には使わないが, 答え合わせに使う列を返す関数

    段ごとの正解の列と, 学習のときの読み方で正解の列を作る元の列 (気象庁の
    CSV の降水量から傘の要否を作るなど). 読み方で作る列 (傘の要否) は,
    ファイルに無くてよいので除く. 読み方の案でモデルが使わない列を
    外すときも, これらの列は残す (外すと答え合わせができなくなるため)

    Parameters
    ----------
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]]
        段の順の (推論パッケージの登録, 推論パッケージ)

    Returns
    ----------
    answers: list[str]
        段の順の列の名前 (重なりは 1 回)
    """
    answers: list[str] = []
    for _, bundle in bundles:
        source = (bundle.dataset.info.get("source") or {}) \
            if bundle.dataset else {}
        derive = (source.get("options") or {}).get("derive") or []
        specs = [derive] if isinstance(derive, dict) else derive
        specs = [spec for spec in specs if isinstance(spec, dict)] \
            if isinstance(specs, list) else []
        # 作る列はファイルに無くてよいので除き, 元の列を入れる
        made = {spec.get("name") for spec in specs}
        sources = [spec.get("column") for spec in specs]
        for name in [*bundle.targets, *sources]:
            if isinstance(name, str) and name not in made \
                    and name not in answers:
                answers.append(name)

    return answers


def file_shape(
    path: Path, text: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    ML-EDA の suggest_shape で, 生の行と読み方の案を返す関数

    Parameters
    ----------
    path: Path
        推論するファイル
    text: dict[str, Any]
        案に使う文字コード (encoding) と区切り文字 (sep). 無いものは
        ML-EDA が推定する

    Returns
    ----------
    shape: Optional[dict[str, Any]]
        rows, options, columns, needed, encoding, sep (表として読めない
        ファイルと, 選んだ文字コードと区切り文字で表の形の行が見つからない
        ときは None)
    """
    try:
        found = ml_eda.suggest_shape(
            path, lines=SHAPE_LINES, samples=SHAPE_SAMPLES,
            sep=text.get("sep"), encoding=text.get("encoding")
        )
    except Exception:
        # CSV でないファイル (parquet など) と, 選んだ値で案を求められない
        # ときは案を出さない
        return None
    shape = {key: found.get(key)
             for key in ("rows", "options", "columns", "needed", "encoding",
                         "sep")}

    return shape


@router.post("/chains/{problem_id}/reading")
def chain_reading(
    request: Request, problem_id: str, body: ReadingCheck
) -> dict[str, Any]:
    """
    推論するファイルを段ごとの読み方で読めるかと, 読み方の案を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    body: ReadingCheck
        段ごとの推論パッケージの id, 推論するファイル, 重ねる設定

    Returns
    ----------
    reading: dict[str, Any]
        check_reading と同じ形 (最初の推論パッケージは 1 段目)

    Raises
    ----------
    HTTPException
        ファイルが無い場合と, 段の推論パッケージを選んでいない場合は 400
    """
    # 問題, 段ごとの推論パッケージ, ファイル
    _, chain = chain_problem(request, problem_id)
    source = source_file(body.source)
    bundles = part_bundles(request, chain, body.bundles)
    named: list[tuple[Optional[str], ml_inference.Bundle]] = [
        (str(link["id"]), bundle)
        for link, (_, bundle) in zip(chain["parts"], bundles, strict=True)
    ]
    reading = check_reading(
        source, named, file_needs(chain, bundles), body.options
    )

    return reading


@router.post("/bundles/{bundle_id}/reading")
def bundle_reading(
    request: Request, bundle_id: str, body: BundleReadingCheck
) -> dict[str, Any]:
    """
    推論するファイルを推論パッケージ 1 つの読み方で読めるかと, 読み方の
    案を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id
    body: BundleReadingCheck
        推論するファイルと重ねる設定

    Returns
    ----------
    reading: dict[str, Any]
        段をつなぐ推論の chain_reading と同じ形 (needs の parts は空で,
        part はいつも None)

    Raises
    ----------
    HTTPException
        無い推論パッケージは 404. ファイルが無い場合, 読めない推論
        パッケージ, 表の列を予測する推論パッケージでない場合は 400
    """
    # 推論パッケージとファイル
    entry = find_bundle(request, bundle_id)
    try:
        bundle = open_bundle(str(entry["path"]))
    except (OSError, *USER_ERRORS) as error:
        raise bundle_error(str(entry["path"]), error) from error
    # 説明の readable と同じ推論パッケージだけ (画面の欄を出す条件)
    if not readable_bundle(bundle):
        raise HTTPException(
            400, "この推論パッケージは、画面で読み方を決められません。"
        )
    source = source_file(body.source)
    needs = [{"column": column, "parts": []}
             for column in needed_columns(bundle) or []]
    reading = check_reading(source, [(None, bundle)], needs, body.options)

    return reading


@router.post("/bundles/{bundle_id}/asked")
def look_at_asked(
    request: Request, bundle_id: str, body: AskedFile
) -> dict[str, Any]:
    """
    言語モデルに渡すファイルの, 文として読む列, 件数, 先頭の文を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id
    body: AskedFile
        ファイルの場所と, 文として読む列

    Returns
    ----------
    view: dict[str, Any]
        columns (ファイルの列. 列の無いファイルは空), column (文として読む列.
        決められなければ None), trained (学習に使った列), joined (つないで 1 つ
        の文にする列の並び. 1 つの列だけを読むモデルなら空), lost (joined のうち,
        ファイルに無い列), count (件の数), empty (空の文の数), samples (先頭の
        文), seconds (前に 1 件を書くのにかかった秒. 測っていなければ None).
        column が None なら, count, empty は None

    Raises
    ----------
    HTTPException
        言語モデルでない場合と, 読めない場合は 400
    """
    entry = find_bundle(request, bundle_id)
    try:
        bundle = open_bundle(str(entry["path"]))
    except (OSError, *USER_ERRORS) as error:
        raise bundle_error(str(entry["path"]), error) from error
    if not writes_language(bundle):
        raise HTTPException(400, NOT_LANGUAGE)
    path = source_file(body.source, folder=True)
    try:
        asked = read_asked(bundle, path, body.column)
    except (OSError, ValueError) as error:
        raise HTTPException(400, without_reading_hint(str(error))) from error
    texts = asked.texts
    view = {
        "columns": asked.columns, "column": asked.column,
        "trained": bundle.info["language"]["column"],
        "joined": joined_columns(bundle), "lost": list(asked.lost),
        "count": None if texts is None else len(texts),
        "empty": None if texts is None else int(
            (texts.fillna("").astype(str).str.strip() == "").sum()
        ),
        "samples": [] if texts is None else sample_texts(texts),
        "seconds": seconds_before(all_metas(get_store(request)), bundle_id),
    }

    return view


def source_file(given: Optional[str], folder: bool = False) -> Path:
    """
    推論するファイルの場所を確認して返す関数

    Parameters
    ----------
    given: Optional[str]
        画面で選んだ場所
    folder: bool = False
        フォルダも選べるか

    Returns
    ----------
    source: Path
        ファイルの絶対パス

    Raises
    ----------
    HTTPException
        場所が空か, ファイルが無い場合は 400
    """
    if not given:
        raise HTTPException(400, "推論するファイルを選んでください。")
    source = Path(given).expanduser().resolve()
    if not source.is_file() and not (folder and source.is_dir()):
        raise HTTPException(400, f"{source} がありません。")

    return source


def check_reading(
    source: Path, named: list[tuple[Optional[str], ml_inference.Bundle]],
    needs: list[dict[str, Any]], options: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """
    推論するファイルを推論パッケージごとの読み方で読めるかと, 読み方の
    案を返す関数

    Parameters
    ----------
    source: Path
        推論するファイル
    named: list[tuple[Optional[str], ml_inference.Bundle]]
        段の名前 (推論パッケージ 1 つなら None) と推論パッケージ (段を
        つなぐ推論は段の順)
    needs: list[dict[str, Any]]
        ファイルに要る列と, その列を使う段
    options: Optional[dict[str, Any]]
        学習のときの読み方に重ねる設定

    Returns
    ----------
    reading: dict[str, Any]
        次のもの. recorded (最初の推論パッケージの学習のときの表に整える
        設定と, 選んだ文字コードと区切り文字), shape (生の行と読み方の案と,
        案に使った文字コードと区切り文字. 表として読めなければ None),
        needs, answers (答え合わせに使う列), error (読めない理由の文.
        画面が「学習のときの読み方では、」などの後につなぐので, 頭は
        付けない. 読めれば None), part (読めなかった段の名前. 段を
        つなぐ推論で段の読み方で読めなかったときだけ. ほかは None),
        by_reading (読み方で読めなかったか. 偽の理由は, 段ごとに読んだ
        行の数が違うなど読み方でない理由なので, 画面は頭を付けずに出す),
        columns (最初の推論パッケージの読み方で読んだ列の名前), rows
        (読んだ行の数), missing (要る列のうち, 読んだ列に無いもの),
        columns_known (要る列が分かったか. 学習のデータの列が分からない
        推論パッケージがあれば偽で, 列がそろうかは推論まで分からない)
    """

    # 段ごとの読み方で読み, 最初に読めなかった理由と, 要る列のうち無い列
    error: Optional[str] = None
    part: Optional[str] = None
    # 読み方で読めなかったか (偽なら, 段の組み合わせなど読み方でない理由)
    by_reading = False
    columns: list[str] = []
    rows = 0
    given: set[str] = set()
    lengths: set[int] = set()
    for name, bundle in named:
        try:
            frame = read_input(bundle, source, options)
        except ValueError as failed:
            # 欄の無い推論パッケージ (段) は欄への案内を外し, ほかは
            # ML-EDA の「読み込みの設定」を欄の言葉に替える
            error = f"{inner(failed)}。"
            error = screen_hint(error) if readable_bundle(bundle) \
                else without_reading_hint(error)
            part = name
            by_reading = True
            break
        if not columns:
            columns = [str(column) for column in frame.columns]
            rows = len(frame)
        lengths.add(len(frame))
        given.update(str(column) for column in frame.columns)
    # 段ごとの読み方で読んだ行の数が違えば, 推論 (predict_chain) と同じく
    # 止まるので, 読めないとする
    if error is None and len(lengths) > 1:
        error = (
            "段ごとに読んだ行の数が違います。"
            "各段の推論パッケージで、ファイルの読み込みの設定を確認してください。"
        )
    missing = [] if error else [
        need["column"] for need in needs if need["column"] not in given
    ]
    reading = {
        "recorded": recorded_shape(named[0][1]),
        "shape": file_shape(source, text_options(named[0][1], options)),
        "needs": needs,
        "answers": file_answers([({}, bundle) for _, bundle in named]),
        "error": error,
        "part": part,
        "by_reading": by_reading,
        "columns": columns,
        "rows": rows,
        "missing": missing,
        "columns_known": all(
            needed_columns(bundle) is not None for _, bundle in named
        ),
    }

    return reading
