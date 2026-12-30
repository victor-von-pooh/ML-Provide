import math
import re
from pathlib import Path
from typing import Any, Optional

import ml_inference
import numpy as np
import pandas as pd

# ひらがな. 読み込みのエラーの文がユーザー向けの文かを見分けるため (英語
# の例外の文も, ファイルの列の名前の漢字やカタカナを含むことがある)
HIRAGANA = re.compile(r"[\u3041-\u309f]")

# 空白 1 つで続く 3 語以上の ASCII の語. 英語の例外の文を見分けるため
# (列の名前も Date of Birth のように, この形になることがある)
ASCII_RUN = re.compile(r"[A-Za-z][\w'.\-]*(?: [\w'.\-]+){2,}", re.ASCII)

# 中身が ASCII だけで, カンマの無い括弧. 英語の例外の文を括弧に入れた所
# ((Permission denied: 'x.csv') など) を見分けるため
ASCII_PAREN = re.compile(r"\(([ -'*+\--~]+)\)")

# 括弧の中で数える英語の語 (km/h や 1.1 のような単位と数は数えない)
ENGLISH_WORD = re.compile(r"[A-Za-z][A-Za-z'\-]*[:;,.!?]?")

# 英語の文によく出る短い語. 3 語以上の並びにこのどれかがあれば英語の文
# の候補にする (列の名前の並びを英語の文と見誤らないため)
ENGLISH_WORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "not",
    "no", "in", "of", "to", "for", "with", "or", "and", "at", "on",
    "from", "by", "as", "this", "that", "it", "could", "cannot", "can't",
    "does", "did", "has", "have", "such", "than", "but",
})

# 「」で囲んだ所. ファイルの中身 (列の名前の行など) を引いた所なので,
# 英語の文の見分けから外す
QUOTED = re.compile(r"「[^「」]*」")

# 手元の絶対パス. よく使う最上位のディレクトリ, 2 段以上の / の並び,
# ホームの ~, Windows のドライブ (C:\ など) と共有の場所 (\\ で始まる)
# で見分ける. 文頭, 空白, 括弧, 「, 引用符の直後だけを見るので, 単位の
# km/h や, 日本語の後ろの相対パス (データ/train/x.csv) は当たらない
ABSOLUTE_PATH = re.compile(
    r"(?<![^\s(「（'\"])(?:"
    r"/(?:Users|home|root|tmp|var|private|opt|mnt|media|Volumes|srv|data"
    r"|etc|usr|workspace|content|kaggle)(?:/|\b)"
    r"|/[A-Za-z0-9._\-]+/[A-Za-z0-9._\-]+"
    r"|~/"
    r"|[A-Za-z]:[\\/]"
    r"|\\\\[^\s\\]+"
    r")"
)

# 1 行の理由を求めるときに, 選んだ行と一緒に渡す比べる行の数 (行ごとの
# 効きは「その列の値が他の行の値に替わったら」なので, 他の行が要る.
# 推論の回数は列の数 × 回数で, 1 回の推論の行の数をこの数に抑える)
COMPARE_ROWS = 200

# 過去の値の列を作る推論パッケージで, 選んだ行の前から渡す続いた行の数 (過去の値
# に前の行が要るため. 系列が混ざった表でも, 選んだ行の系列の前の行が
# 入るよう多めにする)
LAG_ROWS = 1000

# 列ごとに並べ替える回数 (ML-Inference の explain_rows の既定と同じ)
ROW_REPEATS = 10


def uses_lag(bundle: ml_inference.Bundle) -> bool:
    """
    推論パッケージのレシピが過去の値の列を作るかを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    lag: bool
        過去の値の手順があるか
    """
    steps = bundle.dataset.recipe.get("steps") or []
    lag = any(step.get("op") == "lag" for step in steps)

    return lag


def user_reason(error: Optional[BaseException]) -> Optional[str]:
    """
    読み込みのエラーがユーザー向けの日本語の文なら, その文を返す関数

    ML-EDA の読み込みは, 読めない理由と直し方を画面の文 (ひらがなを含み,
    「。」で閉じる) で書いた ValueError を出す. pandas などの英語の例外は
    画面に出さない. 日本語の文でも, 中に英語の例外の文か手元の絶対パスを
    含むものは出さない (何を直せばよいかが分からず, 画面の写真を人に
    見せるときにも困るため)

    Parameters
    ----------
    error: Optional[BaseException]
        読み込みの例外

    Returns
    ----------
    reason: Optional[str]
        ユーザー向けの文 (そうでなければ None)
    """
    if not isinstance(error, ValueError):
        return None
    reason = str(error).strip()
    if not reason.endswith("。") or not HIRAGANA.search(reason):
        return None
    if has_english(reason) or ABSOLUTE_PATH.search(reason):
        return None

    return reason


def has_english(text: str) -> bool:
    """
    文が英語の文 (例外の文など) を含むかを返す関数

    次のどちらかがあれば英語の文とみなす. 1. 空白 1 つで続く 3 語以上の
    ASCII の語で, 英語の文によく出る短い語 (not, in, the など) を含むもの.
    2. 中身が ASCII だけでカンマの無い括弧で, 大文字で始まる 2 語以上の
    英語の語のもの. どちらも, 小文字で始まる普通の語が無ければ, 列の
    名前 (Date of Birth など) とみなして外す (英語の例外の文は, 小文字の
    普通の語を必ず含むため. 詳しくは sentence_like). 「」で囲んだ所は
    ファイルの中身を引いた所なので見ない

    Parameters
    ----------
    text: str
        調べる文

    Returns
    ----------
    english: bool
        英語の文を含むか
    """
    plain = QUOTED.sub("", text)
    runs = [run.group() for run in ASCII_RUN.finditer(plain)]
    english = any(
        sentence_like(run.split(" "), in_paren=False) for run in runs
    ) or any(
        sentence_like([
            word for word in inner.split() if ENGLISH_WORD.fullmatch(word)
        ], in_paren=True)
        for inner in ASCII_PAREN.findall(plain)
    )

    return english


def sentence_like(words: list[str], in_paren: bool) -> bool:
    """
    ASCII の語の並びが英語の文らしいかを返す関数

    短い語 (in, of など) を除いた普通の語のうち, 2 つ目より後ろに小文字
    で始まる語があれば文らしいとみなす. 語が全て大文字か数字で始まる
    並びは列の名前 (Date of Birth など) とみなす. 先頭の語を外すのは,
    列の名前の前に置いた語 (id Date of Birth の id) を数えないため

    Parameters
    ----------
    words: list[str]
        語の並び
    in_paren: bool
        括弧の中の語か (括弧の中は, 短い語の代わりに, 大文字で始まる
        先頭の語を求める. 例外の文は大文字で始まり, task: uplift や
        pip install pyarrow のような書き方は小文字で始まるため)

    Returns
    ----------
    like: bool
        英語の文らしいか
    """
    cleaned = [word.strip(".'-:;,!?") for word in words]
    cleaned = [word for word in cleaned if word]
    short = [word for word in cleaned if word.lower() in ENGLISH_WORDS]
    # 識別子 (read_audio) とファイルの名前 (x.csv) は普通の語に数えない
    others = [
        word for word in cleaned
        if word.lower() not in ENGLISH_WORDS
        and "_" not in word and "." not in word
    ]
    lower = any(word[0].islower() for word in others[1:])
    if in_paren:
        like = (
            len(cleaned) >= 2 and cleaned[0][0].isupper()
            and cleaned[0].lower() not in ENGLISH_WORDS and lower
        )
    else:
        like = bool(short) and lower

    return like


# ML-EDA の読み込みのエラーの文のうち, 画面の「読み方を決める」へ案内する文
READING_HINT = re.compile(r"「読み方を決める」で[^。]*。")

# ML-EDA の読み込みが, 選んだ文字コードで読めないときに添える案内 (この
# アプリの画面には「読み込みの設定」が無いので, 読み方の欄の言葉に替える)
ENCODING_HINT = re.compile(
    r"読み込みの設定で(文字コード|区切り文字)を選び直してください。?"
)

# 読み方の欄がある画面で, 上の案内の代わりに出す文 (選び直す項目の名前は
# 元の案内のまま. 欄の項目の名前と同じ)
ENCODING_SCREEN_HINT = r"「\1」で選び直してください。"

# 読み方を決める欄が無い画面で, 上の案内の代わりに出す文
NO_READING_HINT = (
    "この推論パッケージでは、画面で読み方を決められません。"
    "学習のときと同じ形のファイルを選んでください。"
)

# ML-Inference の読み込みのエラーで, ファイルの名前の前に付くことがある呼び方
FILE_ROLES = ("評価のデータ", "今の評価", "足すデータ")

# 理由の分からない, 読めないファイルの文 (推論と, 評価で測るときに出す)
UNREADABLE_FILE = (
    "{name} を読めません。学習のときと同じ読み方で読めるファイルかを確認して"
    "ください。"
)


def without_reading_hint(
    message: str, replacement: str = NO_READING_HINT
) -> str:
    """
    読み方を決める欄が使えない推論パッケージのために, エラーの文から
    「読み方を決める」への案内を除き, 代わりの文を添える関数

    Parameters
    ----------
    message: str
        エラーの文 (ML-EDA の読み込みの文を含むもの)
    replacement: str
        案内の代わりに添える文 (段をつなぐ推論では, 欄が見えていても
        正しい, 段の推論パッケージが欄の設定を使えないという文)

    Returns
    ----------
    replaced: str
        案内を除いた文 (案内が無ければ元の文のまま)
    """
    if not READING_HINT.search(message) and not ENCODING_HINT.search(
        message
    ):
        return message
    replaced = ENCODING_HINT.sub("", READING_HINT.sub("", message)) \
        + replacement

    return replaced


def screen_hint(message: str) -> str:
    """
    読み方を決める欄がある画面のために, ML-EDA の文の「読み込みの設定」
    への案内を, 欄の言葉に替える関数

    Parameters
    ----------
    message: str
        エラーの文 (ML-EDA の読み込みの文を含むもの)

    Returns
    ----------
    replaced: str
        「「文字コード」で選び直してください。」(区切り文字の案内なら
        「区切り文字」) に替えた文 (案内が無ければ元の文のまま)
    """
    replaced = ENCODING_HINT.sub(ENCODING_SCREEN_HINT, message)

    return replaced


def read_reason(error: ValueError, path: Path) -> Optional[str]:
    """
    ML-Inference が出す「… を読めません (…)。」という読み込みのエラーを,
    画面に出す文にする関数 (名前の前に, 何のファイルかが付いていてもよい)

    読み込み (ML-EDA) が書いた理由と直し方の文があれば, その文をそのまま
    返す (列の名前の行が学習のときと違うなど). 中の例外が英語の文なら,
    出さずに確認の方法を返す

    Parameters
    ----------
    error: ValueError
        推論か読み込みのエラー
    path: Path
        読んだファイル

    Returns
    ----------
    reason: Optional[str]
        画面に出す文 (読み込みのエラーでなければ None. 無いファイルや
        ディレクトリのエラーは, 呼ぶ側がそのまま出す)
    """
    text = str(error)
    for role in FILE_ROLES:
        text = text.removeprefix(f"{role} ")
    if not text.startswith((f"{path.name} を読めません (",
                            f"{path.name} を表として読めません (")):
        return None
    reason = user_reason(error.__cause__)
    if reason is None:
        reason = UNREADABLE_FILE.format(name=path.name)
    reason = screen_hint(reason)

    return reason


def read_input(
    bundle: ml_inference.Bundle, path: Path,
    options: Optional[dict[str, Any]]
) -> pd.DataFrame:
    """
    結果の入力のファイルを, 推論のときと同じ読み込みで読む関数

    ML-Inference の read_source で, 学習のときの読み込みと設定に結果の
    設定を上書きして読む (読めなければ形式を判定し直す)

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    path: Path
        入力のファイル
    options: Optional[dict[str, Any]]
        推論のときの読み込みの設定

    Returns
    ----------
    frame: pd.DataFrame
        読んだ表 (行の位置は推論の結果の行と同じ)

    Raises
    ----------
    ValueError
        読めない場合
    """
    try:
        data = ml_inference.read_source(bundle, path, options)
    except ValueError as error:
        reason = read_reason(error, path)
        if reason is None:
            raise
        raise ValueError(reason) from error
    frame: pd.DataFrame = data.frame.reset_index(drop=True)

    return frame


def unknown_columns(
    unused: Any, bundles: list[ml_inference.Bundle]
) -> Optional[list[str]]:
    """
    推論に使わなかった列のうち, どの段の学習のデータにも無かった列を返す
    関数

    学習のデータにあって学習で削除した列 (気象庁の CSV の最高気温など) は,
    学習のときも使っていないので, 推論の入力の注意に出さない (何も
    間違えていないのに, ユーザーが入力を疑うため). 学習の手順が作った
    特徴量の列 (時系列の過去の値の列 temp_lag1 など) も, モデルが使う列
    なので出さない (元のデータセットのテスト用の分割には, 作った後の列が
    入っているため)

    Parameters
    ----------
    unused: Any
        ML-Inference の unused_columns (推論に使わなかった列. 分からなけ
        れば None)
    bundles: list[ml_inference.Bundle]
        推論した推論パッケージ (段をつないだ推論は段の順)

    Returns
    ----------
    unknown: Optional[list[str]]
        学習のデータに無かった列 (unused が並びでなければ None)
    """
    if not isinstance(unused, list):
        return None
    known: set[str] = set()
    for bundle in bundles:
        info = bundle.dataset.info if bundle.dataset is not None else {}
        columns = (info.get("source") or {}).get("columns")
        if isinstance(columns, list):
            known.update(str(name) for name in columns)
        # 学習の手順が作った特徴量の列
        features = info.get("features")
        if isinstance(features, list):
            known.update(
                str(feature["name"]) for feature in features
                if isinstance(feature, dict) and "name" in feature
            )
    unknown = [str(name) for name in unused if str(name) not in known]

    return unknown


def rows_for(row: int, total: int, lag: bool) -> list[int]:
    """
    1 行の理由を求めるのに渡す行の位置を返す関数

    Parameters
    ----------
    row: int
        理由を見せる行の位置
    total: int
        入力の行の数
    lag: bool
        過去の値の列を作る推論パッケージか

    Returns
    ----------
    rows: list[int]
        渡す行の位置 (元の並び. 選んだ行を含む)
    """
    # 過去の値の列は前の行が要るので, 選んだ行までの続いた行
    if lag:
        rows = list(range(max(0, row - LAG_ROWS + 1), row + 1))
        return rows

    # 他は選んだ行と, 全体から等しい間隔で選んだ比べる行
    others = [i for i in range(total) if i != row]
    if len(others) > COMPARE_ROWS:
        picks = np.linspace(0, len(others) - 1, COMPARE_ROWS).round()
        others = [others[int(i)] for i in np.unique(picks)]
    rows = sorted([row, *others])

    return rows


def number_or_none(value: Any) -> Optional[float]:
    """
    有限の数を float に, 欠損と無限を None にする関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    number: Optional[float]
        数か None
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None

    return number


def row_reason(
    bundle: ml_inference.Bundle, frame: pd.DataFrame, row: int
) -> dict[str, Any]:
    """
    入力の表の 1 行の, 列ごとの予測の効きと理由を求める関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ (表か時系列)
    frame: pd.DataFrame
        入力の表
    row: int
        理由を見せる行の位置

    Returns
    ----------
    reason: dict[str, Any]
        row, measure (分類は probability, 回帰と予測は value), status,
        prediction, reason (効きの大きい 3 列の文. 無ければ None), effects
        (列と効き. 効きの絶対値の大きい順で, 求められない列は最後),
        errors (列の名前から求められない理由), rows (渡した行の数),
        repeats (並べ替えた回数)

    Raises
    ----------
    ValueError
        ML-Inference が求められない場合
    """
    # 選んだ行と比べる行だけを渡して求める
    rows = rows_for(row, len(frame), uses_lag(bundle))
    part = frame.iloc[rows].reset_index(drop=True)
    found = ml_inference.explain_rows(bundle, part, repeats=ROW_REPEATS)
    table = found["frame"]
    line = table.iloc[rows.index(row)]

    # 効きの大きい順 (求められない列は最後)
    prefix = "effect:"
    effects = [
        {"column": name[len(prefix):], "effect": number_or_none(line[name])}
        for name in found["columns"]
    ]
    effects.sort(key=lambda item: (
        item["effect"] is None, -abs(item["effect"] or 0.0)
    ))
    prediction = line.get("prediction")
    text = line.get("reason")
    reason = {
        "row": row,
        "measure": found["measure"],
        "status": str(line.get("status")),
        "prediction": None if pd.isna(prediction) else (
            number_or_none(prediction) if bundle.task != "classification"
            else str(prediction)
        ),
        "reason": text if isinstance(text, str) and text else None,
        "effects": effects,
        "errors": dict(found["errors"]),
        "rows": len(rows),
        "repeats": ROW_REPEATS,
    }

    return reason
