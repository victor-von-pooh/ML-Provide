from pathlib import Path

import pytest

from ml_provide.reasons import read_reason, user_reason

# 読み込み (ML-EDA) が前に出していた, 英語の例外の文を中に含む文
# (音声は libsndfile, 軌跡の表は pandas と pyarrow の文)
ENGLISH_REASONS = [
    "a.wav を読めません (Error opening 'a.wav': File contains data in "
    "an unknown format.)。",
    "a.mp3 を読めません (Error opening 'a.mp3': Format not recognised.)。",
    "表を CSV として読めません (Error tokenizing data. C error: Expected "
    "3 fields in line 5, saw 4)。",
    "表を Parquet として読めません (Parquet magic bytes not found in "
    "footer. Either the file is corrupted or this is not a parquet "
    "file.)。",
    "a.csv を読めません (Permission denied: 'a.csv')。",
    "a.wav を読めません (Unsupported format)。",
]

# 手元の絶対パスを含む文 (点群の読み込みが前に出していた文と, OS ごと
# の場所)
PATH_REASONS = [
    "/Users/someone/data/points はディレクトリではありません。",
    "/home/someone/points はディレクトリではありません。",
    "/srv/points/2024 はディレクトリではありません。",
    "~/points はディレクトリではありません。",
    "C:\\Users\\someone\\points はディレクトリではありません。",
    "\\\\server\\share\\points はディレクトリではありません。",
    "読めません ('/Users/someone/a.wav')。",
]

# 今も画面に出す, 日本語の文 (列の名前やファイルの名前を含むもの)
KEPT_REASONS = [
    "raw.csv を表として読めません。列の名前の行 (「Date,Max Temperature "
    "in C」) は 2 列ですが、データの行は 3 列あります。先頭に説明の行が"
    "ある CSV のようです。「読み方を決める」で、列の名前の行、データの"
    "始まる行、使う列を選ぶと読めます。",
    "raw.csv を表として読めません。5 行目は 4 列で、それより前の行の 3 "
    "列と違います。区切り文字か列の名前の行が合っていないか、値の中の"
    "区切り文字が引用符で囲まれていない可能性があります。",
    "表に Sepal Length, Petal Width の列がありません。列の名前を直して"
    "ください。",
    "inference.yaml の形が違います。学習のときの推論パッケージを選んで"
    "ください。",
    "a.mp3 の MP3 は、この libsndfile (1.0.31) では読めません "
    "(1.1 以上が必要です)。",
    "速さ (km/h) の列に数でない値があります。",
    "points はディレクトリではありません。",
    "データ/train/x.csv はディレクトリではありません。",
    "文の列 Date of Birth がありません。",
    "文の列 Sales By Region がありません。",
    "表に Number of Rooms, Sepal Length の列がありません。",
    "日付の列 date が日付ではありません (float64)。",
    "予測の表に行の id Date of Birth の行がありません。",
    "parquet を読むには pyarrow が必要です (pip install pyarrow)。",
    "効果を見積もる (task: uplift) には結果の列 (target) が必要です。",
    "表を CSV として読めません。引用符 (\") の閉じ忘れが無いかと、"
    "区切りがカンマになっているかを見てください。",
]


@pytest.mark.parametrize("message", ENGLISH_REASONS + PATH_REASONS)
def test_user_reason_hides_english_and_paths(message: str) -> None:
    """
    英語の例外の文と手元の絶対パスを含む文を, 画面に出さないことを
    確かめる関数

    Parameters
    ----------
    message: str
        読み込みのエラーの文
    """
    assert user_reason(ValueError(message)) is None


@pytest.mark.parametrize("message", KEPT_REASONS)
def test_user_reason_keeps_japanese(message: str) -> None:
    """
    列の名前やファイルの名前を含む日本語の文を, 今までどおり出すことを
    確かめる関数

    Parameters
    ----------
    message: str
        読み込みのエラーの文
    """
    assert user_reason(ValueError(message)) == message


@pytest.mark.parametrize("message", ENGLISH_REASONS + PATH_REASONS)
def test_read_reason_falls_back(message: str) -> None:
    """
    通さなかった文が, 読めなかったという一般の文に置き換わることを
    確かめる関数

    Parameters
    ----------
    message: str
        読み込みのエラーの文
    """
    path = Path("a.wav")
    error = ValueError(f"{path.name} を読めません (中の理由)。")
    error.__cause__ = ValueError(message)
    reason = read_reason(error, path)
    assert reason == (
        "a.wav を読めません。学習のときと同じ読み方で読めるファイルかを"
        "確認してください。"
    )


def test_read_reason_keeps_table_reason() -> None:
    """
    表の読み込みが書いた理由と直し方の文を, そのまま出すことを確かめる
    関数
    """
    path = Path("raw.csv")
    error = ValueError(f"{path.name} を読めません (中の理由)。")
    error.__cause__ = ValueError(KEPT_REASONS[0])
    assert read_reason(error, path) == KEPT_REASONS[0]
