"""
文を書くモデルの推論の結果で, 渡した文と書いた文を並べて見せるための処理

書いた文は, 人が読んで初めて使えるかが分かる. 結論のすぐ下で読めるように, 表の
どの列が渡した文で, どの列が正解の文かを結果に残す
"""
from typing import Any, Optional

import ml_inference
import pandas as pd
from ml_inference.language import asked_talk
from ml_inference.truth import INPUT_MARK

from ml_provide.writings import stopped_count

# 文を読む推論パッケージの種類. ほかの種類 (音声や画像) に渡すのは文でなくファイル
TEXT_KIND = "text"

# 1 行に 1 つの文を書いたファイルを読むときの, 文の列の名前 (ML-EDA が付ける)
LINE_COLUMN = "text"

# 長さの上限で書き終えたかの列 (言語モデルの推論パッケージだけ)
CUT_COLUMN = "cut"

# 書かせ方 (対話の返事か, 文の続きか)
REPLY = "reply"
CONTINUE = "continue"

# 言語モデルの結果の, 正解の文と比べない理由と, 次にすること
UNCOMPARED = (
    "良い文は 1 つとは限らないので、正解の文とは比べていません。"
)
READ_NEXT = {
    REPLY: "渡した文と返事を並べて読み、そのまま使えるかを人が確認してください。",
    CONTINUE: "渡した文と続きを並べて読み、そのまま使えるかを人が確認してくださ"
              "い。",
}


def shown_column(names: Any, columns: list[str]) -> Optional[str]:
    """
    候補の列のうち, 表に最初にある列の名前を返す関数

    Parameters
    ----------
    names: Any
        候補の列の名前 (無い候補は None)
    columns: list[str]
        表の列の名前

    Returns
    ----------
    column: Optional[str]
        列の名前 (どれも無ければ None). 結果の列と同じ名前なら, 名前を変えて残
        した「(入力)」付きの列
    """
    for name in names:
        if name is None:
            continue
        for column in (f"{name}{INPUT_MARK}", str(name)):
            if column in columns:
                return column

    return None


def written_meta(
    bundle: ml_inference.Bundle, result: dict[str, Any],
    options: Optional[dict[str, Any]], how: Optional[dict[str, Any]] = None
) -> Optional[dict[str, Any]]:
    """
    文を書いた結果に残す, 渡した文の列, 正解の文の列, 書かせ方を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論した推論パッケージ
    result: dict[str, Any]
        ML-Inference の infer の結果 (frame を持つ)
    options: Optional[dict[str, Any]]
        読み込みの設定 (text_column で文の列を選んだとき)
    how: Optional[dict[str, Any]] = None
        言語モデルの動かし方. device (計算したデバイス), switched (CPU に切り替
        えた理由), seconds (1 件を書くのにかかった秒), first (先頭だけを渡した件の
        数), total (ファイルにある件の数)

    Returns
    ----------
    written: Optional[dict[str, Any]]
        次のもの (文を書かない推論パッケージは None). given (渡した文の列か,
        渡したファイルの列. 無ければ None), parts (2 つ以上の列をつないで渡した
        ときの, つないだ順の name (学習に使った列の名前) と column (表の列). こ
        のとき given は None. ほかは None), file (given がファイルか), truth
        (正解の文の列. 比べなければ None), way (言語モデルの書かせ方. REPLY か
        CONTINUE. ほかは None), limit (言語モデルに書かせる長さの上限のトークン
        の数. ほかは None), cut (その上限で途中で切れた件の数. ほかは None),
        device (言語モデルを計算したデバイス. ほかは None), switched (CPU に切
        り替えた理由. 切り替えなければ None), seconds (言語モデルが 1 件を書く
        のにかかった秒. 書いた件が無いか, ほかは None), first と total (言語モデ
        ルにファイルの先頭だけを渡したときの, 渡した件の数と, ファイルにある件の
        数. ほかは None), stopped (言語モデルを途中で止めたので書かなかった件の
        数. 止めていないか, ほかは None)
    """
    if bundle.form != "text":
        return None
    frame: pd.DataFrame = result["frame"]
    columns = [str(name) for name in frame.columns]
    reads = bundle.kind == TEXT_KIND
    info = {} if bundle.from_noise else bundle.dataset.info
    given = shown_column(
        ((options or {}).get("text_column"), info.get("text_column"),
         LINE_COLUMN) if reads else ("path",), columns
    )
    truth = (result.get("truth_metric") or {}).get("column")
    language = bundle.info.get("language")
    told = language if isinstance(language, dict) else None
    parts = [] if told is None else joined_parts(told, columns)
    if parts:
        given = None
    written = {
        "given": given, "parts": parts or None,
        "file": given is not None and not reads,
        "truth": shown_column((truth,), columns),
        "way": None if told is None else (
            REPLY if told.get("chat") else CONTINUE
        ),
        "limit": None if told is None else told.get("new_tokens"),
        "cut": None if told is None or CUT_COLUMN not in columns else int(
            sum(value is True for value in frame[CUT_COLUMN].tolist())
        ),
        **run_facts({} if told is None else how or {}, frame),
    }

    return written


def joined_parts(
    language: dict[str, Any], columns: list[str]
) -> list[dict[str, str]]:
    """
    2 つ以上の列をつないで渡した表の, つないだ列を返す関数

    Parameters
    ----------
    language: dict[str, Any]
        推論パッケージの language の欄
    columns: list[str]
        表の列の名前

    Returns
    ----------
    parts: list[dict[str, str]]
        つないだ順の name (学習に使った列の名前) と column (表の列). 1 つの列だ
        けを読むモデルは空
    """
    names = language.get("columns") or []
    parts = [
        {"name": str(name), "column": column} for name in names
        if (column := shown_column((name,), columns)) is not None
    ]

    return parts


def run_facts(how: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    """
    言語モデルの動かし方のうち, 結果に残すものを返す関数

    Parameters
    ----------
    how: dict[str, Any]
        written_meta の how (言語モデルでなければ空)
    frame: pd.DataFrame
        予測の表

    Returns
    ----------
    facts: dict[str, Any]
        written_meta の device, switched, seconds, first, total, stopped
    """
    total, first = how.get("total"), how.get("first")
    partial = total is not None and first is not None and first < total
    seconds = how.get("seconds")
    facts = {
        "device": how.get("device"), "switched": how.get("switched"),
        "seconds": None if seconds is None else round(seconds, 3),
        "first": first if partial else None,
        "total": total if partial else None,
        "stopped": (stopped_count(frame) or None) if how else None,
    }

    return facts


def given_talks(
    meta: dict[str, Any], frame: pd.DataFrame
) -> Optional[list[Optional[list[dict[str, str]]]]]:
    """
    言語モデルに会話を渡した行の, モデルに渡した発言の並びを返す関数

    表の列は会話を 1 つの文字にして持つので, 画面で発言ごとに読めるように分ける

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (written は written_meta の値)
    frame: pd.DataFrame
        予測の表の, 返す行

    Returns
    ----------
    talks: Optional[list[Optional[list[dict[str, str]]]]]
        行ごとの, 発言の並び (role と content. 会話でない行は None). 言語モデル
        の結果でないか, 渡した文の列が無ければ None
    """
    written = meta.get("written")
    if not isinstance(written, dict) or written.get("way") is None or (
        written.get("given") not in frame.columns
    ):
        return None
    talks = [asked_talk(value)[0] for value in frame[written["given"]]]

    return talks


def written_lines(
    meta: dict[str, Any], rows: str, skipped_note: Optional[str]
) -> Optional[tuple[str, str, Optional[str]]]:
    """
    言語モデルの結果の, 結論の文を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (written は written_meta の値)
    rows: str
        書いた件の数
    skipped_note: Optional[str]
        書かなかった件の数と理由の文 (無ければ None)

    Returns
    ----------
    lines: Optional[tuple[str, str, Optional[str]]]
        決めたこと, 見出し, 見出しに添える文 (言語モデルの結果でなければ None)
    """
    written = meta.get("written")
    if not isinstance(written, dict) or written.get("way") is None:
        return None
    reply = written["way"] == REPLY
    # (途中で止めた結果を, 全ての件の結果と読み違えないように)
    given = (meta.get("summary") or {}).get("rows")
    if written.get("stopped") and isinstance(given, int):
        rows = f"{given:,} 件のうち {rows}"
    did = f"{rows} 件に返事を書" if reply else f"{rows} 件の続きを書"
    cut = written.get("cut")
    first, total = written.get("first"), written.get("total")
    part = (
        f"先頭の {first:,} 件だけに書かせました。ファイルには {total:,} 件あり"
        "ます。" if first and total else ""
    )
    note = (
        f"学習のときに決めた長さの上限 ({written.get('limit')} トークン) に届"
        f"いて、途中で切れた{'返事' if reply else '文'}は {cut:,} 件。"
        if isinstance(cut, int) and cut > 0 else ""
    )

    return f"{did}きました。", f"{did}いた", (
        f"{part}{note}{skipped_note or ''}" or None
    )


def read_next(meta: dict[str, Any]) -> Optional[str]:
    """
    言語モデルの結果の, 次にすることの文を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (written は written_meta の値)

    Returns
    ----------
    text: Optional[str]
        文 (言語モデルの結果でなければ None)
    """
    written = meta.get("written")
    if not isinstance(written, dict):
        return None

    return READ_NEXT.get(str(written.get("way")))
