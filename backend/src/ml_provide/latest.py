"""
結論の型 (ML-Quest の conclusion_scope) に従って, 最新の行の答えを作る
モジュール

結論の型が latest (最新の答え) の結果は, 結論の頭を最新の行の答えにする
"""
import logging
import math
import re
from pathlib import Path
from typing import Any, Optional, cast

import pandas as pd
from ml_quest.apply import conclusion_scope, decision_threshold

from ml_provide.api import read_frame
from ml_provide.briefs import (
    ahead_of,
    count_text,
    decision_headline,
    has_unanswered,
    latest_brief,
    mapping,
    plain_total,
    rows_unit,
    short_text,
    split_words,
    trimmed_points,
)
from ml_provide.chains import CHAIN_DIR, action_text, read_table

LOGGER = logging.getLogger(__name__)

# 最新の行の答えとして返す行の数の上限 (系列ごとの最新の行)
MAX_LATEST = 50

# 時刻の文字の, 0 時ちょうどの時刻の部分 (日付だけを書くため)
MIDNIGHT = (" 00:00:00", "T00:00:00")

# 正解の列が複数の推論パッケージの, 列ごとの予測の列の頭
PREDICTION_OF = "prediction:"

# 1 期先から N 期先までの全てを当てるデータセットの, 予測の列の名前
# (元の列の名前と, 何期先か)
LEAD_COLUMN = re.compile(r"(.+)_lead([1-9][0-9]*)")


def scope_of(problem: Any) -> Optional[dict[str, Any]]:
    """
    問題の設定から結論の型を返す関数 (決められなければ None)

    Parameters
    ----------
    problem: Any
        問題の設定 (段に分けた問題は全体)

    Returns
    ----------
    scope: Optional[dict[str, Any]]
        ML-Quest の conclusion_scope の値 (scope, name, time_column,
        series_by, part). 問題が崩れているなどで決められなければ None
    """
    try:
        scope: Optional[dict[str, Any]] = conclusion_scope(problem)
    except (KeyError, TypeError, ValueError, AttributeError):
        LOGGER.warning("結論の型を決められません")
        scope = None

    return scope


def threshold_of(decided: Any) -> Optional[dict[str, Any]]:
    """
    結果の意思決定から, 行動するかを決める境目を返す関数

    式は画面に持たせず, ML-Quest の decision_threshold を呼ぶ (学習・評価の
    段階と同じ境目にするため)

    Parameters
    ----------
    decided: Any
        結果の decision (意思決定の結果. decision に決め方を持つ)

    Returns
    ----------
    threshold: Optional[dict[str, Any]]
        decision_threshold の値 (境目が決まらなければ None)
    """
    rules = mapping(decided).get("decision")
    try:
        threshold: Optional[dict[str, Any]] = decision_threshold(rules)
    except (KeyError, TypeError, ValueError, ArithmeticError):
        threshold = None

    return threshold


def time_text(value: Any) -> Optional[str]:
    """
    時刻の値を, 結論の文に書く文字にする関数

    Parameters
    ----------
    value: Any
        時刻の列の値

    Returns
    ----------
    text: Optional[str]
        0 時ちょうどなら日付だけにした文字 (空か欠損なら None)
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if text.lower() in ("", "nan", "nat", "none", "<na>"):
        return None
    for tail in MIDNIGHT:
        if text.endswith(tail):
            text = text[: -len(tail)]

    return text


def chain_times(place: Path, meta: dict[str, Any]) -> Optional[pd.Series]:
    """
    段をつないだ結果の行ごとの日付 (何期先を当てる段の target_time) を
    読む関数 (最終の答えの日付と同じ)

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    times: Optional[pd.Series]
        行ごとの日付 (何期先を当てる段が無ければ None)
    """
    for part in mapping(meta.get("chain")).get("parts", [])[:-1]:
        path = place / CHAIN_DIR / f"{part['index']}.csv"
        if part.get("horizon") and path.is_file():
            table = read_table(path)
            if "target_time" in table.columns:
                times: pd.Series = table["target_time"]
                return times

    return None


def row_times(
    place: Path, meta: dict[str, Any], frame: pd.DataFrame,
    scope: dict[str, Any]
) -> Optional[pd.Series]:
    """
    最新の行を決める行ごとの時刻を返す関数

    何期先を当てる結果は答えの日付 (target_time) を, 他は結論の型の時刻の
    列を使う

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身
    frame: pd.DataFrame
        予測の表 (段をつないだ結果は最後の段の表)
    scope: dict[str, Any]
        結論の型

    Returns
    ----------
    times: Optional[pd.Series]
        行ごとの時刻 (読めなければ None)
    """
    times = chain_times(place, meta) if meta.get("chain") else None
    if times is None and "target_time" in frame.columns:
        times = frame["target_time"]
    column = scope.get("time_column")
    if times is None and isinstance(column, str) and column in frame.columns:
        times = frame[column]
    if times is None or len(times) != len(frame):
        return None

    return times.reset_index(drop=True)


def basis_text(
    meta: dict[str, Any], frame: pd.DataFrame, row: int
) -> Optional[str]:
    """
    答えを何日までの値から出したかの文を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (ahead の time, lag, lag_freq を読む)
    frame: pd.DataFrame
        予測の表
    row: int
        答えの行の番号

    Returns
    ----------
    text: Optional[str]
        「2026-12-09 までの値から出した答え。」(行の時刻 − lag × lag_freq.
        何期前かが無い結果や, 行の時刻が読めなければ None)
    """
    ahead = mapping(meta.get("ahead"))
    lag, column = ahead.get("lag"), ahead.get("time")
    if not isinstance(lag, int) or isinstance(lag, bool) or not (
        isinstance(column, str) and column in frame.columns
    ):
        return None
    # (lag は lag の手順の間隔で数えた期の数. 0 なら間隔は要らない)
    try:
        step = pd.to_timedelta(str(ahead.get("lag_freq"))) if lag else (
            pd.Timedelta(0)
        )
    except ValueError:
        return None
    moment = pd.to_datetime(
        pd.Series([frame[column].iloc[row]]), errors="coerce", format="mixed"
    ).iloc[0]
    if pd.isna(moment):
        return None
    said = time_text((moment - step * lag).isoformat(sep=" "))
    text = f"{said} までの値から出した答え。" if said else None

    return text


def added_text(meta: dict[str, Any], unit: str) -> str:
    """
    推論のときに足した先の行の数を, 件数の後ろに添える文を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (ahead の added を読む)
    unit: str
        数える単位

    Returns
    ----------
    text: str
        「 (先の日の答えのために足した 1 日を含む) 」(足していなければ空)
    """
    added = mapping(meta.get("ahead")).get("added")
    if not isinstance(added, int) or isinstance(added, bool) or added < 1:
        return ""
    text = f" (先の日の答えのために足した {count_text(added)} {unit}を含む) "

    return text


def row_answer(
    frame: pd.DataFrame, row: int, meta: dict[str, Any]
) -> tuple[Optional[str], bool]:
    """
    1 行の答えと, 行動する行かを返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表
    row: int
        行の番号
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    answer: Optional[str]
        意思決定があれば行動 (傘を持っていく など), 無ければ判断か予測
        (作れなければ None)
    acting: bool
        意思決定で行動する行か (意思決定が無ければ False)
    """
    decided = mapping(meta.get("decision"))
    kind = mapping(decided.get("decision")).get("type")
    if decided and "action" in frame.columns:
        value = str(frame["action"].iloc[row]).strip()
        answer = action_text(value, kind, mapping(meta.get("problem_terms")))
        acting = value == "True" or (
            kind == "quantity" and answer not in (None, "足さない")
        )
        return answer, acting
    # 量の予測は結論の 1 文と同じ有効数字 4 桁. 正解の列が複数なら, 列ごと
    # の予測を「temp_mean 12.67、humidity 68.86」の形に並べる (ML-Inference
    # は値の区分 bands を最初の列にだけ当てるので, 判断の列より先に見る)
    amount = meta.get("task") in ("regression", "forecasting")
    columns = multi_columns(frame)
    if columns:
        # (1 期先からの全てを当てた列は, 列の名前でなく何期先かで書く)
        ranged = lead_target(columns, meta) is not None
        labels = [
            f"{index} 期先" if ranged else name[len(PREDICTION_OF):]
            for index, name in enumerate(columns, start=1)
        ]
        said = [
            f"{label} {text}"
            for label, name in zip(labels, columns, strict=True)
            if (text := value_of(frame[name].iloc[row], amount)) is not None
        ]
        return ("、".join(said) if said else None), False
    value = ""
    if "decision" in frame.columns:
        value = str(frame["decision"].iloc[row]).strip()
    if value and value.lower() != "nan":
        return value, False
    if "prediction" not in frame.columns:
        return None, False
    answer = value_of(frame["prediction"].iloc[row], amount)

    return answer, False


def multi_columns(frame: pd.DataFrame) -> list[str]:
    """
    正解の列が複数の推論パッケージの, 列ごとの予測の列を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表

    Returns
    ----------
    columns: list[str]
        prediction:<列> の列 (2 つ以上のときだけ. 1 つ以下なら空)
    """
    columns = [str(name) for name in frame.columns
               if str(name).startswith(PREDICTION_OF)]

    return columns if len(columns) > 1 else []


def lead_target(columns: list[str], meta: dict[str, Any]) -> Optional[str]:
    """
    1 期先から N 期先までの全てを当てた予測なら, 元の列の名前を返す関数

    Parameters
    ----------
    columns: list[str]
        列ごとの予測の列 (multi_columns の値)
    meta: dict[str, Any]
        result.yaml の中身 (horizon を読む)

    Returns
    ----------
    target: Optional[str]
        元の列の名前 (列が 1 つの列の 1 期先から horizon 期先までの順に並んで
        いなければ None)
    """
    found = [
        LEAD_COLUMN.fullmatch(name[len(PREDICTION_OF):]) for name in columns
    ]
    names = {match.group(1) for match in found if match}
    steps = [int(match.group(2)) for match in found if match]
    if len(names) != 1 or len(columns) != ahead_of(meta) or (
        steps != list(range(1, len(columns) + 1))
    ):
        return None

    return names.pop()


def value_of(value: Any, amount: bool) -> Optional[str]:
    """
    予測の 1 つの値を, 結論の文に書く文字にする関数

    Parameters
    ----------
    value: Any
        予測の値
    amount: bool
        量の予測か (量なら有効数字 4 桁に丸める. クラスの名前は丸めない)

    Returns
    ----------
    text: Optional[str]
        書いた値 (空か欠損と, 量の無限大は None)
    """
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    text = str(value).strip()
    if text.lower() in ("", "nan", "none", "<na>", "nat"):
        return None
    if amount:
        try:
            number = float(text)
        except ValueError:
            return text
        if not math.isfinite(number):
            return None
        text = short_text(number)

    return text


def latest_from(
    place: Path, meta: dict[str, Any], frame: pd.DataFrame
) -> Optional[dict[str, Any]]:
    """
    予測の表から, 最新の行 (系列があれば系列ごと) の答えを作る関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ (段をつないだ結果の日付を読む)
    meta: dict[str, Any]
        result.yaml の中身 (conclusion_scope, decision, problem_terms)
    frame: pd.DataFrame
        予測の表 (今の意思決定の行動を持つ)

    Returns
    ----------
    latest: Optional[dict[str, Any]]
        time (最新の時刻), answer (1 行なら答え, 最新の行が複数なら None),
        text (結論の頭の 1 文. 句点なし), note (補足の 1 文), rows (最新の
        行ごとの time, series, answer. MAX_LATEST 行まで), unanswered
        (答えが出なかった行の数. 理由の箇条の頭を決める). 結論の型が latest
        でないか, 最新の行を決められなければ None
    """
    scope = mapping(meta.get("conclusion_scope"))
    if scope.get("scope") != "latest" or frame.empty:
        return None
    frame = frame.reset_index(drop=True)
    times = row_times(place, meta, frame, scope)
    if times is None:
        return None

    # 予測できた行のうち, 時刻が最も新しい行 (系列があれば系列ごと)
    parsed = pd.to_datetime(times, errors="coerce")
    ok = frame["status"].astype(str) == "ok" if (
        "status" in frame.columns
    ) else pd.Series(True, index=frame.index)
    usable = ok & parsed.notna()
    if not usable.any():
        return None
    # 系列を分ける列が表に無ければ, 系列ごとの最新を選べない
    series = [str(name) for name in scope.get("series_by") or []]
    if any(name not in frame.columns for name in series):
        return None
    picked = frame.index[usable]
    if series:
        keys = frame.loc[picked, series].astype(str).agg("\x1f".join, axis=1)
        newest = parsed[picked].groupby(keys).idxmax()
        rows = sorted(int(row) for row in newest.tolist())
    else:
        # 系列を分ける列を答えていなくても, 店ごとの行のように同じ時刻の行が
        # 並ぶことがある. 1 行だけを選ぶと 1 店分が全体の答えに見えるので,
        # 最も新しい時刻の行は全て残す
        newest = parsed[picked]
        rows = [int(row) for row in newest.index[newest == newest.max()]]

    # 最新の行ごとの答え
    found = []
    acting = 0
    for row in rows:
        said, act = row_answer(frame, row, meta)
        acting += int(act)
        found.append({
            "time": time_text(times.iloc[row]),
            "series": {name: str(frame[name].iloc[row]) for name in series},
            "answer": said,
        })
    newest_time = time_text(times.iloc[rows[int(parsed[rows].argmax())]])
    unit = rows_unit(meta)
    total = count_text(int(usable.sum()))
    # 1 期先からの全てを当てた行の target_time は, いちばん先の期のもの. 間隔を
    # 決めずに行の数でずらしたデータには target_time が無く, 行の時刻は予測の
    # 起点なので「まで」とは書けない
    columns = multi_columns(frame)
    target = lead_target(columns, meta)
    lasting = "まで" if target and "target_time" in frame.columns else ""
    answer: Optional[str] = None
    if len(found) == 1:
        answer = cast(Optional[str], found[0]["answer"])
        if answer is None:
            return None
        decided = bool(meta.get("decision")) and "action" in frame.columns
        text = (
            # (量を足す答えは数から始まるので空ける)
            f"{newest_time} は{' ' if answer[:1].isdigit() else ''}{answer}"
            if decided
            # (列ごとの予測を並べた答えは, 括弧で囲まない)
            else f"{newest_time} {lasting}の {target} の答えは {answer}"
            if target
            else f"{newest_time} の答えは {answer}" if columns
            else f"{newest_time} の答えは「{answer}」"
        )
        # 前の段で予測できなかった行 (表の「予測なし」) があれば, 表の行の
        # 数と答えが出た行の数の両方を書く (表の件数と食い違って見えない
        # ように)
        rows_text = count_text(len(frame))
        note = (
            f"推論した {total} {unit}{added_text(meta, unit)}のうち、"
            "日付が最も新しい答え。"
            if rows_text == total else
            f"推論した {rows_text} {unit}{added_text(meta, unit)}のうち、"
            f"答えが出たのは {total} {unit}。その中で日付が最も新しい答え。"
        )
        basis = basis_text(meta, frame, rows[0])
        if basis:
            note = f"{basis}{note}"
    else:
        headline = decision_headline({
            **meta,
            "decision": {
                **mapping(meta.get("decision")),
                "summary": {"rows": len(found), "acting": acting},
            },
        }) if meta.get("decision") else None
        text = (
            f"{newest_time} は {headline}" if headline
            else f"{newest_time} {lasting}の {count_text(len(found))} "
            "件の答えを出した"
        )
        chosen = f"{'、'.join(series)} ごとに" if series else "日付が"
        note = (
            f"推論した行{added_text(meta, '行')}のうち、{chosen}"
            f"最も新しい行の答え ({count_text(len(found))} 件)。"
        )
    latest = {
        "time": newest_time, "answer": answer, "text": text, "note": note,
        "rows": found[:MAX_LATEST],
        "unanswered": len(frame) - int(usable.sum()),
    }

    return latest


def latest_of(
    place: Path, meta: dict[str, Any],
    frame: Optional[pd.DataFrame] = None
) -> Optional[dict[str, Any]]:
    """
    結果の最新の行の答えを返し, 作れなければ None を返す関数 (1 つの結果
    のために一覧の全体をエラーにしないため)

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身
    frame: Optional[pd.DataFrame] = None
        予測の表 (省くと保存した表を読む. 前提を変えて試すときは試した表)

    Returns
    ----------
    latest: Optional[dict[str, Any]]
        latest_from の値 (結論の型が latest でなければ None)
    """
    if mapping(meta.get("conclusion_scope")).get("scope") != "latest":
        return None
    try:
        table = read_frame(place, meta) if frame is None else frame
        latest = latest_from(place, meta, table)
    except (OSError, KeyError, TypeError, ValueError, IndexError):
        LOGGER.warning("最新の行の答えを作れません")
        latest = None

    return latest


def result_brief(
    place: Path, meta: dict[str, Any],
    brief: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    結果の要約に, 結論の型が latest なら最新の行の答えを入れる関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身
    brief: Optional[dict[str, Any]]
        要約 (確かさをそろえた後のもの. 要約を持たない結果は None)

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        latest_brief で直し, 理由の箇条を trimmed_points で上限までにし,
        分割の結果の言い方を split_words で直した要約
    """
    if brief is None:
        return None

    latest = latest_of(place, meta)
    found = latest_brief(
        brief, latest, plain_total(meta, has_unanswered(latest))
    )
    # 箇条の数の上限はここだけで決める (画面とスマホは切らずに出す)
    points = found.get("points")
    if isinstance(points, list):
        found = {**found, "points": trimmed_points(points)}

    return split_words(found, meta)
