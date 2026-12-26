from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any, Optional

import ml_inference
import pandas as pd
from ml_inference.predict import lead_step

from ml_provide.checks import (
    CLASSIFICATION,
    UNDECIDED,
    learned_rows,
    result_check,
)
from ml_provide.class_words import label_text
from ml_provide.metric_table import CLASS_METRIC
from ml_provide.rivals import current_values

# 先の日の答え合わせ. 各行の答えを, 答えの日の行の正解の列と比べる

# 予測の表に書く実際の値の列と, 答えの時刻の列
ACTUAL = "actual"
TARGET_TIME = "target_time"

# 行の分け方 (比べる行, まだ分からない行, 実際の値が無い行)
KNOWN = "known"
PENDING = "pending"
MISSING = "missing"

# 時刻の列を読めないときのエラー (時刻帯の混ざりや, 時刻帯の有無の違い)
TIME_ERRORS = (ValueError, TypeError, OverflowError)


def ahead_rule(
    bundle: ml_inference.Bundle, part: Optional[str] = None
) -> Optional[dict[str, Any]]:
    """
    推論パッケージの正解を先へずらす手順から, 答え合わせのずらし方を返す
    関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        何期先を当てる推論パッケージ
    part: Optional[str] = None
        段の名前 (単独の結果は None)

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        horizon, part, time (時刻の列), freq (ずらす間隔). ずらす手順が
        無いか, 時刻でずらさないか, 系列を分けるか, まとめて当てる手順
        なら None
    """
    # 系列ごとに合わせる仕組みと, 1 から h 期先までの列は扱わない. 行で
    # ずらす手順は, 行の順が時刻の順で欠けが無いかを確かめられないので
    # 扱わない (別の日の値と黙って比べないため)
    spec = lead_step(bundle)
    if not isinstance(spec, dict) or spec.get("by") or (
        spec.get("mode") == "range"
    ):
        return None
    horizon = spec.get("horizon")
    time = spec.get("time")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or (
        horizon < 1
    ) or not isinstance(time, str) or not time:
        return None
    rule = {
        "horizon": horizon, "part": part, "time": time,
        "freq": freq_name(spec.get("freq")),
    }

    return rule


def newest_basis(
    parts: list[tuple[ml_inference.Bundle, list[str]]]
) -> tuple[Optional[int], Optional[ml_inference.Bundle]]:
    """
    答えが何期前までの値から出るかと, 先の行の時刻の進め方を持つ推論
    パッケージを返す関数 (段をつないだ推論と, 推論パッケージ 1 つの推論で
    使う. 1 つの推論は段が 1 つで受け取る列が無いとみなす)

    Parameters
    ----------
    parts: list[tuple[ml_inference.Bundle, list[str]]]
        段の順の (推論パッケージ, 前の段から受け取る列)

    Returns
    ----------
    lag: Optional[int]
        ML-Inference の newest_lag を段ごとに求め (前の段から受け取る列は
        数えない), その最も小さい値. 次の場合は None (先の行を足さず,
        何日までの値かも書かない): どの段も数えられない, given なしの
        newest_lag が None の段がある (学習に使う列が分からない),
        newest_lag が 1 以上なのに時刻の進め方が決まらない段がある
        (時刻でずらす lag どうしで freq が違うなど)
    base: Optional[ml_inference.Bundle]
        時刻でずらす lag を持つ最初の段の推論パッケージ (無ければ None)
    """
    # 段ごとに, ユーザーのファイルから読む値のうち最も新しい値が何期前か
    # (コピーした値を読んで誤った答えを出しうる段が 1 つでもあれば足さない)
    lags = []
    base = None
    for bundle, given in parts:
        plain = ml_inference.newest_lag(bundle)
        timed = bool(ml_inference.time_keys(bundle))
        if plain is None or (plain >= 1 and not timed):
            return None, None
        found = ml_inference.newest_lag(bundle, given=given)
        if found is not None:
            lags.append(found)
        if base is None and timed:
            base = bundle
    lag = min(lags) if lags else None

    return lag, base


def lag_columns(
    parts: list[tuple[ml_inference.Bundle, list[str]]], count: int
) -> list[str]:
    """
    先の行を足す前に, 最後の行で空でないことを確かめる列を返す関数

    Parameters
    ----------
    parts: list[tuple[ml_inference.Bundle, list[str]]]
        段の順の (推論パッケージ, 前の段から受け取る列)
    count: int
        足す行の数 (newest_basis の lag)

    Returns
    ----------
    columns: list[str]
        段ごとの ML-Inference の lag_columns (前の段から受け取る列は除き,
        within に count を渡して, 足した行が最後の行の値を読む列だけ) を
        合わせた列 (名前の順. 時刻の進め方を決める段のほかにも, lag で
        値を読む段があるため)
    """
    columns = sorted({
        column for bundle, given in parts
        for column in ml_inference.lag_columns(
            bundle, given=given, within=count
        )
    })

    return columns


def lag_freq(bundle: Optional[ml_inference.Bundle]) -> Optional[str]:
    """
    時刻でずらす lag の 1 期の間隔を返す関数

    Parameters
    ----------
    bundle: Optional[ml_inference.Bundle]
        newest_basis の base

    Returns
    ----------
    freq: Optional[str]
        時刻でずらす最初の lag の freq (無ければ None)
    """
    if bundle is None or bundle.dataset is None:
        return None
    for spec in bundle.dataset.recipe.get("steps", []):
        if spec.get("op") == "lag" and spec.get("time") and spec.get("freq"):
            return str(spec["freq"])

    return None


def with_lag(
    rule: Optional[dict[str, Any]], lag: Optional[int],
    base: Optional[ml_inference.Bundle], added: int
) -> Optional[dict[str, Any]]:
    """
    答え合わせのずらし方に, 何期前までの値から答えたかと足した行の数を
    足す関数

    Parameters
    ----------
    rule: Optional[dict[str, Any]]
        ahead_rule のずらし方 (None なら答え合わせをしない結果)
    lag: Optional[int]
        newest_basis の lag
    base: Optional[ml_inference.Bundle]
        newest_basis の base
    added: int
        推論のときに足した先の行の数

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        lag, lag_freq, added を足したずらし方 (rule が None なら None)
    """
    if rule is None:
        return None
    rule = {**rule, "lag": lag, "lag_freq": lag_freq(base), "added": added}

    return rule


def freq_name(freq: Any) -> str:
    """
    ずらす間隔を, 画面の言葉を決める名前にそろえる関数

    Parameters
    ----------
    freq: Any
        lead の freq (省くと 1 日)

    Returns
    ----------
    name: str
        1 日, 1 時間, 1 週間なら 1D, 1H, 1W. それ以外は元の文字
    """
    text = str(freq) if isinstance(freq, str) and freq else "1D"
    try:
        step = pd.to_timedelta(text)
    except (ValueError, TypeError):
        return text
    names = {pd.Timedelta(days=1): "1D", pd.Timedelta(hours=1): "1H",
             pd.Timedelta(weeks=1): "1W"}
    name = names.get(step, text)

    return name


def stamp_of(value: Any) -> Any:
    """
    1 つの時刻の値を読む関数 (読めない値は NaT)

    Parameters
    ----------
    value: Any
        時刻の値 (文字か日時)

    Returns
    ----------
    stamp: Any
        pd.Timestamp (時刻帯は値のまま) か NaT
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NaT
    try:
        stamp = pd.Timestamp(
            value if isinstance(value, (pd.Timestamp, datetime))
            else str(value).strip()
        )
    except TIME_ERRORS:
        return pd.NaT

    return stamp


def read_times(column: pd.Series) -> pd.Series:
    """
    時刻の列を, 時刻帯を値のままにして読む関数

    Parameters
    ----------
    column: pd.Series
        時刻の列

    Returns
    ----------
    times: pd.Series
        日時の型の列 (時刻帯が 1 つにそろう列) か, 値ごとに読んだ
        pd.Timestamp か NaT の列 (時刻帯の有無や時刻帯が混ざる列)
    """
    if pd.api.types.is_datetime64_any_dtype(column):
        return column
    times = pd.Series(
        [stamp_of(value) for value in column], index=column.index,
        dtype=object
    )

    return times


def shared_zone(columns: list[pd.Series]) -> Optional[tzinfo]:
    """
    時刻帯のある値に共通する時刻帯を返す関数

    Parameters
    ----------
    columns: list[pd.Series]
        read_times で読んだ列

    Returns
    ----------
    zone: Optional[tzinfo]
        時刻帯のある日時の型の列があれば, その列の時刻帯 (夏時間のある
        名前付きの時刻帯も, そのまま使う. 列どうしで違えば None). 無けれ
        ば, 文字の列の時刻帯のある値が全て同じ協定世界時との差のとき,
        その差の時刻帯. 時刻帯のある値が無いか, 差が 2 つ以上あれば None
        (夏時間をまたぐ文字の列は差が 2 つになる)
    """
    typed: dict[str, tzinfo] = {}
    offsets = set()
    for column in columns:
        if pd.api.types.is_datetime64_any_dtype(column):
            zone = getattr(column.dt, "tz", None)
            if zone is not None:
                typed[str(zone)] = zone
            continue
        for stamp in column.dropna():
            offset = stamp.utcoffset()
            if offset is not None:
                offsets.add(offset)
    if typed:
        return next(iter(typed.values())) if len(typed) == 1 else None
    found = timezone(offsets.pop()) if len(offsets) == 1 else None

    return found


def as_times(column: pd.Series, zone: Optional[tzinfo] = None) -> pd.Series:
    """
    時刻の列を, 協定世界時の日時に読む関数 (読めない値は欠損)

    時刻帯のある値は協定世界時に直す. 時刻帯の無い値は zone の時刻と
    みなし, zone が無ければ協定世界時とみなす

    Parameters
    ----------
    column: pd.Series
        read_times で読んだ時刻の列
    zone: Optional[tzinfo] = None
        時刻帯の無い値の時刻帯 (shared_zone)

    Returns
    ----------
    times: pd.Series
        日時

    Raises
    ----------
    ValueError, TypeError, OverflowError
        時刻として読めない場合
    """
    place = zone or timezone(timedelta(0))
    if pd.api.types.is_datetime64_any_dtype(column):
        localized: pd.Series = (
            column if getattr(column.dt, "tz", None) is not None
            else column.dt.tz_localize(
                place, ambiguous="NaT", nonexistent="shift_forward"
            )
        ).dt.tz_convert("UTC")
        return localized

    def utc(stamp: Any) -> Any:
        """1 つの値を協定世界時に直す (時刻帯が無ければ place の時刻)"""
        if pd.isna(stamp):
            return pd.NaT
        if stamp.tzinfo is None:
            stamp = stamp.tz_localize(
                place, ambiguous="NaT", nonexistent="shift_forward"
            )
        return stamp.tz_convert("UTC")

    times = pd.to_datetime(
        pd.Series([utc(stamp) for stamp in column], index=column.index,
                  dtype=object),
        utc=True
    )

    return times


def ahead_current(
    frame: pd.DataFrame, target: str, rule: dict[str, Any], rivals: Any
) -> Optional[pd.Series]:
    """
    答え合わせで比べる今のやり方の値を, 決める日までに分かる値から作る
    関数

    ML-Quest の学習のスクリプト (何期も先を当てる場合の今のやり方) と同じ
    扱いにする. k 期前は答えの日の k 期前で, それが決める日より後なら
    決める日の値. 平均は決める日の時点の値. 列は答えの日の行の値

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (正解の列は行の時刻の値. 実際の値に置き換える前)
    target: str
        正解の列の名前
    rule: dict[str, Any]
        ahead_rule のずらし方 (horizon, time)
    rivals: Any
        比べる相手 (rivals.rival_spec の中身)

    Returns
    ----------
    values: Optional[pd.Series]
        行ごとの今のやり方の値 (frame と同じ index). 今のやり方が無いか,
        作れなければ None
    """
    current = rivals.get("current") if isinstance(rivals, dict) else None
    if not isinstance(current, dict):
        return None
    horizon = int(rule["horizon"])
    if current.get("type") == "column":
        column = str(current.get("column"))
        led = actual_states(frame, column, rule)
        if led is None:
            return None
        values = current_values(
            frame.assign(**{column: led[0].to_numpy()}), current, target
        )
        return values
    if current.get("type") == "lag":
        given = current.get("periods")
        if not isinstance(given, int) or isinstance(given, bool):
            return None
        periods = given - horizon
        if periods <= 0:
            values = pd.to_numeric(frame[target], errors="coerce")
            return values
        current = {**current, "periods": periods}
    values = current_values(frame, current, target)

    return values


def actual_states(
    frame: pd.DataFrame, target: str, rule: dict[str, Any]
) -> Optional[tuple[pd.Series, pd.Series]]:
    """
    行ごとの答えの日の実際の値と, 行の分け方を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (入力の列と target_time の列を持つ)
    target: str
        正解の列の名前
    rule: dict[str, Any]
        ahead_rule のずらし方

    Returns
    ----------
    found: Optional[tuple[pd.Series, pd.Series]]
        実際の値 (無ければ欠損) と, 行の分け方 (known, pending, missing).
        正解の列か時刻の列が無いか, 時刻を読めないか, 同じ時刻の行が 2 つ
        以上あれば None
    """
    time = rule.get("time")
    if target not in frame.columns or not time or (
        time not in frame.columns
    ) or TARGET_TIME not in frame.columns:
        return None
    # 文字で読んだ表の空の値も欠損にする
    truth = frame[target].reset_index(drop=True)
    truth = truth.mask(truth.astype(str).str.strip().isin(["", "nan"]))

    # 時刻で合わせる (抜けた日があっても行の順でずれないように)
    try:
        # (時刻帯の無い値は, 2 つの列の時刻帯が 1 つにそろえばその時刻)
        read = [read_times(frame[time].reset_index(drop=True)),
                read_times(frame[TARGET_TIME].reset_index(drop=True))]
        zone = shared_zone(read)
        rows, answers = (as_times(column, zone) for column in read)
        # (推論のときに足した先の行は後ろの added 行. 実際の値がまだ無い
        # ので, 答えの日を探す行にも, 最後の時刻にも入れない)
        added = rule.get("added")
        added = added if isinstance(added, int) and not isinstance(
            added, bool
        ) and 0 < added < len(rows) else 0
        own = rows.iloc[: len(rows) - added]
        if own.dropna().duplicated().any():
            return None
        lookup = {
            stamp: value
            for stamp, value in zip(own, truth.iloc[: len(own)], strict=True)
            if not pd.isna(stamp)
        }
        actual = pd.Series(
            [lookup.get(stamp) if not pd.isna(stamp) else None
             for stamp in answers], dtype=object
        )
        latest = own.max()
        late = (answers > latest).fillna(False).astype(bool) if not pd.isna(
            latest
        ) else pd.Series(True, index=answers.index)
    except TIME_ERRORS:
        return None
    states = pd.Series(
        [PENDING if late.iloc[row] else MISSING if pd.isna(actual.iloc[row])
         else KNOWN for row in range(len(frame))], dtype=object
    )
    found = (actual, states)

    return found


def with_actual(
    frame: pd.DataFrame, target: str, rule: Optional[dict[str, Any]]
) -> tuple[pd.DataFrame, Optional[dict[str, Any]]]:
    """
    予測の表に実際の値の列を足す関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表
    target: str
        正解の列の名前
    rule: Optional[dict[str, Any]]
        ahead_rule のずらし方

    Returns
    ----------
    found: tuple[pd.DataFrame, Optional[dict[str, Any]]]
        actual の列を足した表 (入力の同じ名前の列は「actual (入力)」) と,
        結果に残すずらし方. 答え合わせができなければ, 元の表と None
    """
    if rule is None:
        return frame, None
    aligned = actual_states(frame, target, rule)
    if aligned is None:
        return frame, None
    frame = frame.rename(columns={ACTUAL: f"{ACTUAL} (入力)"})
    frame[ACTUAL] = aligned[0].to_numpy()
    found = (frame, rule)

    return found


def triage_terms(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    振り分ける型の分類の結果の, 陽性のクラスと損を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    terms: Optional[dict[str, Any]]
        positive (陽性のクラス), miss_cost, false_alarm_cost (数でなけ
        れば None). 振り分ける型の分類でなければ None
    """
    decision = meta.get("decision")
    rules = decision.get("decision") if isinstance(decision, dict) else None
    if meta.get("task") != CLASSIFICATION or not isinstance(rules, dict) or (
        rules.get("type") != "triage"
    ) or rules.get("positive") is None:
        return None

    def number(value: Any) -> Optional[float]:
        """損が数ならその値 (列の名前なら None)"""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value)

    terms = {
        "positive": label_text(rules["positive"]),
        "miss_cost": number(rules.get("miss_cost")),
        "false_alarm_cost": number(rules.get("false_alarm_cost")),
    }

    return terms


def acted(value: Any) -> Optional[bool]:
    """
    意思決定の行動の列の値を真偽にする関数

    Parameters
    ----------
    value: Any
        action の値 (読み方で真偽か文字)

    Returns
    ----------
    flag: Optional[bool]
        行動したか (空なら None)
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if text in ("True", "true", "1", "1.0"):
        return True
    if text in ("False", "false", "0", "0.0"):
        return False

    return None


def row_outcomes(
    frame: pd.DataFrame, meta: dict[str, Any]
) -> Optional[pd.Series]:
    """
    行ごとの答え合わせの結果を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (actual の列を持つ)
    meta: dict[str, Any]
        result.yaml の中身 (ahead と check_target を持つ)

    Returns
    ----------
    outcomes: Optional[pd.Series]
        振り分ける型の分類なら hit, miss, false_alarm, pass. 他の分類は
        right か wrong. 量は known. まだ分からない行は pending, 実際の値
        が無い行は missing, 予測しなかった行は None. 答え合わせができな
        ければ None
    """
    rule = meta.get("ahead")
    target = meta.get("check_target")
    if not isinstance(rule, dict) or not target:
        return None
    aligned = actual_states(frame, str(target), rule)
    if aligned is None:
        return None
    actual, states = aligned
    terms = triage_terms(meta)
    done = (
        frame["status"].astype(str).to_numpy() == "ok"
        if "status" in frame.columns else [True] * len(frame)
    )
    values: list[Optional[str]] = []
    for row in range(len(frame)):
        state = states.iloc[row]
        if not done[row]:
            values.append(None)
        elif state != KNOWN:
            values.append(str(state))
        elif terms is not None and "action" in frame.columns:
            flag = acted(frame["action"].iloc[row])
            need = label_text(actual.iloc[row]) == terms["positive"]
            values.append(
                None if flag is None
                else ("hit" if flag else "miss") if need
                else ("false_alarm" if flag else "pass")
            )
        elif meta.get("task") == CLASSIFICATION and (
            "prediction" in frame.columns
        ):
            guess = frame["decision"].iloc[row] if (
                "decision" in frame.columns
                and str(frame["decision"].iloc[row]) not in ("", "nan")
            ) else frame["prediction"].iloc[row]
            values.append(
                "right" if label_text(guess) == label_text(actual.iloc[row])
                else "wrong"
            )
        else:
            values.append(KNOWN)
    outcomes = pd.Series(values, dtype=object)

    return outcomes


def action_accuracy(outcomes: dict[str, int]) -> Optional[dict[str, Any]]:
    """
    行動と実際を 4 つに分けた数から, 行動で数えた accuracy を返す関数

    Parameters
    ----------
    outcomes: dict[str, int]
        hit, miss, false_alarm, pass の数

    Returns
    ----------
    check: Optional[dict[str, Any]]
        metric (accuracy), value (当たりと見送りの割合), baseline (いつも
        行動した場合といつも行動しない場合の accuracy の大きい方),
        baseline_label (None), acting (基準がいつも行動する方なら真),
        rows. 比べた行が無ければ None
    """
    rows = sum(outcomes.values())
    if rows == 0:
        return None
    needed = outcomes["hit"] + outcomes["miss"]
    spared = outcomes["false_alarm"] + outcomes["pass"]
    check = {
        "metric": CLASS_METRIC,
        "value": (outcomes["hit"] + outcomes["pass"]) / rows,
        "baseline": max(needed, spared) / rows,
        "baseline_label": None,
        "acting": needed >= spared,
        "rows": rows,
    }

    return check


def ahead_tally(
    frame: pd.DataFrame, meta: dict[str, Any]
) -> Optional[tuple[dict[str, Any], Optional[dict[str, Any]]]]:
    """
    答え合わせの数と, 実際の値で数えた確認を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (今の結論の判断と意思決定の行動の列を持つ)
    meta: dict[str, Any]
        result.yaml の中身 (ahead と check_target を持つ)

    Returns
    ----------
    found: Optional[tuple[dict[str, Any], Optional[dict[str, Any]]]]
        ahead_tally (rows, pending, missing, outcomes, loss) と, 実際の
        値で数えた check. 答え合わせができなければ None
    """
    rule = meta.get("ahead")
    target = meta.get("check_target")
    if not isinstance(rule, dict) or not target:
        return None
    aligned = actual_states(frame, str(target), rule)
    if aligned is None:
        return None
    actual, states = aligned
    frame = frame.reset_index(drop=True)
    done = (
        frame["status"].astype(str) == "ok" if "status" in frame.columns
        else pd.Series(True, index=frame.index)
    )
    kept = (
        frame["decision"].astype(str) != UNDECIDED
        if "decision" in frame.columns
        else pd.Series(True, index=frame.index)
    )
    counted = done & kept & ~learned_rows(frame)

    # 正解の列の代わりに実際の値で, 今と同じ確認を数える. 今のやり方は,
    # 置き換える前の表で, 決める日までに分かる値から作る
    swapped = frame.copy()
    swapped[str(target)] = actual.to_numpy()
    rivals = meta.get("rivals")
    current = ahead_current(frame, str(target), rule, rivals)
    check = result_check(
        swapped, str(target), meta.get("task"), rivals=rivals,
        current=current, build_current=False,
    )

    # 振り分ける型の分類は, 行動と実際を 4 つに分け, 損も数える
    outcomes: Optional[dict[str, int]] = None
    loss: Optional[dict[str, float]] = None
    terms = triage_terms(meta)
    marks = row_outcomes(frame, meta)
    if terms is not None and marks is not None and (
        "action" in frame.columns
    ):
        picked = marks[counted.to_numpy()]
        outcomes = {
            name: int((picked == name).sum())
            for name in ("hit", "miss", "false_alarm", "pass")
        }
        miss_cost, alarm_cost = terms["miss_cost"], terms["false_alarm_cost"]
        if miss_cost is not None and alarm_cost is not None:
            needed = outcomes["hit"] + outcomes["miss"]
            spared = outcomes["false_alarm"] + outcomes["pass"]
            loss = {
                "actual": outcomes["miss"] * miss_cost
                + outcomes["false_alarm"] * alarm_cost,
                "always": spared * alarm_cost,
                "never": needed * miss_cost,
            }
    # 答え合わせできた行の数 (今のやり方と比べた行の数は check の rows)
    rows = int(sum(outcomes.values())) if outcomes is not None else int(
        (counted & (states == KNOWN)).sum()
    )
    # 4 つに分けた結果は, accuracy も行動で数える (予測のクラスで数える
    # と, 当たり, 見逃し, 空振りの数と食い違うため)
    if outcomes is not None:
        check = action_accuracy(outcomes)
    tally = {
        "rows": rows,
        "pending": int((counted & (states == PENDING)).sum()),
        "missing": int((counted & (states == MISSING)).sum()),
        "outcomes": outcomes,
        "loss": loss,
    }
    found = (tally, check)

    return found
