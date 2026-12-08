from typing import Any, Optional

import ml_inference
import pandas as pd
from ml_inference.predict import lead_step

from ml_provide.checks import (
    CLASSIFICATION,
    UNDECIDED,
    label_text,
    learned_rows,
    result_check,
)

# 何期先の答えの答え合わせ (設計の「16. 何期先の答えの答え合わせ」).
# 各行の答えを, 何期先の行の正解の列と比べる

# 予測の表に書く実際の値の列と, 答えの時刻の列
ACTUAL = "actual"
TARGET_TIME = "target_time"

# 行の分け方 (比べる行, まだ分からない行, 実際の値が無い行)
KNOWN = "known"
PENDING = "pending"
MISSING = "missing"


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
        horizon, part, time (時刻の列. 行でずらすなら None). ずらす手順が
        無いか, 系列を分けるか, まとめて当てる手順なら None
    """
    # 系列ごとに合わせる仕組みと, 1 から h 期先までの列は扱わない
    spec = lead_step(bundle)
    if not isinstance(spec, dict) or spec.get("by") or (
        spec.get("mode") == "range"
    ):
        return None
    horizon = spec.get("horizon")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or (
        horizon < 1
    ):
        return None
    time = spec.get("time")
    rule = {
        "horizon": horizon, "part": part,
        "time": time if isinstance(time, str) and time else None,
    }

    return rule


def as_times(column: pd.Series) -> pd.Series:
    """
    時刻の列を日時に読む関数 (読めない値は欠損)

    Parameters
    ----------
    column: pd.Series
        時刻の列

    Returns
    ----------
    times: pd.Series
        日時
    """
    if pd.api.types.is_datetime64_any_dtype(column):
        return column
    times = pd.to_datetime(
        column.astype("string"), errors="coerce", format="mixed"
    )

    return times


def actual_states(
    frame: pd.DataFrame, target: str, rule: dict[str, Any]
) -> Optional[tuple[pd.Series, pd.Series]]:
    """
    行ごとの答えの日付の実際の値と, 行の分け方を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (入力の列と, 時刻でずらすなら target_time の列を持つ)
    target: str
        正解の列の名前
    rule: dict[str, Any]
        ahead_rule のずらし方

    Returns
    ----------
    found: Optional[tuple[pd.Series, pd.Series]]
        実際の値 (無ければ欠損) と, 行の分け方 (known, pending, missing).
        正解の列か時刻の列が無いか, 同じ時刻の行が 2 つ以上あれば None
    """
    if target not in frame.columns:
        return None
    # 文字で読んだ表の空の値も欠損にする
    truth = frame[target].reset_index(drop=True)
    truth = truth.mask(truth.astype(str).str.strip().isin(["", "nan"]))
    horizon = int(rule["horizon"])
    count = len(frame)
    time = rule.get("time")

    # 行でずらす (h 行後の行の正解. 最後の h 行はまだ分からない)
    if not time:
        actual = truth.shift(-horizon)
        late = pd.Series(
            [row >= count - horizon for row in range(count)], dtype=bool
        )
    else:
        # 時刻で合わせる (抜けた日があっても行の順でずれないように)
        if time not in frame.columns or TARGET_TIME not in frame.columns:
            return None
        rows = as_times(frame[time].reset_index(drop=True))
        answers = as_times(frame[TARGET_TIME].reset_index(drop=True))
        if rows.dropna().duplicated().any():
            return None
        lookup = {
            stamp: value for stamp, value in zip(rows, truth, strict=True)
            if not pd.isna(stamp)
        }
        actual = pd.Series(
            [lookup.get(stamp) if not pd.isna(stamp) else None
             for stamp in answers], dtype=object
        )
        latest = rows.max()
        late = (answers > latest).fillna(False).astype(bool) if not pd.isna(
            latest
        ) else pd.Series(True, index=answers.index)
    states = pd.Series(
        [PENDING if late.iloc[row] else MISSING if pd.isna(actual.iloc[row])
         else KNOWN for row in range(count)], dtype=object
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

    # 正解の列の代わりに実際の値で, 今と同じ確認を数える
    swapped = frame.copy()
    swapped[str(target)] = actual.to_numpy()
    check = result_check(swapped, str(target), meta.get("task"))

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
    rows = int(sum(outcomes.values())) if outcomes is not None else (
        int(check["rows"]) if check else 0
    )
    tally = {
        "rows": rows,
        "pending": int((done & (states == PENDING)).sum()),
        "missing": int((done & (states == MISSING)).sum()),
        "outcomes": outcomes,
        "loss": loss,
    }
    found = (tally, check)

    return found
