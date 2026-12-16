from typing import Any, Optional

import pandas as pd

from ml_provide.rivals import (
    amount_entries,
    chosen_amount,
    chosen_class,
    class_entries,
    current_values,
)
from ml_provide.rivals import (
    label_text as label_text,
)

# 結論の保留の判断 (確信が低く, 予測を使わない行. accuracy には数えない)
UNDECIDED = "保留"

# 正解の列と比べて確かめるタスク (分類は accuracy, 量は MAE)
CLASSIFICATION = "classification"
AMOUNTS = ("regression", "forecasting")

# 正解の列と行動を比べる意思決定の型 (陽性のクラスに行動するかを決める型)
ACTING_TYPES = ("select", "triage")

# 行動の列の値 (表を読み直すと文字になる)
ACTED = (True, "True")
RESTED = (False, "False")


def learned_rows(frame: pd.DataFrame) -> pd.Series:
    """
    学習に使った件の行かを返す関数

    推論パッケージが学習に使った件の指紋を持つと, 予測の表の learned の列
    に分割の名前が入る. 学習で見た件は当たるのが当たり前なので, 正解と
    比べる行から除く

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表

    Returns
    ----------
    learned: pd.Series
        行ごとの学習に使った件か (learned の列が無ければ全て False)
    """
    if "learned" not in frame.columns:
        return pd.Series(False, index=frame.index)
    learned = frame["learned"].fillna("").astype(str) != ""

    return learned


def learned_count(
    frame: pd.DataFrame, target: str, task: Optional[str]
) -> int:
    """
    正解と比べられるのに, 学習に使った件なので比べなかった行の数を返す
    関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表
    target: str
        正解の列の名前
    task: Optional[str]
        タスク

    Returns
    ----------
    count: int
        行の数 (比べないタスクと, 正解の列の無い表は 0)
    """
    if task != CLASSIFICATION and task not in AMOUNTS:
        return 0
    if target not in frame.columns or "prediction" not in frame.columns:
        return 0
    done = frame["status"] == "ok" if "status" in frame.columns else True
    count = int((
        done & frame[target].notna() & frame["prediction"].notna()
        & learned_rows(frame)
    ).sum())

    return count


def acting_positive(decision: Any) -> Optional[str]:
    """
    結果の意思決定から, 行動を正解と比べるときの陽性のクラスを返す関数

    Parameters
    ----------
    decision: Any
        結果の decision (decision と summary を持つ辞書. 無ければ None)

    Returns
    ----------
    positive: Optional[str]
        陽性のクラスの文字 (対象を選ぶか振り分ける意思決定でないか, 効果を
        確率の差で渡した選ぶ型なら None)
    """
    rule = decision.get("decision") if isinstance(decision, dict) else None
    if not isinstance(rule, dict) or rule.get("type") not in ACTING_TYPES:
        return None
    # 効果を確率の差で渡した選ぶ型は, 正解が陽性かだけでは行動すべきかが
    # 決まらない (見逃しと空振りの意味がずれる) ので数えない
    if rule.get("effect_kind") == "uplift":
        return None
    positive = rule.get("positive")
    if positive is None or str(positive) == "":
        return None
    found = label_text(positive)

    return found


def action_check(
    frame: pd.DataFrame, target: str, positive: str
) -> Optional[dict[str, int]]:
    """
    意思決定の行動を正解の列と比べて, 当たり, 見逃し, 空振りを数える関数

    行動が決まった行だけを数える. 予測できず行動が無い行, 正解が空の行,
    学習に使った件の行は除く

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (action の列と正解の列を持つ)
    target: str
        正解の列の名前
    positive: str
        陽性のクラス (label_text の文字)

    Returns
    ----------
    counts: Optional[dict[str, int]]
        rows (比べた行), positives (正解が陽性の行), caught (そのうち行動
        する行), missed (行動しない行), false_alarms (行動するが正解が陽性
        でない行). 比べる行が無ければ None
    """
    if target not in frame.columns or "action" not in frame.columns:
        return None
    done = frame["status"] == "ok" if "status" in frame.columns else True
    acted = frame["action"].isin(ACTED)
    known = acted | frame["action"].isin(RESTED)
    rows = frame[done & known & frame[target].notna() & ~learned_rows(frame)]
    if rows.empty:
        return None
    hit = rows[target].map(label_text) == positive
    act = rows["action"].isin(ACTED)
    counts = {
        "rows": int(len(rows)),
        "positives": int(hit.sum()),
        "caught": int((hit & act).sum()),
        "missed": int((hit & ~act).sum()),
        "false_alarms": int((~hit & act).sum()),
    }

    return counts


def class_check(
    truth: pd.Series, guess: pd.Series, target: str, rivals: Any,
    current: Optional[pd.Series] = None
) -> Optional[dict[str, Any]]:
    """
    分類の結果を, 比べる相手と比べた確認を返す関数

    Parameters
    ----------
    truth: pd.Series
        比べる行の正解 (比べる文字)
    guess: pd.Series
        比べる行の予測 (比べる文字)
    target: str
        正解の列の名前
    rivals: Any
        比べる相手 (rivals.rival_spec の中身. 持たない結果は None)
    current: Optional[pd.Series] = None
        行ごとに今のやり方が選んだクラス (無ければ None)

    Returns
    ----------
    check: Optional[dict[str, Any]]
        result_check の分類の中身 (actions の無いもの). 相手を残す前の
        結果は前の数え方 (この表で最も多い答え) で, 相手の名前を持たない.
        相手が無ければ None
    """
    if rivals is None:
        common = truth.value_counts()
        legacy = {
            "metric": "accuracy",
            "value": float((truth == guess).mean()),
            "baseline": float(common.iloc[0] / len(truth)),
            "baseline_label": str(common.index[0]),
            "rows": int(len(truth)),
        }
        return legacy
    spec = rivals if isinstance(rivals, dict) else {}
    entries = class_entries(truth, guess, target, spec, current)
    chosen = chosen_class(entries)
    if chosen is None:
        return None
    current_name = spec.get("current_name")
    label = next((
        label_text(item.get("answer"))
        for item in spec.get("answers") or []
        if item.get("name") == chosen.trivial_name
    ), None)
    check = {
        "metric": "accuracy",
        "value": chosen.value,
        "baseline": chosen.trivial_value,
        "baseline_name": chosen.trivial_name,
        "baseline_label": label,
        "rows": chosen.rows,
        # 行ごとの差の平均と標準偏差 (学習・評価の判定と同じ検定に使う)
        "diff_mean": chosen.diff_mean,
        "diff_sd": chosen.diff_sd,
        "rivals": len(entries),
        "rival_names": [entry.trivial_name for entry in entries],
        "named": None if spec.get("current") is not None or any(
            entry.trivial_name == current_name for entry in entries
        ) else spec.get("named"),
        "question": spec.get("question"),
    }

    return check


def amount_check(
    truth: pd.Series, guess: pd.Series, target: str, rivals: Any,
    current: Optional[pd.Series] = None
) -> Optional[dict[str, Any]]:
    """
    量の結果を, 比べる相手と比べた確認を返す関数

    Parameters
    ----------
    truth: pd.Series
        比べる行の正解 (数)
    guess: pd.Series
        比べる行の予測 (数)
    target: str
        正解の列の名前
    rivals: Any
        比べる相手 (rivals.rival_spec の中身. 持たない結果は None)
    current: Optional[pd.Series] = None
        行ごとの今のやり方の値 (無ければ None)

    Returns
    ----------
    check: Optional[dict[str, Any]]
        result_check の量の中身. 相手を残す前の結果は前の数え方 (この表
        の正解の平均) で, 相手の名前を持たない. 相手が無ければ None
    """
    if rivals is None:
        legacy = {
            "metric": "mae",
            "value": float((truth - guess).abs().mean()),
            "baseline": float((truth - truth.mean()).abs().mean()),
            "baseline_label": None,
            "rows": int(len(truth)),
        }
        return legacy
    spec = rivals if isinstance(rivals, dict) else {}
    entries = amount_entries(truth, guess, target, spec, current)
    chosen = chosen_amount(entries)
    if chosen is None:
        return None
    current_name = spec.get("current_name")
    check = {
        "metric": "mae",
        "value": chosen.value,
        "baseline": chosen.trivial_value,
        "baseline_name": chosen.trivial_name,
        "baseline_label": None,
        "rows": chosen.rows,
        # 行ごとの差の平均と標準偏差 (学習・評価の判定と同じ検定に使う)
        "diff_mean": chosen.diff_mean,
        "diff_sd": chosen.diff_sd,
        "rivals": len(entries),
        "rival_names": [entry.trivial_name for entry in entries],
        "named": None if spec.get("current") is not None or any(
            entry.trivial_name == current_name for entry in entries
        ) else spec.get("named"),
        "question": spec.get("question"),
    }

    return check


def result_check(
    frame: pd.DataFrame, target: str, task: Optional[str],
    decision: Any = None, rivals: Any = None,
    current: Optional[pd.Series] = None, build_current: bool = True
) -> Optional[dict[str, Any]]:
    """
    予測を正解の列と比べて, 当てになるかの確認の値を数える関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (status と prediction の列と, 正解の列を持つ. decision の
        列で保留の行は, 予測を使わないので数えない. learned の列で学習に
        使った件の行も数えない)
    target: str
        正解の列の名前
    task: Optional[str]
        タスク
    decision: Any = None
        結果の意思決定 (対象を選ぶか振り分ける意思決定なら, 行動の数も
        数える)
    rivals: Any = None
        比べる相手 (rivals.rival_spec の中身. 学習・評価と同じ相手).
        rivals を持たない結果の None は, 推論した表の中の基準で数える
    current: Optional[pd.Series] = None
        行ごとの今のやり方の値 (frame と同じ index). None なら rivals の
        決まりで frame から作る (答え合わせでは, 決める日までに分かる値で
        作った値を渡す)
    build_current: bool = True
        current が None のときに, rivals の決まりで frame から作るか (答え
        合わせは, 実際の値に置き換えた表で作らないよう偽を渡す)

    Returns
    ----------
    check: Optional[dict[str, Any]]
        metric (accuracy か mae), value, baseline (最も手強い相手の値),
        baseline_name (その相手の名前), baseline_label (分類の相手の
        答え. 量は None), rows (比べた行の数), 量は diff_mean と diff_sd
        (行ごとの絶対誤差の差 (モデル − 相手) の平均と標準偏差. 相手を
        残す前の結果は持たない), rivals (比べた相手の数),
        rival_names (比べた相手の名前の並び), named (問題の設定で答えた
        比べる相手の名前. 今のやり方を書いた問題では None).
        今のやり方を選んだときの value と rows は, 今のやり方の値を
        作れた行の値. 分類で行動を比べられれば, actions (action_check
        の数) も持つ. 比べられなければ None (正解の列が無いか空, 予測
        した行が無い, 他のタスク, 全ての行が保留か学習に使った件, 比べる
        相手が無い)
    """
    if task != CLASSIFICATION and task not in AMOUNTS:
        return None
    if target not in frame.columns or "prediction" not in frame.columns:
        return None
    done = frame["status"] == "ok" if "status" in frame.columns else True
    kept = (
        frame["decision"] != UNDECIDED if "decision" in frame.columns
        else True
    )
    rows = frame[
        done & kept & frame[target].notna() & frame["prediction"].notna()
        & ~learned_rows(frame)
    ]
    if rows.empty:
        return None
    if current is None and build_current and isinstance(rivals, dict):
        current = current_values(frame, rivals.get("current"), target)
    if task == CLASSIFICATION:
        truth = rows[target].map(label_text)
        guess = rows["prediction"].map(label_text)
        found = class_check(truth, guess, target, rivals, current)
        if found is None:
            return None
        check: dict[str, Any] = found
        positive = acting_positive(decision)
        actions = action_check(frame, target, positive) if (
            positive is not None
        ) else None
        if actions is not None:
            check["actions"] = actions
        return check
    truth_numbers = pd.to_numeric(rows[target], errors="coerce")
    guess_numbers = pd.to_numeric(rows["prediction"], errors="coerce")
    valid = truth_numbers.notna() & guess_numbers.notna()
    if not valid.any():
        return None
    truth_numbers = truth_numbers[valid].astype(float)
    guess_numbers = guess_numbers[valid].astype(float)
    measured = amount_check(
        truth_numbers, guess_numbers, target, rivals, current
    )

    return measured
