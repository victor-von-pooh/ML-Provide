import math
from dataclasses import asdict
from typing import Any, Optional

import numpy as np
import pandas as pd
from ml_inference.decision import quantity_cost
from ml_quest.verdict import judge_decision_row

from ml_provide.class_words import label_text
from ml_provide.metric_table import AMOUNT_METRIC, CLASS_METRIC, NAMED_AMOUNTS
from ml_provide.rivals import (
    ABSENT_LOSS,
    ABSENT_ROWS,
    DEFAULT_CURRENT,
    absence,
    amount_entries,
    chosen_amount,
    chosen_class,
    class_entries,
    current_values,
)

# 結論の保留の判断 (確信が低く, 予測を使わない行. accuracy には数えない)
UNDECIDED = "保留"

# 正解の列と比べて確かめるタスク (分類は accuracy, 量は MAE. 量を決める型
# は置いた量の損)
CLASSIFICATION = "classification"
AMOUNTS = ("regression", "forecasting")

# 正解と比べた件がこれより少ない結果は, 良いとも悪いとも言い切らない (大きく
# 勝つモデルでも, 数件では偶然に負けるため)
FEW_ROWS = 5

# 正解の列と行動を比べる意思決定の型 (陽性のクラスに行動するかを決める型)
ACTING_TYPES = ("select", "triage")

# 損の差の表に差の値ごとの行の数を書く, 値の種類の上限 (ML-Quest の学習の
# スクリプトと同じ)
MAX_DIFF_KINDS = 64

# 損の差の表の行の数え方 (結論の画面の数える単位)
LOSS_UNIT = "件"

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
    names = frame["learned"]
    learned = names.notna() & (names.astype(str) != "")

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


def current_notes(
    spec: dict[str, Any], names: list[str]
) -> dict[str, Any]:
    """
    今のやり方と比べたか, 比べていなければその訳を返す関数

    Parameters
    ----------
    spec: dict[str, Any]
        比べる相手 (rivals.rival_spec の中身)
    names: list[str]
        比べた相手の名前

    Returns
    ----------
    notes: dict[str, Any]
        current_name (比べた今のやり方の名前. 比べていなければ None),
        absent (今のやり方をデータの上の決まりで答えているのに比べていない
        ときの, その相手の name, 理由 reason, 比べるためにすること next.
        他は None), named (データの上の決まりで答えていない, 比べていない
        相手の名前. 他は None),
        question (今のやり方を書く問いの題), same_rivals (学習・評価の
        判定と同じ相手と比べたか. 学習のときだけか, ここでだけ今のやり方と
        比べたか, 元の実験の表が無ければ False)
    """
    name = str(spec.get("current_name") or DEFAULT_CURRENT)
    compared = name in names
    absent = None if compared else spec.get("absent") or (
        absence(ABSENT_ROWS, spec["current"])
        if spec.get("current") is not None else None
    )
    trained = spec.get("trained_current")
    notes = {
        "current_name": name if compared else None,
        "absent": None if absent is None else {"name": name, **absent},
        "named": (
            None if compared or absent is not None else spec.get("named")
        ),
        "question": spec.get("question"),
        "same_rivals": trained is not None and trained == compared,
    }

    return notes


def current_row(
    rows: list[Any], spec: dict[str, Any], chosen: Any
) -> dict[str, Any]:
    """
    今のやり方が最も手強い相手でないときに, 今のやり方と比べた数を返す関数

    最も手強い相手の数だけでは, 今のやり方から乗り換えるとどれだけ良く
    なるかが分からないため

    Parameters
    ----------
    rows: list[Any]
        比べた相手ごとの行 (value, trivial_name, trivial_value, rows を
        持つ辞書)
    spec: dict[str, Any]
        比べる相手 (rivals.rival_spec の中身)
    chosen: Any
        最も手強い相手の名前

    Returns
    ----------
    found: dict[str, Any]
        current_row (同じ行で数えたモデルの値 value, 今のやり方の値
        current, 行の数 rows) だけを持つ辞書. 今のやり方と比べていないか,
        今のやり方が最も手強い相手なら空
    """
    name = str(spec.get("current_name") or DEFAULT_CURRENT)
    row = next((
        item for item in rows if item["trivial_name"] == name
    ), None)
    if row is None or name == chosen:
        return {}
    found = {"current_row": {
        "value": row["value"], "current": row["trivial_value"],
        "rows": row["rows"],
    }}

    return found


def absent_current(
    check: dict[str, Any], rivals: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    正解か実際の値と比べた確認で, 今のやり方と比べていない訳を返す関数

    Parameters
    ----------
    check: dict[str, Any]
        保存した確認
    rivals: dict[str, Any]
        比べる相手 (rivals.rival_spec の中身)

    Returns
    ----------
    absent: Optional[dict[str, Any]]
        相手の name, 理由 reason, 比べるためにすること next (比べたか, 今の
        やり方をデータの上の決まりで答えていなければ None). 比べたかを残す
        前の結果は, 比べた相手の名前から求める
    """
    if "current_name" in check:
        found: Optional[dict[str, Any]] = check.get("absent")
        return found
    names = check.get("rival_names")
    if not isinstance(names, list):
        # (損を数えた答え合わせは, いつも同じ行動をする場合とだけ比べる)
        rivals = without_current(rivals, ABSENT_LOSS)
    absent: Optional[dict[str, Any]] = current_notes(
        rivals, [str(name) for name in names or []]
    )["absent"]

    return absent


def without_current(rivals: Any, reason: str) -> dict[str, Any]:
    """
    今のやり方と比べない確認のために, 今のやり方の決まりを比べない理由に
    替えた相手を返す関数

    Parameters
    ----------
    rivals: Any
        比べる相手 (rivals.rival_spec の中身)
    reason: str
        比べない理由

    Returns
    ----------
    spec: dict[str, Any]
        current を外し, 決まりがあったときは absent を理由にした相手
    """
    spec = dict(rivals) if isinstance(rivals, dict) else {}
    if spec.get("current") is not None:
        spec.update(current=None, absent=absence(reason))

    return spec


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
        result_check の分類の中身 (actions の無いもの). 元の実験が accuracy
        以外の指標で比べたなら, その名前 chosen_metric も持つ. 相手を残す
        前の結果は前の数え方 (この表で最も多い答え) で, 相手の名前を持た
        ない. 相手が無ければ None
    """
    if rivals is None:
        common = truth.value_counts()
        legacy = {
            "metric": CLASS_METRIC,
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
    label = next((
        label_text(item.get("answer"))
        for item in spec.get("answers") or []
        if item.get("name") == chosen.trivial_name
    ), None)
    check = {
        "metric": CLASS_METRIC,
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
        **current_notes(spec, [entry.trivial_name for entry in entries]),
        **current_row(
            [asdict(entry) for entry in entries], spec, chosen.trivial_name
        ),
    }
    # 元の実験が別の指標で比べたなら, 同じ相手と言わないために残す
    if spec.get("chosen_metric"):
        check["chosen_metric"] = str(spec["chosen_metric"])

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
            "metric": AMOUNT_METRIC,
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
    # 元の実験が平均位置誤差で比べたなら, 同じ値をその名前で出す
    named = spec.get("metric")
    check = {
        "metric": named if named in NAMED_AMOUNTS else AMOUNT_METRIC,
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
        **current_notes(spec, [entry.trivial_name for entry in entries]),
        **current_row(
            [asdict(entry) for entry in entries], spec, chosen.trivial_name
        ),
    }

    return check


def quantity_rule(decision: Any) -> Optional[dict[str, float]]:
    """
    結果の意思決定から, 置いた量の損で比べるときの損得を返す関数

    ML-Quest の学習のスクリプトが損の差の表を書く場合 (quantity_costs) と
    同じ場合だけ返す. 学習・評価の段階と推論の段階で同じ損で比べるため

    Parameters
    ----------
    decision: Any
        結果の decision (decision と summary を持つ辞書. 無ければ None)

    Returns
    ----------
    costs: Optional[dict[str, float]]
        under_cost, over_cost, stock (書かなければ 0), step (書かなければ
        1). 量を決める型でないか, 損得, 今ある量, 刻みのどれかが数でない
        (列の名前で書いた) か, 損が 2 つとも 0 か, 刻みが 0 以下なら None
    """
    rule = decision.get("decision") if isinstance(decision, dict) else None
    if not isinstance(rule, dict) or rule.get("type") != "quantity":
        return None
    found = {"stock": 0.0, "step": 1.0}
    for name in ("under_cost", "over_cost", "stock", "step"):
        value = rule.get(name)
        if value is None and name in found:
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(value):
            return None
        found[name] = float(value)
    if found["step"] <= 0 or found["under_cost"] + found["over_cost"] <= 0:
        return None

    return found


def quantile_percent(costs: dict[str, float]) -> int:
    """
    置く量の目指す点の水準 (%) を返す関数

    Parameters
    ----------
    costs: dict[str, float]
        quantity_rule の損得

    Returns
    ----------
    percent: int
        損の比 τ = under / (under + over) を百分位に丸め, 1 から 99 に
        収めた値 (ML-Inference の decide_quantity と同じ)
    """
    under, over = costs["under_cost"], costs["over_cost"]
    tau = under / max(under + over, 1e-12)
    percent = int(np.clip(np.round(tau * 100), 1, 99))

    return percent


def loss_row(
    model: np.ndarray, rival: np.ndarray, name: str
) -> dict[str, Any]:
    """
    行ごとの置いた量の損と相手の損から, 損の差の表の 1 行を作る関数

    Parameters
    ----------
    model: np.ndarray
        行ごとの, 置いた量の損
    rival: np.ndarray
        行ごとの, 相手の損 (model と同じ行)
    name: str
        相手の名前

    Returns
    ----------
    row: dict[str, Any]
        ML-Quest の損の差の表と同じ形の行 (rows, value, trivial_name,
        trivial_value, diff_mean, diff_sd, diff_counts, better, unit,
        where). 差の値の種類が MAX_DIFF_KINDS を超えれば diff_counts は
        None
    """
    diff = model - rival
    values, counts = np.unique(np.round(diff, 9), return_counts=True)
    pairs = [
        [float(value), int(count)]
        for value, count in zip(values, counts, strict=True)
    ] if len(values) <= MAX_DIFF_KINDS else None
    row = {
        "rows": int(len(diff)), "value": float(model.sum()),
        "trivial_name": name, "trivial_value": float(rival.sum()),
        "diff_mean": float(diff.mean()),
        "diff_sd": float(diff.std(ddof=1)) if len(diff) > 1 else None,
        "diff_counts": pairs, "better": "lower", "unit": LOSS_UNIT,
        "where": "渡した表の",
    }

    return row


def quantity_check(
    rows: pd.DataFrame, target: str, costs: dict[str, float],
    rivals: dict[str, Any], current: Optional[pd.Series]
) -> Optional[dict[str, Any]]:
    """
    量を決める型の結果を, 置いた量の損で比べる相手と比べた確認を返す関数

    相手は, 学習・評価の段階の損の差の表と同じ 2 つ. 常に学習用の分位点を
    答える場合 (置いた量は今ある量と刻みにそろえる) と, 今のやり方 (値を
    作れた行だけ. 今ある量より少なければ今ある量)

    Parameters
    ----------
    rows: pd.DataFrame
        比べる行 (level の列と正解の列を持つ)
    target: str
        正解の列の名前
    costs: dict[str, float]
        quantity_rule の損得
    rivals: dict[str, Any]
        比べる相手 (rivals.rival_spec の中身. quantile を持つ)
    current: Optional[pd.Series]
        行ごとの今のやり方の値 (無ければ None)

    Returns
    ----------
    check: Optional[dict[str, Any]]
        metric (loss), value (置いた量の損の合計), baseline (最も手強い
        相手の損の合計), baseline_name, baseline_label (None), rows,
        loss_rows (相手ごとの損の差の表の行), rivals, rival_names. 置いた
        量のある行が無いか, 相手が無ければ None
    """
    quantile = rivals.get("quantile")
    if "level" not in rows.columns or not isinstance(quantile, dict):
        return None
    level = pd.to_numeric(rows["level"], errors="coerce")
    actual = pd.to_numeric(rows[target], errors="coerce")
    valid = level.notna() & actual.notna()
    if not valid.any():
        return None
    level, actual = level[valid].astype(float), actual[valid].astype(float)
    under = np.full(len(level), costs["under_cost"])
    over = np.full(len(level), costs["over_cost"])
    stock, step = costs["stock"], costs["step"]

    def losses_of(placed: np.ndarray, mask: pd.Series) -> np.ndarray:
        # 置いた量と実際の値から, 行ごとの損 (ML-Inference と同じ式)
        found: np.ndarray = quantity_cost(
            placed, actual[mask].to_numpy(dtype=float),
            under[mask.to_numpy()], over[mask.to_numpy()]
        )
        return found

    every = pd.Series(True, index=level.index)
    model = losses_of(level.to_numpy(dtype=float), every)
    loss_rows: list[dict[str, Any]] = []
    # 常に学習用の分位点を答える場合 (決め直した損得で目指す点の水準が
    # 変われば, 学習のときの相手と違うので比べない)
    answer = quantile.get("answer")
    if quantile.get("percent") == quantile_percent(costs) and isinstance(
        answer, (int, float)
    ) and not isinstance(answer, bool):
        placed = stock + max(
            float(np.round((float(answer) - stock) / step) * step), 0.0
        )
        loss_rows.append(loss_row(
            model, losses_of(np.full(len(level), placed), every),
            str(quantile.get("name")),
        ))
    # 今のやり方 (値を作れた行だけ)
    if current is not None:
        aligned = pd.to_numeric(
            current.reindex(level.index), errors="coerce"
        )
        mask = aligned.notna()
        if mask.any():
            base = np.maximum(aligned[mask].to_numpy(dtype=float), stock)
            loss_rows.append(loss_row(
                model[mask.to_numpy()], losses_of(base, mask),
                str(rivals.get("current_name") or DEFAULT_CURRENT),
            ))
    if not loss_rows:
        return None
    # 最も手強い相手 (ML-Quest の decision_verdict と同じ選び方. 手強さは,
    # 相手ごとの判定を先に見て, 同じ判定の中を確率で並べた数)
    judged = [judge_decision_row(row, "test") for row in loss_rows]
    strengths = [
        strength if verdict.level != "unknown" else -1.0
        for verdict, strength in judged
    ]
    chosen = loss_rows[strengths.index(max(strengths))]
    check = {
        "metric": "loss",
        "value": chosen["value"],
        "baseline": chosen["trivial_value"],
        "baseline_name": chosen["trivial_name"],
        "baseline_label": None,
        "rows": chosen["rows"],
        "loss_rows": loss_rows,
        "rivals": len(loss_rows),
        "rival_names": [row["trivial_name"] for row in loss_rows],
    }

    return check


def result_check(
    frame: pd.DataFrame, target: str, task: Optional[str],
    decision: Any = None, rivals: Any = None,
    current: Optional[pd.Series] = None, build_current: bool = True
) -> Optional[dict[str, Any]]:
    """
    予測を正解の列と比べて, 当てになるかの確認の値を数え, 比べていない
    相手の名前を添える関数

    引数は counted_check と同じ

    Returns
    ----------
    check: Optional[dict[str, Any]]
        counted_check の中身. 評価の表に渡した表で数え直せない相手が
        あれば, その名前の並び uncounted も, 元の単位に戻せずに外した相手が
        あれば, その名前の並び unrestored も持つ (比べていないことを知らせる
        ため. 残った相手に負けたら結論を下げ, 負けていなければ学習のときの
        判定を結論にする)
    """
    check = counted_check(
        frame, target, task, decision, rivals, current, build_current
    )
    if check is None or not isinstance(rivals, dict):
        return check
    # 損で比べる相手は学習用の分位点と今のやり方だけなので, 元の単位に戻せ
    # ない平均値はもともと相手でない
    keys = ("uncounted",) if check["metric"] == "loss" else (
        "uncounted", "unrestored"
    )
    for key in keys:
        names = rivals.get(key)
        if isinstance(names, list) and names:
            check[key] = [str(name) for name in names]

    return check


def counted_check(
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
        の数) も持つ. 量を決める型で元の実験の損の差の表に相手があれば,
        置いた量の損で比べた quantity_check の中身 (metric は loss) に
        named と question を足したもの. 比べられなければ None (正解の列が無いか空, 予測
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
    # 量を決める型は, 学習・評価の段階と同じく置いた量の損で比べる (元の
    # 実験の損の差の表に相手があるときだけ)
    costs = quantity_rule(decision)
    if costs is not None and isinstance(rivals, dict):
        found_loss = quantity_check(rows, target, costs, rivals, current)
        if found_loss is not None:
            found_loss.update(
                current_notes(rivals, found_loss["rival_names"]),
                **current_row(
                    found_loss["loss_rows"], rivals,
                    found_loss["baseline_name"]
                )
            )
            return found_loss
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
