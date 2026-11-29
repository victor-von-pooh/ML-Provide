from typing import Any, Optional

import pandas as pd

# 結論の保留の判断 (確信が低く, 予測を使わない行. 正解率には数えない)
UNDECIDED = "保留"

# 正解の列と比べて確かめるタスク (分類は正解率, 量は平均絶対誤差)
CLASSIFICATION = "classification"
AMOUNTS = ("regression", "forecasting")


def label_text(value: Any) -> str:
    """
    分類の正解と予測を比べるための文字を返す関数

    Parameters
    ----------
    value: Any
        正解か予測の値 (1 と 1.0 と "1" を同じにする)

    Returns
    ----------
    text: str
        比べる文字
    """
    if isinstance(value, float) and value.is_integer():
        value = int(value)

    return str(value)


def result_check(
    frame: pd.DataFrame, target: str, task: Optional[str]
) -> Optional[dict[str, Any]]:
    """
    予測を正解の列と比べて, 当てになるかの確かめの値を数える関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (status と prediction の列と, 正解の列を持つ. decision の
        列で保留の行は, 予測を使わないので数えない)
    target: str
        正解の列の名前
    task: Optional[str]
        タスク

    Returns
    ----------
    check: Optional[dict[str, Any]]
        metric (accuracy か mae), value, baseline (分類はいつも最も多い
        答えにした正解率, 量はいつも平均を答えた平均絶対誤差),
        baseline_label (分類の最も多い答え), rows (比べた行の数).
        比べられなければ None (正解の列が無いか空, 予測した行が無い,
        他のタスク, 全ての行が保留)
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
    ]
    if rows.empty:
        return None
    if task == CLASSIFICATION:
        truth = rows[target].map(label_text)
        guess = rows["prediction"].map(label_text)
        common = truth.value_counts()
        check: dict[str, Any] = {
            "metric": "accuracy",
            "value": float((truth == guess).mean()),
            "baseline": float(common.iloc[0] / len(truth)),
            "baseline_label": str(common.index[0]),
            "rows": int(len(rows)),
        }
        return check
    truth_numbers = pd.to_numeric(rows[target], errors="coerce")
    guess_numbers = pd.to_numeric(rows["prediction"], errors="coerce")
    valid = truth_numbers.notna() & guess_numbers.notna()
    if not valid.any():
        return None
    truth_numbers = truth_numbers[valid].astype(float)
    guess_numbers = guess_numbers[valid].astype(float)
    check = {
        "metric": "mae",
        "value": float((truth_numbers - guess_numbers).abs().mean()),
        "baseline": float(
            (truth_numbers - truth_numbers.mean()).abs().mean()
        ),
        "baseline_label": None,
        "rows": int(valid.sum()),
    }

    return check
