import re
from typing import Any, Optional

import pandas as pd

# 結論の保留の判断 (確信が低く, 予測を使わない行. 正解率には数えない)
UNDECIDED = "保留"

# 整数の値を小数で書いた文字 (文字で読んだ表の 1.0 など)
WHOLE_TEXT = re.compile(r"-?[0-9]+\.0+")

# 正解の列と比べて確かめるタスク (分類は正解率, 量は平均絶対誤差)
CLASSIFICATION = "classification"
AMOUNTS = ("regression", "forecasting")


def label_text(value: Any) -> str:
    """
    分類の正解と予測を比べるための文字を返す関数

    Parameters
    ----------
    value: Any
        正解か予測の値 (1, 1.0, "1", "1.0" を同じにする)

    Returns
    ----------
    text: str
        比べる文字
    """
    # 文字で読んだ表の "1.0" も, 数で読んだ表の 1.0 と同じ文字にする
    # (読み方で答え合わせの結果が変わらないように)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if WHOLE_TEXT.fullmatch(text):
            value = int(text.split(".")[0])

    return str(value)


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


def result_check(
    frame: pd.DataFrame, target: str, task: Optional[str]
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

    Returns
    ----------
    check: Optional[dict[str, Any]]
        metric (accuracy か mae), value, baseline (分類はいつも最も多い
        答えにした正解率, 量はいつも平均を答えた平均絶対誤差),
        baseline_label (分類の最も多い答え), rows (比べた行の数).
        比べられなければ None (正解の列が無いか空, 予測した行が無い,
        他のタスク, 全ての行が保留か学習に使った件)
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
