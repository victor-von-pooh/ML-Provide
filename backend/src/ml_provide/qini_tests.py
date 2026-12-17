"""
効果の結果で, 渡した表を使って数え直した Qini 係数の検定

渡した表の行をブートストラップで選び直して Qini 係数を数え, 95 % の
信頼区間がでたらめに配る場合 (0) を含むかで, 差が偶然の範囲かを決める
(docs/DESIGN.md の「効果の推論パッケージ」の「結果」)
"""

import math
from typing import Any, Optional

import numpy as np
import pandas as pd
from ml_inference.uplift import OK, binary_values, frame_name, tie_order

# 選び直す回数, 信頼区間の水準, 乱数の種 (同じ表なら同じ信頼区間になるように
# 固定). 推論のたびに数えるので, 回数は行の数 × 回数が CELLS を超えない数に
# する. MIN_DRAWS 回を選び直せない大きい表は, 回数を減らして選び直しの標準
# 偏差から正規近似の区間にする (NORMAL_DRAWS 回より減らさない)
DRAWS = 1000
MIN_DRAWS = 200
NORMAL_DRAWS = 50
CELLS = 20_000_000
# 正規近似の区間の幅 (標準偏差の何倍か. 95 % の両側)
NORMAL_Z = 1.959963984540054
LEVEL = 0.95
SEED = 0
# 一度に選び直す行の数の上限 (行の数 × 回数の配列の大きさを抑えるため)
CHUNK_CELLS = 2_000_000


def tie_groups(scores: np.ndarray) -> tuple[np.ndarray, int]:
    """
    行ごとの, 値の高い順の同点のまとまりの番号を返す関数

    Parameters
    ----------
    scores: np.ndarray
        並べる値 (float64)

    Returns
    ----------
    found: tuple[np.ndarray, int]
        行ごとのまとまりの番号 (高い方から 0, 1, ...) と, まとまりの数
    """
    # ML-Inference の tie_order と同じ並びのまとまり
    order, ends = tie_order(scores)
    sorted_groups = np.zeros(len(scores), dtype=np.int64)
    sorted_groups[ends[:-1] + 1] = 1
    groups = np.empty(len(scores), dtype=np.int64)
    groups[order] = np.cumsum(sorted_groups)
    found = (groups, len(ends))

    return found


def curve_parts(
    keys: np.ndarray, size: int, count: int, treated: np.ndarray,
    result: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    選び直した行ごとの, Qini の曲線の下の面積と終わりの値を求める関数

    ML-Inference の qini_points と同じ決まりで, 選び直した表で数えた値と
    同じになる (選ばれなかったまとまりは幅 0 の点になるため)

    Parameters
    ----------
    keys: np.ndarray
        選び直した行のまとまりの番号に, 選び直しの番号 × count を足した値
    size: int
        選び直しの数
    count: int
        まとまりの数
    treated: np.ndarray
        選び直した行の処置 (処置の群なら 1, 対照の群なら 0)
    result: np.ndarray
        選び直した行の結果

    Returns
    ----------
    parts: tuple[np.ndarray, np.ndarray]
        選び直しごとの曲線の下の面積と, 曲線の終わりの値
    """

    def sums(weights: Optional[np.ndarray]) -> np.ndarray:
        # まとまりごとの和を上位から積み上げた値 (選び直し × まとまり)
        found = np.bincount(keys, weights=weights, minlength=size * count)
        return np.cumsum(found.reshape(size, count), axis=1)

    rows = sums(None).astype(np.float64)
    n_t = sums(treated)
    y_t = sums(treated * result)
    n_c = rows - n_t
    y_c = sums(result) - y_t
    ratio = np.divide(n_t, n_c, out=np.zeros_like(n_t), where=n_c > 0)
    values = np.where(n_c > 0, y_t - y_c * ratio, y_t)
    # (0, 0) から始めた台形の面積の和
    zero = np.zeros((size, 1))
    rows = np.hstack([zero, rows])
    values = np.hstack([zero, values])
    area = ((values[:, 1:] + values[:, :-1]) / 2 * np.diff(rows, axis=1)).sum(
        axis=1
    )
    parts = (area, values[:, -1])

    return parts


def resampled_qini(
    scores: np.ndarray, treatment: np.ndarray, outcome: np.ndarray,
    picked: np.ndarray
) -> np.ndarray:
    """
    選び直した行ごとの Qini 係数を求める関数

    ML-Inference の qini_coefficient と同じ決まり

    Parameters
    ----------
    scores: np.ndarray
        行ごとの効果の見積もり (float64)
    treatment: np.ndarray
        処置の群なら 1, 対照の群なら 0 (float64)
    outcome: np.ndarray
        結果 (float64)
    picked: np.ndarray
        選び直した行の位置 (選び直しの数 × 行の数)

    Returns
    ----------
    coefficients: np.ndarray
        選び直しごとの (A − B) / (P − B). P − B が 0 なら 0
    """
    size, rows = picked.shape
    treated = treatment[picked].ravel()
    result = outcome[picked].ravel()
    offsets = np.arange(size)[:, None]
    # 見積もりの並び, 無作為の直線, 理想の並びの面積
    groups, count = tie_groups(scores)
    area, last = curve_parts(
        (groups[picked] + offsets * count).ravel(), size, count, treated,
        result
    )
    random = rows * last / 2
    groups, count = tie_groups(np.where(treatment == 1, outcome, -outcome))
    ideal, _ = curve_parts(
        (groups[picked] + offsets * count).ravel(), size, count, treated,
        result
    )
    denominator = ideal - random
    safe = np.where(denominator == 0, 1.0, denominator)
    coefficients = np.where(denominator == 0, 0.0, (area - random) / safe)

    return coefficients


def qini_interval(
    scores: np.ndarray, treatment: np.ndarray, outcome: np.ndarray,
    seed: int = SEED
) -> dict[str, Any]:
    """
    Qini 係数の信頼区間をブートストラップで求める関数

    Parameters
    ----------
    scores: np.ndarray
        行ごとの効果の見積もり
    treatment: np.ndarray
        処置の群なら 1, 対照の群なら 0
    outcome: np.ndarray
        結果 (0 と 1 か額)
    seed: int = SEED
        乱数の種

    Returns
    ----------
    interval: dict[str, Any]
        low と high (区間の両端), level (区間の水準), draws (選び直した
        回数), seed (乱数の種), method (区間の求め方), verdict (区間が全て
        0 より上なら good, 全て 0 より下なら bad, 0 を含めば chance).
        method は, 選び直した Qini 係数の 2.5 % 点と 97.5 % 点なら
        percentile, 表の Qini 係数 ∓ 1.96 × 選び直しの標準偏差なら normal
    """
    scores = np.asarray(scores, dtype=np.float64)
    treatment = np.asarray(treatment, dtype=np.float64)
    outcome = np.asarray(outcome, dtype=np.float64)
    rows = len(scores)
    draws = min(DRAWS, CELLS // max(rows, 1))
    method = "percentile"
    if draws < MIN_DRAWS:
        draws = max(NORMAL_DRAWS, draws)
        method = "normal"
    rng = np.random.default_rng(seed)
    # 選び直しでは, 行の位置を重複ありで選ぶ. 一度に選ぶ数は配列の大きさで
    # 区切る
    step = max(1, CHUNK_CELLS // max(rows, 1))
    found: list[np.ndarray] = []
    done = 0
    while done < draws:
        size = min(step, draws - done)
        picked = rng.integers(0, rows, size=(size, rows))
        found.append(resampled_qini(scores, treatment, outcome, picked))
        done += size
    coefficients = np.concatenate(found)
    if method == "percentile":
        tail = (1 - LEVEL) / 2
        low, high = (float(value) for value in np.quantile(
            coefficients, [tail, 1 - tail]
        ))
    else:
        # 行が多いと Qini 係数の分布は正規に近いので, 表の値 ∓ 1.96 × 標準
        # 偏差
        center = float(resampled_qini(
            scores, treatment, outcome, np.arange(rows)[None, :]
        )[0])
        spread = NORMAL_Z * float(np.std(coefficients, ddof=1))
        low, high = center - spread, center + spread
    verdict = "good" if low > 0 else "bad" if high < 0 else "chance"
    interval = {
        "low": low, "high": high, "level": LEVEL, "draws": int(draws),
        "seed": int(seed), "method": method, "verdict": verdict,
    }

    return interval


def measured_interval(
    bundle: Any, frame: pd.DataFrame, summary: Any
) -> Optional[dict[str, Any]]:
    """
    渡した表を使って数え直した Qini 係数の信頼区間を返す関数

    数える行は ML-Inference の数え直し (uplift.measure) と同じ. 予測できた
    行のうち, 処置が 0 か 1 で結果が有限の数の行

    Parameters
    ----------
    bundle: Any
        読んだ効果の推論パッケージ (ML-Inference の Bundle)
    frame: pd.DataFrame
        推論した予測の表
    summary: Any
        効果の結論の要約 (measured が無ければ数えない)

    Returns
    ----------
    interval: Optional[dict[str, Any]]
        qini_interval の信頼区間 (数え直しが無ければ None)
    """
    # 数え直しの無い結果 (処置か結果の列が無い表) は数えない
    if not isinstance(summary, dict) or not isinstance(
        summary.get("measured"), dict
    ):
        return None
    treatment = frame_name(bundle.info["uplift"]["treatment"])
    outcome = bundle.cache["uplift_dataset"].recipe.get("target")
    outcome = frame_name(str(outcome)) if outcome else None
    if treatment not in frame.columns or outcome not in frame.columns:
        return None
    ok = frame[frame["status"] == OK]
    t = binary_values(ok[treatment], True)
    y = binary_values(ok[outcome], False)
    use = np.isfinite(t) & np.isfinite(y)
    effects = ok["effect"].to_numpy(dtype=np.float64)[use]
    if not (t[use] == 1).any() or not (t[use] == 0).any() or (
        not all(math.isfinite(value) for value in effects)
    ):
        return None
    interval = qini_interval(effects, t[use], y[use])

    return interval
