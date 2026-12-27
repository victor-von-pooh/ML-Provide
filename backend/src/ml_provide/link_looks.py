"""
段をつないだ推論で, 渡す値を次の段の前処理に通し, どう読まれるかを調べる部品

次の段が学習した列の型は推論パッケージに残らないが, 前処理の手順と, 手順が覚え
た値 (種類の一覧, 平均など) は残る. 渡す値にその手順をかけて, 学習した種類に
当たるか, 条件に合うか, 値の違いが残るかを見る
"""

import math
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

import ml_inference
import numpy as np
import pandas as pd
from ml_eda import STEPS
from ml_eda.recipe import category_key, mean_name
from ml_inference.class_labels import (
    compared_values,
    number_name,
    value_kind,
)

# 値を種類の一覧と照らす手順
ENCODERS = ("one_hot", "label_encode")

# 列の値を決めた値と比べる手順
CHOOSERS = ("condition", "filter_rows")

# 列の値をその場で書き換える手順
CHANGERS = (
    "normalize_text", "cast", "impute", "clip", "log", "standardize",
    "minmax", "datetime_parts", *ENCODERS
)

# filter_rows で行が残るか (1 か 0) を入れる列の名前の始まり
KEPT = "filter_rows"

# 列の値の広がりを覚えて, 値の大きさをそろえる手順
SCALERS = ("standardize", "minmax")

# 値と同じかどうかを見る条件
SAME = ("==", "!=", "in")

# one_hot が種類の一覧に残す数の既定値 (ML-EDA の決まり. あふれた種類は, 学習
# のときもどの種類にも当てはめない)
MAX_CATEGORIES = 20


class Learned(NamedTuple):
    # 次の段の前処理に残っている, つなぎの列の値 (種類の一覧, 条件で同じかを
    # 比べる値, 空の値を埋めると決めた値) と, 過去の値も使うか, 値の表記か型を
    # 変えてから学習したか
    kinds: list[str]
    compared: list[Any]
    filled: list[str]
    lagged: bool
    changed: bool


class Used(NamedTuple):
    # 列を使う手順と, 手順が使う列, そのうち元の値のままの列
    spec: dict[str, Any]
    names: list[str]
    plain: list[str]


@dataclass
class Look:
    # 渡す値 (前の段のクラスの順) と, 値ごとの, 次の段が学習した種類とみなせる
    # か, 種類の一覧にあるか, 条件で比べる値と同じだった数と, 前処理の後の値と,
    # 次の段が覚えた値の広がりが, 渡す 2 つの値だけの列のものか (覚えていなけ
    # れば None)
    values: pd.Series
    seen: np.ndarray
    listed: np.ndarray
    hits: np.ndarray
    inputs: pd.DataFrame
    paired: Optional[bool]

    @property
    def flat(self) -> bool:
        """
        どの値を渡しても, 前処理の後の値が同じかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        flat: bool
            2 つ以上の値があり, 全て同じ値になるか (次の段がこの列を使わない
            なら偽)
        """
        flat = len(self.values) > 1 and self.inputs.shape[1] > 0 and (
            len(self.inputs.drop_duplicates()) == 1
        )

        return flat


def of_pair(
    column: pd.Series, spec: dict[str, Any], state: list[float],
    rows: Optional[int]
) -> bool:
    """
    手順が覚えた値の広がりが, 2 つの値だけの列から求めたものかを返す関数

    標準偏差は, 2 つの値だけの列なら, 平均と行の数から 1 つに決まる

    Parameters
    ----------
    column: pd.Series
        2 つの値の入った列
    spec: dict[str, Any]
        手順 (SCALERS のどれか)
    state: list[float]
        覚えた値 (標準化は平均と標準偏差, minmax は最小値と, 最大値との差)
    rows: Optional[int]
        学習に使った行の数 (分からなければ None)

    Returns
    ----------
    found: bool
        2 つの値だけの列から求めたものか
    """
    values = sorted(set(column.dropna().astype(float)))
    if len(values) != 2:
        return False
    low, high = values
    center, scale = state
    if spec["op"] == "minmax":
        return math.isclose(center, low, abs_tol=1e-9) and math.isclose(
            scale, high - low
        )
    spread = (center - low) * (high - center)
    extra = scale ** 2 / spread - 1 if spread > 0 else 0.0
    if extra <= 0:
        return False
    # (標準偏差は 行の数 - 1 で割って求めるので, 行の数だけ大きくなる)
    count = 1 / extra + 1
    many = (center - low) / (high - low) * count
    slack = 1e-6 * count
    found = count < (rows or math.inf) + 0.5 and all(
        abs(number - round(number)) < slack for number in (count, many)
    )

    return found


def is_text(column: pd.Series) -> bool:
    """
    文字の入った列かを返す関数

    Parameters
    ----------
    column: pd.Series
        列

    Returns
    ----------
    text: bool
        空でない値に文字があるか
    """
    text = any(isinstance(value, str) for value in column.dropna())

    return text


def column_steps(bundle: ml_inference.Bundle, column: str) -> list[Used]:
    """
    推論パッケージの前処理のうち, 列とその列から作った列を使う手順を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    column: str
        列の名前

    Returns
    ----------
    steps: list[Used]
        かける順の手順 (lag が作る過去の値の列は元の値のまま. 番号に変えた後の
        列と, 条件の結果を入れた列は元の値ではない)
    """
    names = [column]
    changed: set[str] = set()
    steps = []
    for spec in bundle.dataset.recipe.get("steps") or []:
        op = spec["op"]
        state = spec.get("state") or {}
        listed = [spec.get("column")] if op in CHOOSERS else [
            *(state.get("columns") or []), *(state.get("categories") or {}),
            *(state.get("values") or {})
        ]
        used = [name for name in names if name in listed]
        if not used:
            continue
        plain = [name for name in used if name not in changed]
        steps.append(Used(spec, used, plain))
        made = []
        if op == "lag":
            made = [f"{name}_lag{lag}" for name in plain
                    for lag in spec.get("lags") or []]
        elif op == "condition":
            made = [str(spec.get("name") or used[0])]
            changed.update(made)
        elif op in ENCODERS:
            changed.update(used)
        names += [name for name in made if name not in names]

    return steps


def learned_values(bundle: ml_inference.Bundle, column: str) -> Learned:
    """
    推論パッケージの前処理に残っている, 学習のときの列の値を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    column: str
        列の名前

    Returns
    ----------
    learned: Learned
        列の値
    """
    kinds: list[str] = []
    compared: list[Any] = []
    filled: list[str] = []
    lagged = changed = False
    for spec, _, plain in column_steps(bundle, column):
        op = spec["op"]
        state = spec.get("state") or {}
        changed |= op == "normalize_text" or (
            op == "cast" and spec.get("to") == "int"
        )
        if op == "lag":
            lagged = True
        elif op in ENCODERS:
            for name in plain:
                kinds += map(str, state["categories"].get(name) or [])
        elif op in CHOOSERS and plain and spec.get("compare", "==") in SAME:
            compared += compared_values(spec)
        elif op == "impute" and spec.get("strategy") == "constant":
            values = state.get("values") or {}
            filled += [category_key(values[name]) for name in plain
                       if values.get(name) is not None]

    learned = Learned(
        list(dict.fromkeys(kinds)), compared, filled, lagged, changed
    )

    return learned


def written_kinds(learned: Learned) -> list[str]:
    """
    次の段が学習した種類のうち, 表に書いてあった値を返す関数

    Parameters
    ----------
    learned: Learned
        次の段に残っている値

    Returns
    ----------
    kinds: list[str]
        種類 (空の値を文字にしたものと, 空の値を埋めると決めた値を除く)
    """
    blanks = {"nan", "None", "<NA>", "", *learned.filled}
    kinds = [kind for kind in learned.kinds if kind not in blanks]

    return kinds


def reads_column(bundle: ml_inference.Bundle, column: str) -> bool:
    """
    推論パッケージが, 列の値を使って予測するかを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    column: str
        列の名前

    Returns
    ----------
    reads: bool
        学習に使った列か, 値を見る手順をかけた列か
    """
    reads = column in bundle.dataset.features or any(
        used.spec["op"] in (*CHOOSERS, *CHANGERS, "lag")
        for used in column_steps(bundle, column)
    )

    return reads


def value_forms(texts: list[str], blank: bool) -> list[pd.Series]:
    """
    値の文字を, 表の列に入りうる型にした並びを返す関数

    Parameters
    ----------
    texts: list[str]
        値の文字
    blank: bool
        空の行もあるか (あれば, どの並びも最後に空の値を足す)

    Returns
    ----------
    forms: list[pd.Series]
        文字の並びと, 数 (整数, 小数の順) か真偽の並び (数の型にすると違う値が
        同じになるなら, 文字だけ)
    """
    empty = [np.nan] if blank else []
    forms = [pd.Series(texts + empty, dtype=object)]
    kind = value_kind(texts)
    if kind == "bool":
        forms.append(pd.Series([text == "True" for text in texts] + empty))
    elif kind == "number":
        numbers = [float(str(number_name(text))) for text in texts]
        if len(set(numbers)) == len(set(texts)):
            whole = [int(number) for number in numbers
                     if number.is_integer()]
            if len(whole) == len(numbers):
                # 空の行があると pandas は整数の列を小数にするので, 整数の
                # まま持つ並びは後の候補
                forms.append(pd.Series(whole + empty))
            forms.append(pd.Series(numbers + empty, dtype=float))
            if blank and len(whole) == len(numbers):
                forms.append(pd.Series(whole + empty, dtype=object))

    return forms


def read_step(
    frame: pd.DataFrame, spec: dict[str, Any], used: list[str]
) -> pd.DataFrame:
    """
    つなぎの列だけの表に, 次の段の前処理の手順を 1 つかける関数

    Parameters
    ----------
    frame: pd.DataFrame
        つなぎの列と, 前の手順が作った列の表
    spec: dict[str, Any]
        手順
    used: list[str]
        手順が使う列

    Returns
    ----------
    frame: pd.DataFrame
        かけた後の表 (行は減らさない. 行を選ぶ条件は, 残るかどうかの列にする)

    Raises
    ----------
    TypeError
        文字の列を数と比べるか, 数の列を文字と比べる場合 (pandas は合わない
        だけの答えを返すことがある)
    ValueError
        値を手順にかけられない場合
    """
    op = spec["op"]
    if op in CHOOSERS:
        name = used[0]
        compared = compared_values(spec)
        words = any(isinstance(value, str) for value in compared)
        if compared and is_text(frame[name]) != words:
            raise TypeError(f"{name} の値と条件の値の型が違います。")
        made = {} if op == "condition" else {
            "name": f"{KEPT} {len(frame.columns)}"
        }
        frame = STEPS["condition"].apply(frame, {**spec, **made}, {})
        return frame
    if op == "lag":
        # 過去の値の列にも, 前の段の答えが入る
        for name in used:
            for lag in spec.get("lags") or []:
                frame[f"{name}_lag{lag}"] = frame[name]
            for window in spec.get("windows") or []:
                if is_text(frame[name]):
                    raise TypeError(f"{name} の文字は平均にできません。")
                mean = mean_name(name, window, spec.get("gap", 1))
                frame[mean] = frame[name].astype(float)
        return frame
    if op == "drop_columns":
        return frame.drop(columns=used)
    if op not in CHANGERS:
        return frame
    state = {
        key: {name: item[name] for name in used if name in item}
        if isinstance(item, dict) else item
        for key, item in (spec.get("state") or {}).items()
    }
    params = {key: value for key, value in spec.items()
              if key not in ("op", "state")}
    frame = STEPS[op].apply(
        frame, {**params, "columns": used}, {**state, "columns": used}
    )

    return frame


def filled(frame: pd.DataFrame, gone: np.ndarray) -> pd.DataFrame:
    """
    次の段が除く行の値を, 残る行の値に替える関数

    除いた「不明」は, 後の手順 (数に変える手順など) にはかけられない

    Parameters
    ----------
    frame: pd.DataFrame
        filter_rows で行が残るかの列 (KEPT) を足した表
    gone: np.ndarray
        行ごとの, 除くか

    Returns
    ----------
    frame: pd.DataFrame
        替えた表 (KEPT の列は変えない)
    """
    stay = np.flatnonzero(~gone)
    names = [name for name in frame.columns
             if not str(name).startswith(f"{KEPT} ")]
    rows = np.where(gone, stay[0], np.arange(len(frame)))
    frame = pd.concat([
        frame[names].iloc[rows].reset_index(drop=True),
        frame.drop(columns=names)
    ], axis=1)

    return frame


def looked(
    bundle: ml_inference.Bundle, column: str, values: pd.Series, blank: bool
) -> Optional[Look]:
    """
    値の並びを次の段の前処理に通し, どう読まれるかを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        次の段の推論パッケージ
    column: str
        つなぎの列
    values: pd.Series
        渡す値の候補 (value_forms の 1 つ)
    blank: bool
        最後の値が, 空の行の分か

    Returns
    ----------
    look: Optional[Look]
        読まれ方 (値の型が次の段の前処理に合わなければ None)
    """
    count = len(values) - int(blank)
    frame = pd.DataFrame({column: values})
    seen = np.ones(len(values), dtype=bool)
    hits = np.zeros(len(values), dtype=int)
    listed = np.zeros(len(values), dtype=bool)
    paired = None
    splits = bundle.dataset.info.get("splits") or {}
    rows = (splits.get("train") or {}).get("rows")
    # (filter_rows で除く種類の行は, 学習していなくても次の段が落とす)
    gone = np.zeros(len(values), dtype=bool)
    try:
        for spec, used, plain in column_steps(bundle, column):
            op = spec["op"]
            for name in plain if op in ENCODERS else []:
                kinds = set(map(str, spec["state"]["categories"][name]))
                keys = frame[name].map(category_key, na_action="ignore")
                found = keys.isin(kinds).to_numpy()
                listed |= found & ~gone
                full = op == "one_hot" and len(kinds) >= int(
                    spec.get("max_categories", MAX_CATEGORIES)
                )
                seen &= found | gone | full
            if op in CHOOSERS and plain and (
                spec.get("compare", "==") in SAME
            ):
                for value in compared_values(spec):
                    hits += (frame[plain[0]] == value).to_numpy(dtype=bool)
            for name in used if op in SCALERS else []:
                paired = paired is not False and name in plain and of_pair(
                    frame[name], spec, spec["state"]["values"][name], rows
                )
            frame = read_step(frame, spec, used)
            if op == "filter_rows":
                gone |= (frame.iloc[:, -1] == 0).to_numpy()
                if gone.all():
                    # 残る行が無ければ, 後の手順にはかからない
                    frame = frame.filter(regex=f"^{KEPT} ")
                    break
                frame = filled(frame, gone)
        names = [str(name) for name in frame.columns]
        features = [name for name in names
                    if name in bundle.dataset.features]
        # (どの値の行も残す filter_rows は, 値を見分けていない)
        kept = [name for name in names if name.startswith(f"{KEPT} ")
                and not (frame[name].iloc[:count] == 1).all()]
        inputs = frame[features + kept].astype(float)
    except (TypeError, ValueError):
        return None
    look = Look(values.iloc[:count], seen[:count], listed[:count],
                hits[:count], inputs.iloc[:count], paired)

    return look


def fits(look: Optional[Look]) -> bool:
    """
    渡す値を, 次の段が学習のときと同じように読めているかを返す関数

    Parameters
    ----------
    look: Optional[Look]
        読まれ方 (型が合わなければ None)

    Returns
    ----------
    fit: bool
        値を全て読めて, 値の違いも残るか
    """
    fit = look is not None and bool(look.seen.all()) and not look.flat

    return fit


def best_look(
    bundle: ml_inference.Bundle, column: str, texts: list[str], blank: bool,
    coded: bool = False
) -> Optional[Look]:
    """
    値の文字を, 次の段が学習のときと同じように読める型にする関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        次の段の推論パッケージ
    column: str
        つなぎの列
    texts: list[str]
        値の文字
    blank: bool
        空の行もあるか
    coded: bool = False
        値が学習のときの番号か (番号の列は数なので, 文字のままは試さない)

    Returns
    ----------
    look: Optional[Look]
        初めに合った型の読まれ方 (合う型が無ければ, 読める値の多いもの. どの
        型も手順にかけられなければ None)
    """
    found = [look for form in value_forms(texts, blank)[int(coded):] if (
        look := looked(bundle, column, form, blank)
    ) is not None]
    look = next((one for one in found if fits(one)), None)
    if look is None:
        look = max(found, key=lambda one: int(one.seen.sum()), default=None)

    return look
