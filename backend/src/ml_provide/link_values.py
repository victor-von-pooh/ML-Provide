"""
段をつないだ推論で, 前の段の予測を, 次の段が学習した書き方と型にする部品

次の段は, つなぎの列に書いてある値で学習している. その列の型は推論パッケージ
に残らないので, 渡せる値の候補 (数, 真偽, 文字, 学習のときの番号) を次の段の
前処理に順に通し, 学習のときと同じように読めるものを選ぶ. どの候補も読めない
ときは, 何も言わずに当たらなくなるので, 渡さずに理由を伝える
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, NamedTuple, Optional

import ml_inference
import numpy as np
import pandas as pd
from ml_eda import STEPS
from ml_eda.recipe import category_key, mean_name
from ml_inference.class_labels import (
    compared_values,
    learned_labels,
    number_name,
    rewriting_steps,
    value_kind,
)

from ml_provide.class_words import (
    SHOWN_CLASSES,
    class_words,
    raw_of,
    rewrites_classes,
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

# 値と同じかどうかを見る条件
SAME = ("==", "!=", "in")

# one_hot が種類の一覧に残す数の既定値 (ML-EDA の決まり. あふれた種類は, 学習
# のときもどの種類にも当てはめない)
MAX_CATEGORIES = 20

# 値を渡せないことと, 渡せるようにする方法 (画面の文)
REFUSED = (
    "{before}の予測を、{after}の入力の列「{column}」に渡せません。{reason}"
)
SAME_NEXT = (
    "「{column}」の値の書き方を {before}の答え ({answers}) にそろえて "
    "{after}を学習し直すと、つなげます。"
)
NUMBER_REASON = (
    "{before}は数を予測しますが、{after}はこの列を決まった種類の値 ({learned}) "
    "として学習しています。{after}を、この列を数のまま使う前処理で学習し直すと、"
    "つなげます。"
)
KIND_REASON = (
    "{before}の答えに、{after}の前処理をかけられません。{after}は、この列を数か"
    "真偽の値として学習したと考えられます。"
)
REWRITTEN_REASON = (
    "{before}は、「{column}」の値を前処理の条件で 2 つに分けてから学習している"
    "ので、答えを元の値に戻せません。"
)
EITHER_REASON = (
    "{before}の答え「{lost}」が、{after}が別々の種類として学習した値 "
    "({owners}) のどれに当たるかを決められません。"
)
UNKNOWN_REASON = (
    "{before}の答え ({lost}) が、{after}が学習した値 ({learned}) のどれとも"
    "合いません。"
)
SAME_REASON = (
    "{before}のどの答えを渡しても、{after}の前処理の後の値が同じになります。"
    "{after}が学習した値と、書き方が違うと考えられます。"
)

# 次の段が学習していない種類の行を予測しない理由 (画面の文)
UNSEEN_ROW = (
    "{before}の予測「{lost}」は、{after}が学習した「{column}」の値 "
    "({learned}) に無いので、予測していません。"
)


class LinkError(ValueError):
    """
    前の段の予測を, 次の段に渡せないことを表す例外 (文は画面に出せる形)
    """


class Link(NamedTuple):
    # 前の段と次の段の呼び方と, つなぎの列 (前の段の目的の列と, 次の段の列)
    before: str
    after: str
    output: str
    column: str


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
    # 渡す値 (前の段のクラスの順) と, 値ごとの, 次の段が学習した種類か, 条件で
    # 比べる値と同じだった数, 前処理の後の値と, どの値かに当たった種類
    values: pd.Series
    seen: np.ndarray
    hits: np.ndarray
    inputs: pd.DataFrame
    met: set[str]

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

    @property
    def score(self) -> tuple[int, int, bool, int]:
        """
        学習のときと同じように読めたと言える度合いを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        score: tuple[int, int, bool, int]
            次の段が読める値の数, 一覧の種類に当たった数, 値の違いが残るか,
            条件で比べる値と同じだった数 (大きいほど確か)
        """
        score = (int(self.seen.sum()), len(self.met), not self.flat,
                 int(self.hits.sum()))

        return score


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


def value_forms(texts: list[str], blank: bool) -> list[pd.Series]:
    """
    クラスの文字を, 表の列に入りうる型にした並びを返す関数

    Parameters
    ----------
    texts: list[str]
        クラスの文字
    blank: bool
        空の行もあるか (あれば, どの並びも最後に空の値を足す)

    Returns
    ----------
    forms: list[pd.Series]
        数 (整数, 小数の順) か真偽の並びと, 文字の並び (数の型にすると違う
        クラスが同じ値になるなら, 文字だけ)
    """
    empty = [np.nan] if blank else []
    forms = []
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
    forms.append(pd.Series(texts + empty, dtype=object))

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
    met: set[str] = set()
    # (filter_rows で除く種類の行は, 学習していなくても次の段が落とす)
    gone = np.zeros(len(values), dtype=bool)
    try:
        for spec, used, plain in column_steps(bundle, column):
            op = spec["op"]
            for name in plain if op in ENCODERS else []:
                kinds = set(map(str, spec["state"]["categories"][name]))
                keys = frame[name].map(category_key, na_action="ignore")
                found = keys.isin(kinds).to_numpy()
                met |= kinds & set(keys.dropna())
                full = op == "one_hot" and len(kinds) >= int(
                    spec.get("max_categories", MAX_CATEGORIES)
                )
                seen &= found | gone | (full and bool(found.any()))
            if op in CHOOSERS and plain and (
                spec.get("compare", "==") in SAME
            ):
                for value in compared_values(spec):
                    hits += (frame[plain[0]] == value).to_numpy(dtype=bool)
            frame = read_step(frame, spec, used)
            if op == "filter_rows":
                gone |= (frame.iloc[:, -1] == 0).to_numpy()
        names = [str(name) for name in frame.columns]
        features = [name for name in names
                    if name in bundle.dataset.features]
        # (どの値の行も残す filter_rows は, 値を見分けていない)
        rows = [name for name in names if name.startswith(f"{KEPT} ")
                and not (frame[name].iloc[:count] == 1).all()]
        inputs = frame[features + rows].astype(float)
    except (TypeError, ValueError):
        return None
    look = Look(values.iloc[:count], seen[:count], hits[:count],
                inputs.iloc[:count], met)

    return look


def best_look(
    bundle: ml_inference.Bundle, column: str, texts: list[str], blank: bool
) -> Optional[Look]:
    """
    クラスの文字を, 次の段が学習のときと同じように読める型にする関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        次の段の推論パッケージ
    column: str
        つなぎの列
    texts: list[str]
        クラスの文字
    blank: bool
        空の行もあるか

    Returns
    ----------
    look: Optional[Look]
        一番確かな型の読まれ方 (同じなら, 表を読んだときにふつうなる型. どの
        型も合わなければ None)
    """
    found = [look for form in value_forms(texts, blank) if (
        look := looked(bundle, column, form, blank)
    ) is not None]
    look = max(found, key=lambda item: item.score, default=None)

    return look


def listed(texts: Iterable[str]) -> str:
    """
    値の並びを, 文に出す形にする関数

    Parameters
    ----------
    texts: Iterable[str]
        値の文字

    Returns
    ----------
    text: str
        書いてあるとおりの値を「、」でつないだ文字 (多ければ「など」を付ける)
    """
    names = list(texts)
    text = "、".join(names[:SHOWN_CLASSES]) + (
        " など" if len(names) > SHOWN_CLASSES else ""
    )

    return text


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


def answers_of(
    before: ml_inference.Bundle, steps: list[dict[str, Any]],
    texts: list[str]
) -> list[Optional[str]]:
    """
    表に書いてある値に, 前の段の目的の列の前処理をかけた答えを返す関数

    Parameters
    ----------
    before: ml_inference.Bundle
        前の段の推論パッケージ
    steps: list[dict[str, Any]]
        目的の列を書き換える手順 (番号に変える手順を除く)
    texts: list[str]
        表に書いてある値の文字

    Returns
    ----------
    answers: list[Optional[str]]
        値ごとの答え (前処理をかけられない値は None)
    """
    if not steps or not texts:
        return list(texts)
    forms = value_forms(texts, False)
    # (文字と比べる条件は, 数の型にすると 01 が 1 になって合わない)
    if steps[0]["op"] == "condition" and any(
        isinstance(value, str) for value in compared_values(steps[0])
    ):
        forms = forms[-1:]
    answers: list[Optional[str]] = [None] * len(texts)
    for form in forms:
        answers = list(learned_labels(before, form, steps))
        if any(answer is not None for answer in answers):
            break

    return answers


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


def split_texts(
    names: list[str], codes: list[str], learned: Learned,
    answers: list[Optional[str]]
) -> Optional[dict[int, list[str]]]:
    """
    前の段が目的の列を条件で 2 つに分けているときに, 答えごとの, 次の段が学習
    した値を返す関数

    次の段は, 前の段が分ける前の値で学習していることも, 分けた後の名前で学習
    していることもある. 種類の一覧の全体から, どちらか 1 つに決まるときだけ
    渡せる (分けた後の「1」と元の値の「1」は別のもの)

    Parameters
    ----------
    names: list[str]
        前の段の答え
    codes: list[str]
        前の段の答えの番号 (番号に変えて学習していなければ空)
    learned: Learned
        次の段に残っている値
    answers: list[Optional[str]]
        learned.kinds の値ごとの, 前の段の答え

    Returns
    ----------
    owners: Optional[dict[int, list[str]]]
        答えの位置から, 当てはまる値の並び (決まらなければ None)
    """
    kinds = set(written_kinds(learned))
    # 表記か型を変えた後の種類からは, 分ける前の値が分からない
    owners = {} if learned.changed else {
        index: [kind for kind, answer in zip(
            learned.kinds, answers, strict=True
        ) if answer == name and kind in kinds]
        for index, name in enumerate(names)
    }
    raw = bool(owners) and all(owners.values())
    same = bool(kinds) and kinds <= set(names)
    if raw and (not same or all(
        name in owners[index] for index, name in enumerate(names)
    )):
        return owners
    if same and not raw:
        return {index: [name] for index, name in enumerate(names)}
    if kinds and codes and kinds <= set(codes) and not same:
        return {index: [code] for index, code in enumerate(codes)}

    return None


def original_texts(
    after: ml_inference.Bundle, column: str, names: list[str],
    owners: dict[int, list[str]], blank: bool
) -> tuple[list[str], dict[int, list[str]]]:
    """
    前の段の答えごとに, 次の段が学習した値を 1 つ選ぶ関数

    前の段だけが「Hare」を「hare」にそろえて学習しているときの「hare」は,
    「Hare」に戻さないと次の段が読めない

    Parameters
    ----------
    after: ml_inference.Bundle
        次の段の推論パッケージ
    column: str
        つなぎの列
    names: list[str]
        前の段の答え
    owners: dict[int, list[str]]
        答えの位置から, その答えになる値の並び (無い答えはそのまま渡す)
    blank: bool
        空の行もあるか

    Returns
    ----------
    found: tuple[list[str], dict[int, list[str]]]
        答えごとの値と, 値が 1 つに決まらなかった答えの位置から, 当てはまる値
        の並び
    """
    pool = list(dict.fromkeys(
        text for texts in owners.values() for text in texts
    ))
    look = best_look(after, column, pool, blank) if pool else None
    found = list(names)
    unsure = {}
    for index, texts in owners.items():
        places = [pool.index(text) for text in texts]
        if look is None or not places:
            continue
        points = [(bool(look.seen[place]), int(look.hits[place]))
                  for place in places]
        best = [place for place, point in zip(places, points, strict=True)
                if point == max(points)]
        if names[index] in {pool[place] for place in best}:
            continue
        found[index] = pool[best[0]]
        if len(look.inputs.iloc[best].drop_duplicates()) > 1:
            unsure[index] = [pool[place] for place in best]

    return found, unsure


def candidate_texts(
    before: ml_inference.Bundle, after: ml_inference.Bundle, link: Link,
    blank: bool
) -> tuple[list[list[str]], dict[int, list[str]]]:
    """
    前の段の答えを次の段に渡すときの, 書き方の候補を返す関数

    Parameters
    ----------
    before: ml_inference.Bundle
        前の段の推論パッケージ
    after: ml_inference.Bundle
        次の段の推論パッケージ
    link: Link
        つなぎの列
    blank: bool
        空の行もあるか

    Returns
    ----------
    found: tuple[list[list[str]], dict[int, list[str]]]
        答えの順の値の並び (優先する順. 渡せる書き方が決まらなければ空) と,
        値が 1 つに決まらなかった答えの位置から, 当てはまる値の並び
    """
    raw = raw_of(before)
    words = class_words(before)
    names = list(words.values()) or list(before.classes)
    codes = list(words)
    steps = rewriting_steps(raw) if rewrites_classes(raw) else []
    learned = learned_values(after, link.column)
    if any(step["op"] == "condition" for step in steps):
        # 名前が違う列は, 分けた後の値で別に用意した列
        if link.output != link.column:
            return [names, *([codes] if codes else [])], {}
        split = split_texts(names, codes, learned, answers_of(
            raw, steps, learned.kinds
        ))
        if split is None:
            return [], {}
        texts, unsure = original_texts(
            after, link.column, names, split, blank
        )
        return [texts], unsure

    # (1 と 1.0 のような, 数の書き方だけの違いも同じ答えとみなす)
    pool = list(dict.fromkeys(
        [*learned.kinds, *map(category_key, learned.compared)]
    ))
    numbers = [number_name(name) for name in names]
    owners: dict[int, list[str]] = {}
    for text, answer in zip(pool, answers_of(raw, steps, pool), strict=True):
        if answer is None:
            continue
        number = number_name(answer)
        places = [names.index(answer)] if answer in names else [
            index for index, one in enumerate(numbers)
            if number is not None and one == number
        ]
        if len(places) == 1:
            owners.setdefault(places[0], []).append(text)
    texts, unsure = original_texts(after, link.column, names, owners, blank)
    candidates = [names, *([codes] if codes else []), texts]

    return candidates, unsure


def check_numbers(
    after: ml_inference.Bundle, values: pd.Series, link: Link
) -> None:
    """
    前の段が予測した数を, 次の段が数として読めることを確かめる関数

    Parameters
    ----------
    after: ml_inference.Bundle
        次の段の推論パッケージ
    values: pd.Series
        前の段の予測
    link: Link
        段の呼び方と, つなぎの列

    Returns
    ----------
    None

    Raises
    ----------
    LinkError
        次の段がこの列を種類として学習していて, 予測した数がその種類に無い場合
    """
    if not pd.api.types.is_numeric_dtype(values):
        return
    learned = learned_values(after, link.column)
    words = [value for value in learned.compared if isinstance(value, str)]
    look = looked(
        after, link.column, values.dropna().drop_duplicates(), False
    )
    if words or (look is not None and not look.seen.all()):
        fields = {**link._asdict(), "learned": listed(learned.kinds or words)}
        raise LinkError(REFUSED.format(
            **fields, reason=NUMBER_REASON.format(**fields)
        ))


def linked_values(
    before: ml_inference.Bundle, after: ml_inference.Bundle,
    values: pd.Series, link: Link
) -> tuple[pd.Series, list[Optional[str]]]:
    """
    前の段の予測を, 次の段が学習した書き方と型にする関数

    元の値, 学習のときの番号, 次の段に残っている値の順に候補を作り, 次の段の
    前処理が学習のときと一番同じように読めるものを選ぶ. どれも同じなら元の値

    Parameters
    ----------
    before: ml_inference.Bundle
        前の段の推論パッケージ
    after: ml_inference.Bundle
        次の段の推論パッケージ
    values: pd.Series
        前の段の予測 (before が答える名前. 予測できなかった行は空)
    link: Link
        段の呼び方と, つなぎの列

    Returns
    ----------
    found: tuple[pd.Series, list[Optional[str]]]
        次の段に渡す値 (前の段が分類でなければ, 渡したもの) と, 行ごとの, 次の
        段で予測しない理由 (次の段が学習していない種類の行. 渡せる行は None)

    Raises
    ----------
    LinkError
        次の段が学習した書き方と型にできない場合
    """
    reasons: list[Optional[str]] = [None] * len(values)
    if (after.dataset is None or values.isna().all()
            or not reads_column(after, link.column)):
        return values, reasons
    if before.form != "class":
        check_numbers(after, values, link)
        return values, reasons
    names = list(class_words(before).values()) or list(before.classes)
    learned = learned_values(after, link.column)
    blank = bool(values.isna().any())
    candidates, unsure = candidate_texts(before, after, link, blank)
    looks = [look for texts in candidates if (
        look := best_look(after, link.column, texts, blank)
    ) is not None]
    look = max(looks, key=lambda item: item.score, default=None)

    # 渡せない理由
    place = {str(name): index for index, name in enumerate(before.classes)}
    rows = values.map(lambda value: place[str(value)], na_action="ignore")
    said = sorted(set(rows.dropna().astype(int)))
    lost = [] if look is None else [i for i in said if not look.seen[i]]
    either = [index for index in said if index in unsure]
    fields = {**link._asdict(), "learned": listed(learned.kinds)}
    reason = None
    if not candidates:
        reason = REWRITTEN_REASON
    elif look is None:
        reason = KIND_REASON
    elif either:
        reason = EITHER_REASON
        fields.update(lost=names[either[0]], owners=listed(unsure[either[0]]))
    elif lost and (
        learned.lagged or set(written_kinds(learned)) - look.met
    ):
        # (次の段の種類にも合わないものが残るなら, 書き方が違うかもしれない)
        reason = UNKNOWN_REASON
        fields.update(lost=listed(names[index] for index in lost))
    elif look.flat:
        reason = SAME_REASON
    if reason is not None or look is None:
        fields.update(answers=listed(names))
        raise LinkError(REFUSED.format(
            **fields, reason=f"{reason}{SAME_NEXT}".format(**fields)
        ))

    # 次の段が学習していない種類の行は, 空にして予測しない
    if lost:
        out = rows.isin(lost)
        found, _ = linked_values(before, after, values.mask(out), link)
        reasons = [
            UNSEEN_ROW.format(**fields, lost=names[int(row)]) if skip else None
            for row, skip in zip(rows, out, strict=True)
        ]
        return found, reasons
    found = look.values.reset_index(drop=True).reindex(
        rows.fillna(-1).astype(int)
    ).set_axis(values.index)

    return found, reasons
