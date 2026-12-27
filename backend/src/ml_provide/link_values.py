"""
段をつないだ推論で, 前の段の予測を, 次の段が学習した書き方と型にする部品

次の段は, つなぎの列に書いてある値で学習している. その列の型は推論パッケージ
に残らないので, 渡す値を次の段の前処理に通して, 学習のときと同じように読める
かを確かめる. 読めるなら前の段の答えをそのまま渡す. 合わないと分かったとき
だけ, ほかの型, 学習のときの番号, 次の段に残っている値を試す. どれも合わない
ときと, どちらの値で学習したかを見分けられないときは, 何も言わずに外れるので,
渡さずに理由と直し方を伝える
"""

from collections.abc import Iterable
from typing import Any, NamedTuple, Optional

import ml_inference
import numpy as np
import pandas as pd
from ml_eda import STEP_NAMES
from ml_eda.recipe import category_key
from ml_inference.class_labels import (
    compared_values,
    learned_labels,
    number_name,
    rewriting_steps,
    value_kind,
)

from ml_provide.briefs import short_text
from ml_provide.class_words import (
    CODES,
    NAMES,
    SHOWN_CLASSES,
    class_words,
    label_text,
    raw_of,
    read_words,
    rewrites_classes,
)
from ml_provide.link_looks import (
    CHOOSERS,
    Learned,
    Look,
    best_look,
    column_steps,
    fits,
    learned_values,
    looked,
    reads_column,
    value_forms,
    written_kinds,
)
from ml_provide.result_names import predicate_of

# 空かどうかを見る条件
BLANKS = ("notna", "isna")

# 条件で比べる値のどれとも違う値
OTHER = "ほかの値"

# 値を渡せないことと理由 (画面の文)
REFUSED = (
    "{before}の予測を、{after}の入力の列「{column}」に渡せません。{reason}"
)
NUMBER_REASON = (
    "{before}が予測した数は、{after}が学習した種類 ({learned}) のどれとも"
    "合いません。"
)
KIND_REASON = (
    "{before}の答えに、{after}の前処理をかけられません。{after}は、この列を数か"
    "真偽の値として学習したと考えられます。"
)
SPLIT_REASON = (
    "{before}は、「{column}」を条件で 2 つに分けて {answers} と答えます。"
    "{after}がこの列を、分ける前と後のどちらの値で学習したかを見分けられません。"
)
EITHER_REASON = (
    "{before}の答え「{lost}」が、{after}が別々の種類として学習した値 "
    "({owners}) のどれに当たるかを決められません。"
)
UNKNOWN_REASON = (
    "{before}の答え ({answers}) が、{after}が学習した値 ({learned}) のどれとも"
    "合いません。"
)
SAME_REASON = (
    "{before}のどの答えを渡しても、{after}の前処理の後の値が同じになります。"
    "{after}が条件で比べる値と、書き方が違うと考えられます。"
)

# 渡せるようにする方法 (画面の文. 理由の後に続ける)
WRITE_SAME = (
    "「{column}」の値の書き方を {before}の答え ({answers}) にそろえて "
    "{after}を学習し直すと、つなげます。"
)
WRITE_KINDS = (
    "「{column}」を {before}の答え ({answers}) で書いた表を使い、{after}での"
    "この列の前処理を「" + STEP_NAMES["one_hot"] + "」だけにして学習し直すと、"
    "つなげます。"
)
# (分けた後の答えに同じ条件をかけると, 列が全て同じ値になるか, 答えが入れ替わ
# る. どちらの値かは表を見れば分かるので, 使う人に選んでもらう)
SPLIT_WAYS = (
    "{after}を学習した表の「{column}」を見て、合う方で直してください。"
    "\n・分ける前の値なら、「{column}」の前処理を {before}と同じ{steps}だけに"
    "して学習し直すと、つなげます。作る列の名前は入れずに、「{column}」を書き"
    "換えてください。空の行を扱う手順は残せます。"
    "\n・分けた後の答え ({answers}) なら、列の名前を「{column}」以外に変えて"
    "学習し直し、問題の設定で {before}の予測を入れる列をその名前に変えると、"
    "つなげます。"
)
SPLIT_ASIDE = (
    "{before}の答え ({answers}) を「{column}」以外の名前の列に書いた表で "
    "{after}を学習し直し、問題の設定で {before}の予測を入れる列をその名前に"
    "変えると、つなげます。"
)
USE_NUMBERS = (
    "{after}を、この列を数のまま使う前処理で学習し直すと、つなげます。"
)

# 次の段で予測しない行の理由 (画面の文). 学習していない種類の行と, その種類を
# 過去の値として使う行と, 前の段が予測しなかった行の答えを過去の値として使う行
UNSEEN_ROW = (
    "{before}の予測「{lost}」は、{after}が学習した「{column}」の値 "
    "({learned}) に無いので、予測していません。"
)
UNSEEN_PAST = (
    "この行が使う過去の「{column}」に、{after}が学習していない値 ({lost}) が"
    "入るので、予測していません。"
)
DOUBTED_PAST = (
    "この行が使う過去の「{column}」に、{before}が予測しなかった行の答えが入るの"
    "で、予測していません。"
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


class Passed(NamedTuple):
    # 次の段に渡す値, 結果の表に出す前の段の答え (元の値. 番号で学習した次の段
    # なら番号), 行ごとの, 次の段で予測しない理由 (予測する行は None) と, 頼れ
    # ない値がほかの行の過去の値にも入るときの, その値だけを別の値に替えた並び
    # と, 過去の値に使う行の理由
    values: pd.Series
    answers: pd.Series
    reasons: list[Optional[str]]
    pasts: tuple[tuple[pd.Series, str], ...] = ()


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
    # (条件の数や真偽とは, 文字のままでは比べられない)
    text, *forms = value_forms(texts, False)
    answers: list[Optional[str]] = [None] * len(texts)
    for form in [*forms, text]:
        answers = list(learned_labels(before, form, steps))
        if any(answer is not None for answer in answers):
            break

    return answers


def split_texts(
    names: list[str], codes: list[str], kinds: set[str],
    owners: dict[int, list[str]]
) -> Optional[dict[int, list[str]]]:
    """
    前の段が目的の列を条件で 2 つに分けているときに, 次の段に残った種類の一覧
    から, 答えごとの, 次の段が学習した値を決める関数

    次の段は, 前の段が分ける前の値で学習していることも, 分けた後の答えか, その
    番号で学習していることもある. 分けた後の「1」と元の値の「1」は別のものなの
    で, どちらにも読めて渡す値が変わるときは決めない

    Parameters
    ----------
    names: list[str]
        前の段の答え
    codes: list[str]
        前の段の答えの番号 (番号に変えて学習していなければ空)
    kinds: set[str]
        次の段が学習した種類
    owners: dict[int, list[str]]
        答えの位置から, その答えになる値のうち, 次の段が読めるものの並び

    Returns
    ----------
    found: Optional[dict[int, list[str]]]
        答えの位置から, 当てはまる値の並び (決まらなければ None)
    """
    split = next((texts for texts in (names, codes)
                  if kinds and texts and kinds <= set(texts)), None)
    if all(owners.values()):
        if split and any(
            split[index] not in texts for index, texts in owners.items()
        ):
            return None
        return owners
    if split is None:
        return None

    return {index: [text] for index, text in enumerate(split)}


def original_texts(
    after: ml_inference.Bundle, column: str, names: list[str],
    owners: dict[int, list[str]], blank: bool, split: bool = False
) -> tuple[Optional[Look], dict[int, list[str]]]:
    """
    前の段の答えごとに, 次の段が学習した値を 1 つ選んで読ませる関数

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
    split: bool = False
        前の段が値を条件で 2 つに分けているか (答えの「1」が, 元の値の「1」と
        は限らない)

    Returns
    ----------
    found: tuple[Optional[Look], dict[int, list[str]]]
        選んだ値の読まれ方と, 読まれ方の違う値が 2 つ以上当てはまる答えの位置
        から, 当てはまる値の並び
    """
    pool = list(dict.fromkeys(
        text for texts in owners.values() for text in texts
    ))
    look = best_look(after, column, pool, blank) if pool else None
    if look is None:
        return None, {}
    chosen = list(names)
    unsure = {}
    for index, texts in owners.items():
        places = [pool.index(text) for text in texts]
        # (一覧に残らなかった値よりも, 残っている値)
        best = [place for place in places if look.seen[place]] or places
        if not split and names[index] in texts:
            continue
        chosen[index] = names[index] if names[index] in texts else (
            pool[best[0]]
        )
        if len(look.inputs.iloc[best].drop_duplicates()) > 1:
            unsure[index] = [pool[place] for place in best]

    return best_look(after, column, chosen, blank), unsure


def original_owners(
    raw: ml_inference.Bundle, steps: list[dict[str, Any]], names: list[str],
    learned: Learned
) -> dict[int, list[str]]:
    """
    前の段が目的の列の書き方をそろえているときに, 答えごとの, 次の段が学習した
    値を返す関数

    Parameters
    ----------
    raw: ml_inference.Bundle
        前の段の推論パッケージ
    steps: list[dict[str, Any]]
        前の段が目的の列を書き換える手順
    names: list[str]
        前の段の答え
    learned: Learned
        次の段に残っている値

    Returns
    ----------
    owners: dict[int, list[str]]
        答えの位置から, 当てはまる値の並び (無い答えは入らない)
    """
    # (次の段も書き方をそろえていれば, 一覧の種類は表に書いてある値ではない)
    pool = list(dict.fromkeys([
        *([] if learned.changed else learned.kinds),
        *map(category_key, learned.compared)
    ]))
    # (1 と 1.0 のような, 数の書き方だけの違いも同じ答えとみなす)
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

    return owners


def usual_way(
    after: ml_inference.Bundle, column: str, names: list[str],
    codes: list[str]
) -> str:
    """
    次の段が, 元の値と学習のときの番号のどちらで学習したとみなすかを返す関数

    次の段の前処理に残った値で決める. 決められなければ, 学習のデータの列に
    ふつう入っている元の値とみなす. 元の値が文字なのに, 次の段がその列を数と
    して使っているときだけ, 番号とみなす

    Parameters
    ----------
    after: ml_inference.Bundle
        次の段の推論パッケージ
    column: str
        つなぎの列
    names: list[str]
        前の段の答え
    codes: list[str]
        答えの番号 (番号に変えて学習していなければ空)

    Returns
    ----------
    way: str
        NAMES か CODES
    """
    if not codes:
        return NAMES
    # 列を最初に使う手順に残っている値
    values: list[Any] = []
    for spec in after.dataset.recipe.get("steps") or []:
        kept = (spec.get("state") or {}).get("categories") or {}
        if column in kept:
            values = kept[column]
        elif spec["op"] == "condition" and spec.get("column") == column:
            values = compared_values(spec)
        if values:
            break
    learned = [label_text(value) for value in values]
    way = read_words(learned, {
        NAMES: {label_text(name): name for name in names},
        CODES: {label_text(code): name
                for code, name in zip(codes, names, strict=True)},
    })
    if way is None:
        number = value_kind(learned) == "number"
        way = CODES if number and value_kind(names) != "number" else NAMES

    return way


def probe_texts(
    steps: list[dict[str, Any]], after: ml_inference.Bundle, column: str
) -> list[str]:
    """
    前の段が 2 つに分けた値を, 次の段が同じように読むかを確かめるための, 分け
    る前の値の見本を返す関数

    Parameters
    ----------
    steps: list[dict[str, Any]]
        前の段が目的の列を書き換える手順
    after: ml_inference.Bundle
        次の段の推論パッケージ
    column: str
        つなぎの列

    Returns
    ----------
    texts: list[str]
        2 つの段の条件で比べる値, その間と外の値 (文字の条件なら, 書き方だけが
        違う値と, どれとも違う値). 前の段の条件と型の違う値は入らない
    """
    first, *bounds = [
        value for spec in [*steps, *(
            used.spec for used in column_steps(after, column) if used.plain
        )] if spec["op"] in CHOOSERS for value in compared_values(spec)
    ] or [None]
    if first is None:
        return []
    if isinstance(first, bool):
        return ["False", "True"]
    text = isinstance(first, str)
    bounds = [first, *(
        value for value in bounds
        if isinstance(value, str) == text and not isinstance(value, bool)
    )]
    if text:
        words = [str(value) for value in bounds]
        others = [text for word in words for text in (
            word.lower(), word.upper(), word.title(), f" {word} "
        )]
        return list(dict.fromkeys([*words, *others, OTHER]))
    points = sorted({float(value) for value in bounds})
    far = 1000 * (max(abs(points[0]), abs(points[-1])) + 1)
    # (渡すのは答えごとの初めの値なので, 比べる値に近いものから並べる)
    numbers = [
        *points, points[0] - 1, points[-1] + 1,
        *((low + high) / 2 for low, high in zip(
            points, points[1:], strict=False
        )),
        points[0] - 0.5, points[-1] + 0.5, points[0] - far, points[-1] + far,
    ]
    texts = list(dict.fromkeys(map(category_key, numbers)))

    return texts


def split_look(
    before: ml_inference.Bundle, after: ml_inference.Bundle, link: Link,
    learned: Learned, blank: bool, said: list[int]
) -> Look:
    """
    前の段が目的の列を条件で 2 つに分けているときに, 次の段に渡す値を決める
    関数

    次の段は, 分ける前の値で学習していることも, 分けた後の答えで学習している
    こともある. 推論パッケージに残った手がかりで, どちらか 1 つに決まるときだけ
    渡す

    Parameters
    ----------
    before: ml_inference.Bundle
        前の段の推論パッケージ
    after: ml_inference.Bundle
        次の段の推論パッケージ
    link: Link
        段の呼び方と, つなぎの列
    learned: Learned
        次の段に残っている値
    blank: bool
        空の行もあるか
    said: list[int]
        前の段が予測した答えの位置

    Returns
    ----------
    look: Look
        渡す値と, その読まれ方

    Raises
    ----------
    LinkError
        どちらの値で学習したかを見分けられない場合
    """
    raw = raw_of(before)
    steps = rewriting_steps(raw)
    words = class_words(before)
    names = list(words.values()) or list(before.classes)
    codes = list(words)
    fields = {"answers": listed(names), "steps": steps_text(steps)}
    rule = next(step for step in steps if step["op"] == "condition")
    way = SPLIT_WAYS
    if rule.get("compare") in BLANKS:
        # (空かどうかで分けた答えは, 次の段の条件では作り直せない)
        way = SPLIT_ASIDE

    # 分ける前の値の見本を, 答えごとに分ける (真偽の値は, 見本が全て)
    probes = probe_texts(steps, after, link.column)
    if value_kind(probes) != "bool":
        probes = list(dict.fromkeys([*learned.kinds, *probes]))
    owners: dict[int, list[str]] = {index: [] for index in range(len(names))}
    for text, answer in zip(probes, answers_of(raw, steps, probes),
                            strict=True):
        if answer in names:
            owners[names.index(answer)].append(text)

    # 種類の一覧が残っていれば, 一覧の値がどちらの値かで決める
    if learned.kinds:
        tried = best_look(after, link.column, probes, blank)
        known = {text for text, seen in zip(
            probes, tried.seen if tried else [], strict=False
        ) if seen}
        found = split_texts(names, codes, set(written_kinds(learned)), {
            index: [text for text in texts if text in known]
            for index, texts in owners.items()
        })
        if found is None:
            raise refused(link, SPLIT_REASON, way, **fields)
        look, unsure = original_texts(
            after, link.column, names, found, blank, True
        )
        if look is None:
            raise refused(link, SPLIT_REASON, way, **fields)
        for index in said:
            if index in unsure:
                # (見本の値は表に無いかもしれないので, 文には出さない)
                shown = [text for text in unsure[index]
                         if text in written_kinds(learned)]
                raise refused(
                    link, EITHER_REASON if len(shown) > 1 else SPLIT_REASON,
                    way, **fields, lost=names[index], owners=listed(shown)
                )
        return look

    # 分ける前のどの値を渡しても読まれ方が同じなら, 見本の値を渡せる
    coded = usual_way(after, link.column, names, codes) == CODES
    usual = codes if coded else names
    plain = best_look(after, link.column, usual, blank, coded=coded)
    if all(owners.values()):
        look, unsure = original_texts(
            after, link.column, names, owners, blank, True
        )
        # (前の段の条件の値を次の段の前処理にかけられないか, 文字で付けた答えの
        # 名前が次の段の条件にあれば, 分けた後の答えで学習している)
        bounds = list(map(category_key, compared_values(rule)))
        if plain is not None and (
            best_look(after, link.column, bounds, False) is None
            or value_kind(usual) == "text" and plain.hits.any()
        ):
            return plain
        if look is not None and not unsure:
            if plain is not None and plain.inputs.equals(look.inputs):
                return plain
            # (分けた後の答えでも読めるなら, どちらで学習したか分からない.
            # ただし, 同じ条件で分ける段は, 分ける前の値で学習している)
            rules = [rule_key(used.spec)
                     for used in column_steps(after, link.column)
                     if used.plain and used.spec["op"] in CHOOSERS]
            if plain is None or plain.flat or rule_key(rule) in rules:
                return look
    if plain is None:
        raise refused(link, SPLIT_REASON, way, **fields)

    # 次の段が覚えた値の広がりが, 分けた後の 2 つの答えのものなら渡せる (分ける
    # 前の値も同じ 2 つで, 向きが逆かもしれないときを除く)
    origins = answers_of(raw, steps, usual)
    turned = set(origins) == set(names) and origins != names
    # (0 から 1 の割合を 0.5 で分けたときも, 最小と最大は 0 と 1 になる)
    parted = "standardize" not in [
        used.spec["op"] for used in column_steps(after, link.column)
    ] and any(isinstance(value, float) and 0 < value < 1
              for value in compared_values(rule))
    if plain.paired and not turned and not parted:
        return plain
    raise refused(link, SPLIT_REASON, way, **fields)


def rule_key(spec: dict[str, Any]) -> tuple[str, tuple[str, ...]]:
    """
    条件の手順が, 同じ条件なら同じになる鍵を返す関数

    Parameters
    ----------
    spec: dict[str, Any]
        手順 (CHOOSERS のどれか)

    Returns
    ----------
    key: tuple[str, tuple[str, ...]]
        比べ方と, 比べる値
    """
    key = (str(spec.get("compare", "==")),
           tuple(map(category_key, compared_values(spec))))

    return key


def steps_text(steps: list[dict[str, Any]]) -> str:
    """
    目的の列を書き換える手順を, 文に出す形にする関数

    Parameters
    ----------
    steps: list[dict[str, Any]]
        かける順の手順

    Returns
    ----------
    text: str
        画面と同じ手順の名前 (例: 「条件で列を作る」 (1 以上) )
    """
    texts = []
    for spec in steps:
        rule = predicate_of(
            spec.get("compare", "=="), spec.get("value")
        ) if spec["op"] == "condition" else None
        name = STEP_NAMES.get(spec["op"], spec["op"])
        texts.append(f"「{name}」" + (f" ({rule[0]}) " if rule else ""))

    return "と".join(texts)


def refused(link: Link, reason: str, way: str, **fields: str) -> LinkError:
    """
    渡せない理由と, 渡せるようにする方法の例外を作る関数

    Parameters
    ----------
    link: Link
        段の呼び方と, つなぎの列
    reason: str
        理由の文の型
    way: str
        直し方の文の型
    fields: str
        文に入れる言葉

    Returns
    ----------
    error: LinkError
        例外
    """
    words = {**link._asdict(), **fields}
    error = LinkError(REFUSED.format(
        **{**words, "reason": f"{reason}{way}".format(**words)}
    ))

    return error


def class_look(
    before: ml_inference.Bundle, after: ml_inference.Bundle, link: Link,
    learned: Learned, blank: bool, said: list[int]
) -> Look:
    """
    前の段のクラスごとに, 次の段に渡す値を決める関数

    Parameters
    ----------
    before: ml_inference.Bundle
        前の段の推論パッケージ
    after: ml_inference.Bundle
        次の段の推論パッケージ
    link: Link
        段の呼び方と, つなぎの列
    learned: Learned
        次の段に残っている値
    blank: bool
        空の行もあるか
    said: list[int]
        前の段が予測した答えの位置

    Returns
    ----------
    look: Look
        渡す値と, その読まれ方

    Raises
    ----------
    LinkError
        次の段が学習した書き方と型にできない場合
    """
    raw = raw_of(before)
    words = class_words(before)
    texts = {
        NAMES: list(words.values()) or list(before.classes),
        CODES: list(words)
    }
    names = texts[NAMES]
    steps = rewriting_steps(raw) if rewrites_classes(raw) else []
    split = any(step["op"] == "condition" for step in steps)
    # (名前が違う列は, 分けた後の値で別に用意した列)
    if split and link.output == link.column:
        return split_look(before, after, link, learned, blank, said)

    # 決めた渡し方で合うなら, それを渡す. 次の段に残っている元の値 (前の段が
    # 書き方をそろえる前の値など) のほうが多く当たるときは, 合っていない
    way = usual_way(after, link.column, names, texts[CODES])
    look = best_look(after, link.column, texts[way], blank, way == CODES)
    written, unsure = original_texts(
        after, link.column, names,
        {} if split else original_owners(raw, steps, names, learned), blank
    )
    if look is not None and fits(look) and (
        written is None or (written.listed.sum(), written.hits.sum()) <= (
            look.listed.sum(), look.hits.sum()
        )
    ):
        return look

    # 合わないときだけ, 種類の一覧にある答えの多い書き方 (同じなら, 値の違いが
    # 残るもの, 条件で比べる値に合うものの順. 番号は, 条件の値と同じでも偶然の
    # ことがあるので数えない)
    rest = texts[NAMES if way == CODES else CODES]
    other = best_look(
        after, link.column, rest, blank, way != CODES
    ) if rest else None
    # (番号の列に文字と比べる条件をかけていれば, 文字のままの番号でしか通らない)
    spare = best_look(
        after, link.column, texts[CODES], blank
    ) if texts[CODES] else None
    coded = [spare, look if way == CODES else other]
    ranked = [(one, (
        int(one.listed.sum()), not one.flat,
        0 if any(one is code for code in coded) else int(one.hits.sum())
    )) for one in (look, other, written, spare) if one is not None]
    best, _ = max(ranked, key=lambda pair: pair[1], default=(None, None))
    fields = {"answers": listed(names), "learned": listed(learned.kinds)}
    if best is None:
        raise refused(link, KIND_REASON, WRITE_KINDS, **fields)
    for index in said:
        if index in unsure and best is not look:
            raise refused(link, EITHER_REASON, WRITE_SAME, **fields,
                          lost=names[index], owners=listed(unsure[index]))
    if written_kinds(learned) and not best.listed.any():
        raise refused(link, UNKNOWN_REASON, WRITE_SAME, **fields)
    # (数の条件は, どの答えも同じ側に入ることがある. 文字の条件に 1 つも合わ
    # ないときと, 文字の答えを番号にしたときは, 書き方の違いを疑う)
    number = any(best is code for code in coded)
    kinds = names if number else map(label_text, learned.compared)
    if best.flat and not best.listed.any() and (
        value_kind(list(kinds)) == "text"
    ):
        raise refused(link, SAME_REASON, WRITE_KINDS, **fields)

    return best


def linked_values(
    before: ml_inference.Bundle, after: ml_inference.Bundle,
    values: pd.Series, link: Link, doubted: Optional[pd.Series] = None
) -> Passed:
    """
    前の段の予測を, 次の段が学習した書き方と型にする関数

    前の段の答えをそのまま渡しても次の段が学習のときと同じように読めるなら,
    そのまま渡す. 合わないと分かったときだけ, ほかの型や書き方を使う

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
    doubted: Optional[pd.Series] = None
        行ごとの, 前の段が答えを出しても予測しないことにした行か (None なら
        どの行も予測している)

    Returns
    ----------
    found: Passed
        次の段に渡す値と, 次の段で予測しない行の理由

    Raises
    ----------
    LinkError
        次の段が学習した書き方と型にできない場合
    """
    same = Passed(values, values, [None] * len(values))
    if (after.dataset is None or values.isna().all()
            or not reads_column(after, link.column)):
        return same
    learned = learned_values(after, link.column)
    if doubted is None or not learned.lagged:
        doubted = pd.Series(False, index=values.index)
    past = DOUBTED_PAST.format(**link._asdict())
    look: Optional[Look] = None
    if before.form == "class":
        place = {str(name): index for index, name in enumerate(before.classes)}
        rows = values.map(lambda value: place[str(value)], na_action="ignore")
        said = sorted(set(rows.dropna().astype(int)))
        look = class_look(
            before, after, link, learned, bool(values.isna().any()), said
        )
        words = class_words(before)
        texts = list(words.values()) or list(before.classes)
        # (分ける前の値の見本などを渡しても, 結果の表には出さない)
        coded = [*map(category_key, look.values)] == list(words)
        same = same._replace(answers=pick(
            pd.Series(list(words) if coded else texts, dtype=object), rows
        ))
    elif pd.api.types.is_numeric_dtype(values):
        # 数の予測は, 種類として学習した次の段だけ, 学習した数かを確かめる
        numbers = values.dropna().drop_duplicates()
        rows = values.map({
            number: index for index, number in enumerate(numbers)
        })
        said = list(range(len(numbers)))
        look = looked(after, link.column, numbers, False)
        texts = [short_text(float(number)) for number in numbers]
        named = [one for one in learned.compared if isinstance(one, str)]
        if named or look is not None and not (
            look.listed.any() or look.seen.all()
        ):
            raise refused(link, NUMBER_REASON, USE_NUMBERS, learned=listed(
                written_kinds(learned) or named
            ))
        if look is None or look.seen.all():
            return same._replace(
                pasts=((values.where(~doubted, values + 1), past), )
            ) if doubted.any() else same
    if look is None:
        return same

    # 次の段が学習していない種類の行も, 値は渡す (空にすると, 空のある行を除く
    # 段などで, ほかの行の答えが変わる)
    lost = [index for index in said if not look.seen[index]]
    fields = {**link._asdict(), "learned": listed(written_kinds(learned))}
    found = same._replace(values=pick(look.values, rows), reasons=[
        UNSEEN_ROW.format(**fields, lost=texts[int(row)]) if skip else None
        for row, skip in zip(rows, rows.isin(lost), strict=True)
    ])
    if not learned.lagged:
        return found

    # 頼れない値を, 別の種類 (あれば, 次の段が学習したもの) に替えた並び
    first, *rest = np.argsort(~look.seen, kind="stable")
    other = rows.where(rows.isna(), first).mask(
        rows == first, rest[0] if rest else first
    )
    unseen = UNSEEN_PAST.format(
        **fields, lost=listed(texts[index] for index in lost)
    )
    pasts = tuple(
        (pick(look.values, rows.where(~marked, other)), reason)
        for marked, reason in ((rows.isin(lost), unseen), (doubted, past))
        if marked.any()
    )

    return found._replace(pasts=pasts)


def pick(choices: pd.Series, rows: pd.Series) -> pd.Series:
    """
    行ごとの位置の値を並べる関数

    Parameters
    ----------
    choices: pd.Series
        値の並び
    rows: pd.Series
        行ごとの, 値の位置 (空の行は空)

    Returns
    ----------
    values: pd.Series
        行の並びの値 (型は, 空の行が無ければ choices と同じ)
    """
    values = choices.reset_index(drop=True).reindex(
        rows.fillna(-1).astype(int)
    ).set_axis(rows.index)

    return values


def uses_past(
    after: ml_inference.Bundle, table: pd.DataFrame, column: str,
    passed: Passed
) -> list[Optional[str]]:
    """
    頼れない値 (次の段が学習していない種類と, 前の段が予測しなかった行の答え)
    を過去の値として使う行と, 予測しない理由を返す関数

    その値だけを別の値に替えて前処理をかけ, 入力の値が変わる行を探す

    Parameters
    ----------
    after: ml_inference.Bundle
        次の段の推論パッケージ
    table: pd.DataFrame
        次の段に渡す表
    column: str
        つなぎの列
    passed: Passed
        つなぎの列に渡す値

    Returns
    ----------
    reasons: list[Optional[str]]
        行ごとの, 予測しない理由 (使わない行は None)
    """
    reasons: list[Optional[str]] = [None] * len(table)
    dataset: Any = after.dataset
    for values, reason in passed.pasts:
        try:
            one = dataset.transform(table)
            other = dataset.transform(
                table.assign(**{column: values.to_numpy()})
            )
        except (TypeError, ValueError):
            # (推論も同じ理由で止まり, そこで伝える)
            break
        # (表を整える手順は行の数を変えるので, 行ごとには比べられない)
        if len(one) != len(table) or len(other) != len(table):
            break
        same = one.eq(other) | (one.isna() & other.isna())
        used = ~same.to_numpy(dtype=bool).all(axis=1)
        reasons = [had or (reason if use else None)
                   for had, use in zip(reasons, used, strict=True)]

    return reasons
