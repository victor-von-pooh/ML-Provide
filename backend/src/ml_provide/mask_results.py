"""
画像を塗り分けるモデルを測るときの, 領域のフォルダとクラスの扱い

IoU は, 選んだ 1 つのクラスの画素を数える. モデルの答えのクラスに無い値が正解
の領域にあると, ML-Inference はその画素を数えない. 答えのクラスが違う 2 つの
モデルでは数える画素が違うことがあり, そのまま比べると片方だけに有利になる.
結果にモデルの答えのクラスを残し, 比べる前に確かめる
"""

from pathlib import Path
from typing import Any, Optional

import ml_inference
from ml_inference.mask_pairs import (
    GROUP,
    mask_names,
    mask_value,
    pair_folders,
    pair_options,
)
from ml_inference.pair_sides import is_grouped

# 結果に残す, 答えのクラス (subject の中) と, 数えなかった値ごとの画像の数
CLASSES = "mask_classes"
UNKNOWN = "unknown_values"

# 測れない理由と, 比べられない理由 (画面の文)
NO_CURRENT = "画像を塗り分けるモデルでは、今のやり方をまだ測れません。"
NO_SIMPLE = "画像を塗り分けるモデルでは、簡単なやり方をまだ測れません。"
NO_CLASS = (
    "比べる相手のモデルは{name}を塗り分けないので、比べられません。相手が塗り"
    "分けるのは{choices}です。"
)
NO_GROUPS = (
    "まとまり（同じ人の画像など）ごとに分けて学習したモデルなので、評価のデータ"
    "にも、画像の名前からまとまりへの対応 (options の groups) が必要です。"
)
OTHER_CLASS = (
    "違うクラスを測った結果なので、比べられません。同じクラスで測り直してくだ"
    "さい。"
)
MOVED_CLASS = (
    "領域の値 {value} が、片方のモデルでは「{one}」、もう片方のモデルでは"
    "「{two}」なので、比べられません。領域の値の付け方をそろえて学習し直すと、"
    "比べられます。"
)
UNEVEN = (
    "正解の領域に{names}がありますが、{model}はこのクラスを学習していないので、"
    "その画素を数えていません。もう片方のモデルは数えているので、比べると片方"
    "だけに有利になります。同じクラスを学習したモデルどうしなら比べられます。"
)
RENAMED = (
    "領域の値 {value} の名前が、2 つのモデルで違います（「{one}」と「{two}」）。"
    "同じものの名前を付け直したとみなして比べました。違うものなら、この差は使え"
    "ません。"
)
UNCOUNTED = (
    "正解の領域に、このモデルが学習していない値があります（{counts}）。その"
    "画素は数えていません。"
)


def is_mask(bundle: ml_inference.Bundle) -> bool:
    """
    画像と領域の組で測る推論パッケージかを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    mask: bool
        画像を塗り分けるモデルか
    """
    mask: bool = bundle.from_items and bundle.form == "mask"

    return mask


def folders_beside(
    bundle: ml_inference.Bundle, source: Path,
    options: Optional[dict[str, Any]]
) -> tuple[Path, ...]:
    """
    測るときに読むフォルダのうち, 渡された場所の外にあるものを返す関数

    領域のフォルダは, 読み込みの設定で別の場所を渡せる. 画像のフォルダだけを
    渡されると, その隣の masks も読む. 渡された場所の中だけを見ていると, 領域
    を直しても気付けない

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    source: Path
        評価のデータの場所
    options: Optional[dict[str, Any]]
        読み込みの設定

    Returns
    ----------
    folders: tuple[Path, ...]
        フォルダ (リンクは, 指している先). 画像を塗り分けるモデルでないか,
        全て中にあれば空

    Raises
    ----------
    ValueError
        画像と領域のフォルダが決まらない場合
    """
    if not is_mask(bundle) or not source.is_dir():
        return ()
    found = pair_folders(source, pair_options(options))
    places = [folder.resolve() for folder in found]
    root = source.resolve()
    folders = tuple(
        place for place in places if not place.is_relative_to(root)
    )

    return folders


def mask_groups(
    bundle: ml_inference.Bundle, options: Optional[dict[str, Any]]
) -> Optional[str]:
    """
    画像のまとまりの列の名前を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        画像を塗り分ける推論パッケージ
    options: Optional[dict[str, Any]]
        読み込みの設定

    Returns
    ----------
    column: Optional[str]
        設定の groups から作る列の名前 (groups が無ければ None)

    Raises
    ----------
    ValueError
        まとまりごとに分けて学習したのに, groups が無い場合
    """
    if (options or {}).get("groups"):
        column: str = GROUP
        return column
    # (同じ人の画像を別々に数えると, 信頼区間が狭くなりすぎる)
    if is_grouped(bundle):
        raise ValueError(NO_GROUPS)

    return None


def mask_classes(bundle: ml_inference.Bundle) -> dict[str, str]:
    """
    モデルが答えるクラスの, 領域の値から名前への辞書を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        画像を塗り分ける推論パッケージ

    Returns
    ----------
    classes: dict[str, str]
        背景 (値 0) も入れた全てのクラス. JSON に残すので, 値は文字にする
    """
    labels = bundle.output_info.get("classes") or bundle.mask_values
    classes = {
        str(value): str(label)
        for value, label in zip(bundle.mask_values, labels, strict=True)
    }

    return classes


def class_text(value: str, name: str) -> str:
    """
    クラスを画面の文に書く形にする関数

    Parameters
    ----------
    value: str
        領域の値
    name: str
        名前

    Returns
    ----------
    text: str
        「名前」（領域の値 1）の形. 名前を付けていなければ「領域の値 1」
    """
    text = f"領域の値 {value}"
    if name != value:
        text = f"「{name}」（{text}）"

    return text


def chosen_value(bundle: ml_inference.Bundle, positive: Any) -> str:
    """
    IoU を測るクラスの, 領域の値を返す関数

    名前と値のどちらで選んでも同じ測り方の結果になるように, 値にそろえる

    Parameters
    ----------
    bundle: ml_inference.Bundle
        画像を塗り分ける推論パッケージ
    positive: Any
        クラスの名前か領域の値 (背景のほかのクラスが 1 つなら省ける)

    Returns
    ----------
    value: str
        領域の値

    Raises
    ----------
    ValueError
        クラスを選んでいないか, 選べないクラスの場合
    """
    value = str(mask_value(bundle, positive))

    return value


def class_word(
    bundle: ml_inference.Bundle, positive: Optional[str]
) -> Optional[str]:
    """
    測るクラスを, ML-Inference に渡す言葉にする関数

    ML-Inference は値より先に名前を見るので, 「2」という名前のクラスがあると,
    2 を渡しても領域の値が 2 のクラスにならない

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    positive: Optional[str]
        測るクラス (画像を塗り分けるモデルでは chosen_value の値)

    Returns
    ----------
    word: Optional[str]
        領域の値か, クラスの名前 (画像を塗り分けるモデルでなければそのまま)
    """
    if not is_mask(bundle) or positive is None:
        return positive
    names = mask_names(bundle)
    word = names[int(positive)] if positive in names.values() else positive

    return word


def rival_positive(
    bundle: ml_inference.Bundle, rival: ml_inference.Bundle,
    positive: Optional[str]
) -> Optional[str]:
    """
    比べる相手のモデルで, 同じクラスを選ぶ言葉を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    rival: ml_inference.Bundle
        比べる相手
    positive: Optional[str]
        測るクラス (画像を塗り分けるモデルでは chosen_value の値)

    Returns
    ----------
    word: Optional[str]
        領域の値か, 相手のクラスの名前 (どちらかが画像を塗り分けるモデルで
        なければ, positive のまま)

    Raises
    ----------
    ValueError
        相手がそのクラスを答えない場合
    """
    if not (is_mask(bundle) and is_mask(rival)) or positive is None:
        return positive
    names = mask_names(rival)
    if int(positive) not in names:
        raise ValueError(NO_CLASS.format(
            name=class_text(positive, mask_names(bundle)[int(positive)]),
            choices="、".join(
                class_text(str(key), name) for key, name in names.items()
            )
        ))

    return class_word(rival, positive)


def mask_mismatch(
    first: dict[str, Any], second: dict[str, Any]
) -> Optional[str]:
    """
    画像を塗り分ける 2 つのモデルの結果を比べられない理由を返す関数

    Parameters
    ----------
    first: dict[str, Any]
        測った結果
    second: dict[str, Any]
        比べる測った結果

    Returns
    ----------
    reason: Optional[str]
        理由の文. 比べられるか, 画像を塗り分けるモデルの結果でなければ None
    """
    subjects = [first["subject"], second["subject"]]
    tables = [subject.get(CLASSES) for subject in subjects]
    if None in tables:
        return None
    value, other = (subject["reading"]["positive"] for subject in subjects)
    if value != other:
        return OTHER_CLASS

    # 同じ値が別のクラスを指すか (名前を付け直しただけなら, 相手の別の値に
    # 同じ名前は無い)
    names = [table[value] for table in tables]
    if names[0] != names[1] and any(
        name in table.values() for name, table in zip(
            names, reversed(tables), strict=True
        )
    ):
        return MOVED_CLASS.format(value=value, one=names[0], two=names[1])

    # 片方だけが数えなかった画素があるか
    for result, table in zip((first, second), reversed(tables), strict=True):
        left = [key for key in result[UNKNOWN] if key in table]
        if left:
            name = result["subject"].get("name")
            return UNEVEN.format(
                names="、".join(class_text(key, table[key]) for key in left),
                model=f"「{name}」" if name else "片方のモデル"
            )

    return None


def renamed_notes(
    first: dict[str, Any], second: dict[str, Any]
) -> list[str]:
    """
    測ったクラスの名前が 2 つのモデルで違うことを知らせる文を返す関数

    Parameters
    ----------
    first: dict[str, Any]
        測った結果
    second: dict[str, Any]
        比べる測った結果 (mask_mismatch の無いもの)

    Returns
    ----------
    notes: list[str]
        知らせる文 (同じ名前か, 片方に名前を付けていなければ空)
    """
    subjects = [first["subject"], second["subject"]]
    if any(subject.get(CLASSES) is None for subject in subjects):
        return []
    value = subjects[0]["reading"]["positive"]
    one, two = (subject[CLASSES][value] for subject in subjects)
    if one == two or value in (one, two):
        return []

    return [RENAMED.format(value=value, one=one, two=two)]


def uncounted_notes(content: dict[str, Any]) -> list[str]:
    """
    モデルが学習していない値の画素を, 数えなかったことを知らせる文を返す関数

    Parameters
    ----------
    content: dict[str, Any]
        測った結果

    Returns
    ----------
    notes: list[str]
        知らせる文 (数えなかった画素が無ければ空)
    """
    counts = "、".join(
        f"値 {value} が画像 {count:,} 件"
        for value, count in (content.get(UNKNOWN) or {}).items()
    )
    notes = [UNCOUNTED.format(counts=counts)] if counts else []

    return notes
