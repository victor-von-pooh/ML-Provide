"""
分類の予測を, データに書いてある値で返す部品

クラスを番号に変えて学習した推論パッケージ (label_encode) は, 番号で答える.
そのまま返すと, 元の値で書いた正解の列と 1 件も合わず, 良いモデルでも当てに
ならないという結論になる. 推論パッケージを元の値で答えるものに置き換え
(worded), 予測, 確率の列, 件数, 行動, 答え合わせを 1 か所でそろえる
"""

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, fields
from typing import Any, NamedTuple, Optional

import ml_inference
import pandas as pd
from ml_inference.bundle import Bundle
from ml_inference.class_labels import (
    class_names,
    compared_values,
    label_steps,
    learned_labels,
    number_name,
    value_kind,
)
from ml_inference.evaluation import zero_led

# 整数の値を小数で書いた文字 (文字で読んだ表の 1.0 など)
WHOLE_TEXT = re.compile(r"-?[0-9]+\.0+")

# result.yaml に残す, クラスの番号から元の値への対応 (元の値で答えた結果だけ
# が持つ. 前に保存した結果と, 番号の表で推論した結果は番号のまま), 正解の列を
# 番号として読んだときの同じ対応 (前に保存した結果には無い), 正解の列を読めな
# かった理由
CLASS_WORDS = "class_words"
TRUTH_CODES = "truth_codes"
TRUTH_UNREAD = "truth_unread"

# 正解の列の読み方 (元の値, 学習のときの番号, クラスへ直す前の値, 0 で始まる
# 元の値を数として読んだもの)
NAMES = "names"
CODES = "codes"
BEFORE = "before"
NUMBERS = "numbers"

# label_encode が, 学習のデータに無かった値と空の値に付ける番号
UNKNOWN_CODE = "-1"

# 文に出す値の数の上限
SHOWN_VALUES = 3
SHOWN_CLASSES = 5

# 正解の列を読めない理由と, 比べられるようにする方法 (画面の文)
BEFORE_REASON = (
    "正解の列「{target}」に、学習のときにクラスへ直す前の値 ({values}) が"
    "入っているので、正解と比べていません。"
)
UNKNOWN_REASON = (
    "正解の列「{target}」の値 ({values}) が、学習のときのクラスのどれとも"
    "合わないので、正解と比べていません。"
)
NAMES_NEXT = (
    "正解の列を学習のときのクラスの名前 ({classes}) で書いた表を渡すと、"
    "比べられます。"
)
STRAY_REASON = (
    "正解の列「{target}」に、学習のときのクラスの名前でも番号でもない値 "
    "({values}) が入っているので、正解と比べていません。"
)
NUMBERS_REASON = (
    "正解の列「{target}」の値 ({values}) は、0 で始まるクラス ({classes}) が数"
    "として読まれたものに見えるので、正解と比べていません。"
)
NUMBERS_NEXT = (
    "正解の列を文字のまま持つ Parquet の表を渡すか、クラスの名前を 0 で始まら"
    "ないもの (「A01」など) にして学習し直すと、比べられます。"
)
EITHER_REASON = (
    "正解の列「{target}」の値 ({values}) が、元の値なのか学習のときに付けた番号"
    "なのかを決められないので、正解と比べていません。"
)
EITHER_NEXT = (
    "正解の列を元の値 ({classes}) だけで書き、{only} の行も入れた表を渡すと、"
    "比べられます。"
)
SPLIT_REASON = (
    "正解の列「{target}」の値 ({values}) が、学習のときにクラスへ直す前の値"
    "なのか直した後の値なのかを決められないので、正解と比べていません。"
)
RENAME_NEXT = (
    "クラスの名前を、元の値と見分けられるもの (「解約」と「継続」など) にして"
    "学習し直すと、比べられます。"
)
PLAIN_NEXT = (
    "前処理の「ラベルエンコード」の列から目的の列「{target}」を外し、クラスを番号"
    "に変えずに学習し直すと、比べられます。"
)
SAVED_REASON = (
    "この結果の予測はクラスの番号で保存されていて、正解の列「{target}」は元の値"
    "で書かれているので、比べられません。"
)
SAVED_NEXT = "同じ表で推論し直すと、比べられます。"

# 正解の列を番号として読んだことと, 番号で保存した結果を元の値の結果と比べ
# ないことの文 (画面の文)
CODES_READ = (
    "正解の列の {pairs}として読みました{rest}。違う場合は、正解の列をクラスの"
    "名前で書いた表を渡してください。"
)
MIXED_WORDS = (
    "予測をクラスの番号で保存した結果と、元の値で保存した結果は比べられません。"
    "同じ「1」でも別のクラスを指すことがあるためです。番号で保存した結果を、"
    "正解の列を元の値で書いた表で推論し直すと、比べられます。"
)


class Unread(NamedTuple):
    # 正解の列を読めない理由と, 比べられるようにする方法
    reason: str
    next: str


@dataclass
class WordedBundle(Bundle):  # type: ignore[misc]
    # 番号で答える元の推論パッケージと, クラスの番号から元の値への対応 (番号の
    # 順)
    raw: ml_inference.Bundle = field(kw_only=True)
    words: dict[str, str] = field(kw_only=True)

    @property
    def classes(self) -> list[str]:
        """
        分類のクラスの名前を, 番号に変える前の値で返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        classes: list[str]
            クラスの名前 (番号の順)
        """
        return list(self.words.values())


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


def rewrites_classes(bundle: ml_inference.Bundle) -> bool:
    """
    学習のときに, 目的の列に書いてある値をクラスへ直したかを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    rewrites: bool
        番号に変える, 条件で分ける, 表記をそろえる, 型を変える手順のどれかを
        目的の列にかけた分類の推論パッケージなら真 (既製のモデルのクラスは
        重みの説明の名前なので偽)
    """
    rewrites = (
        bundle.form == "class" and not bundle.from_ready
        and bool(label_steps(bundle))
    )

    return rewrites


def raw_of(bundle: ml_inference.Bundle) -> ml_inference.Bundle:
    """
    クラスの番号で答える, 元の推論パッケージを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    raw: ml_inference.Bundle
        元の推論パッケージ (元の値で答えるものでなければそのまま)
    """
    raw = bundle.raw if isinstance(bundle, WordedBundle) else bundle

    return raw


def written_names(bundle: ml_inference.Bundle) -> dict[str, str]:
    """
    推論パッケージのクラスから, データに書いてある名前への対応を返す関数

    学習の結果の評価の表と今のやり方の決まりは, 推論パッケージのクラスで
    書かれている. クラスを番号に変えて学習していれば, データに書いてある
    名前に戻さないと正解と合わない

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    names: dict[str, str]
        比べる文字にしたクラスから名前 (分類でなければ空)
    """
    if isinstance(bundle, WordedBundle):
        return {label_text(name): name for name in bundle.classes}
    names = dict(zip(
        (label_text(value) for value in bundle.classes), class_names(bundle),
        strict=True
    )) if bundle.form == "class" else {}

    return names


def class_words(bundle: ml_inference.Bundle) -> dict[str, str]:
    """
    クラスを番号に変えて学習した推論パッケージの, 番号から元の値への対応を
    返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    words: dict[str, str]
        番号から元の値 (番号に変えていないか, 番号と元の値が全て同じか, 2 つの
        番号が同じ名前になるなら空)
    """
    if isinstance(bundle, WordedBundle):
        return bundle.words
    # 既製のモデルのクラスは重みの説明の名前で, 学習のデータの値ではない
    if bundle.form != "class" or bundle.from_ready:
        return {}
    words = dict(zip(bundle.classes, class_names(bundle), strict=True))
    if all(code == name for code, name in words.items()) or (
        len(set(words.values())) != len(words)
    ):
        return {}

    return words


def worded(bundle: ml_inference.Bundle) -> ml_inference.Bundle:
    """
    クラスを元の値で答える推論パッケージを返す関数

    ML-Inference は, 予測, 確率の列, 件数, 決め方の確認を全て bundle.classes の
    名前で行うので, クラスの名前と, 名前で書いてある設定だけを置き換える.
    組み立てたモデルは元の推論パッケージと分け合う

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    worded: ml_inference.Bundle
        元の値で答える推論パッケージ (番号に変えて学習していなければ,
        渡したもの)
    """
    words = class_words(bundle)
    if not words or isinstance(bundle, WordedBundle):
        return bundle
    # 推論パッケージの既定の決め方は, 番号で書いてある
    info = dict(bundle.info)
    for key in ("conclusion", "decision"):
        positive = (info.get(key) or {}).get("positive")
        if positive is not None:
            info[key] = {
                **info[key],
                "positive": words.get(label_text(positive), positive),
            }
    fitted = (info.get("calibrate") or {}).get("classes")
    if fitted:
        info["calibrate"] = {**info["calibrate"], "classes": {
            words.get(code, code): value for code, value in fitted.items()
        }}
    parts = {item.name: getattr(bundle, item.name) for item in fields(bundle)}
    renamed = WordedBundle(**{**parts, "info": info}, raw=bundle, words=words)

    return renamed


def same_words(
    bundle: ml_inference.Bundle, meta: dict[str, Any]
) -> ml_inference.Bundle:
    """
    保存した結果の予測と同じ名前で答える推論パッケージを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        結果の推論パッケージ
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    bundle: ml_inference.Bundle
        元の値で答えた結果なら worded の値. 番号で答えた結果 (前に保存した
        結果もここに入る) なら渡したもの
    """
    if meta.get(CLASS_WORDS):
        bundle = worded(bundle)

    return bundle


def positive_class(
    bundle: ml_inference.Bundle, value: Any
) -> Optional[str]:
    """
    当たりのクラスに書いた値が, 推論パッケージのどのクラスかを返す関数

    問題には, 目的の列に書いてある値で答える (ML-Quest が候補に出すのも,
    データに無いと知らせるのもその値). 1 と 2 を番号の 0 と 1 に変えて学習
    したなら, 「1」は番号の 1 でなく値の 1 を指す. 値に無いときだけ, 番号と
    して読む (ML-Quest の学習のスクリプトは番号と比べるので, 番号で答え直し
    ている問題もあるため)

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    value: Any
        当たりのクラスに書いた値 (答えていなければ None)

    Returns
    ----------
    label: Optional[str]
        推論パッケージのクラス (比べる文字. 当たるクラスが無ければ None)
    """
    if value in (None, ""):
        return None
    text = label_text(value)
    written = written_names(bundle)
    found = next((label for label, name in written.items()
                  if label_text(name) == text), None)
    if found is None and isinstance(bundle, WordedBundle):
        name = bundle.words.get(text)
        found = None if name is None else label_text(name)
    elif found is None and text in written:
        found = text

    return found


def spoken(
    bundle: ml_inference.Bundle, settings: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    結論の決め方か意思決定の当たりのクラスを, 推論パッケージが答える名前に
    する関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    settings: Optional[dict[str, Any]]
        決め方 (positive はデータに書いてある値. 無いことも多い)

    Returns
    ----------
    settings: Optional[dict[str, Any]]
        positive を直した決め方 (番号に変えて学習していないか, どのクラスでも
        ない値ならそのまま. 値の誤りは ML-Inference が知らせる)
    """
    if not settings or not class_words(bundle):
        return settings
    label = positive_class(bundle, settings.get("positive"))
    if label is None:
        return settings
    settings = {**settings, "positive": label}

    return settings


def values_text(values: Iterable[Any], count: int) -> str:
    """
    値の並びを, 文に出す形にする関数

    Parameters
    ----------
    values: Iterable[Any]
        値
    count: int
        出す数の上限

    Returns
    ----------
    text: str
        「、」でつないだ値 (上限より多ければ「など」を付ける)
    """
    names = [label_text(value) for value in values]
    text = "、".join(names[:count]) + (" など" if len(names) > count else "")

    return text


def before_labels(
    bundle: ml_inference.Bundle, values: pd.Series
) -> dict[str, str]:
    """
    クラスへ直す前の値として読んだときの, 値ごとの学習のときのクラスを返す
    関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        番号で答える推論パッケージ
    values: pd.Series
        正解の列にある値 (重複と空を除いたもの)

    Returns
    ----------
    labels: dict[str, str]
        比べる文字から推論パッケージのクラス (クラスにならない値は含まない)
    """
    steps = label_steps(bundle)
    # 「解約」と比べる条件に 0 と 1 を渡したときのように, 種類の違う値は
    # 直す前の値ではない (真偽値の条件は 0 と 1 にもかかる)
    compared = (
        compared_values(steps[0]) if steps[0]["op"] == "condition" else []
    )
    kinds: tuple[str, ...] = ()
    if compared:
        kind = value_kind(compared)
        kinds = (kind, "number") if kind == "bool" else (kind,)
    classes = set(bundle.classes)
    labels = {
        label_text(value): label
        for value, label in zip(
            values, learned_labels(bundle, values), strict=True
        )
        if label in classes
        and (not kinds or value_kind([value]) in kinds)
    }

    return labels


def read_words(
    values: Iterable[str], readings: dict[str, dict[str, str]]
) -> Optional[str]:
    """
    値の並びが, どの読み方で書かれているかを返す関数

    どれかの読み方でクラスになる値を全て読める読み方だけを残す (1 と 2 が元の
    値で 0 と 1 が番号なら, 2 があれば元の値, 0 があれば番号). 2 つ残っても,
    どの値も同じクラスになるなら, 先の読み方にする

    Parameters
    ----------
    values: Iterable[str]
        比べる文字にした値
    readings: dict[str, dict[str, str]]
        読み方ごとの, 値から推論パッケージのクラスへの対応 (優先する順)

    Returns
    ----------
    found: Optional[str]
        読み方 (1 つに決まらないか, どの読み方でもクラスにならなければ None)
    """
    texts = set(values)
    covered = {text for text in texts
               if any(text in labels for labels in readings.values())}
    maps = {
        name: {text: labels[text] for text in covered}
        for name, labels in readings.items()
        if covered and covered <= labels.keys()
    }
    # 0 と 1 を「500 以上」の条件で読むと全て同じクラスになるように, 値の違い
    # が消える読み方は, 違いが残る読み方があれば採らない
    kinds = max((len(set(found.values())) for found in maps.values()),
                default=0)
    maps = {name: found for name, found in maps.items()
            if len(set(found.values())) == kinds}
    first = next(iter(maps), None)
    if first is None or any(maps[first] != other for other in maps.values()):
        return None

    return first


def truth_words(
    bundle: ml_inference.Bundle, values: pd.Series, prefer: str = NAMES
) -> tuple[str, Optional[Unread]]:
    """
    正解の列が, 元の値と学習のときの番号のどちらで書かれているかを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    values: pd.Series
        正解の列
    prefer: str = NAMES
        どちらで読んでも同じクラスになるときの書き方

    Returns
    ----------
    found: tuple[str, Optional[Unread]]
        書き方 (NAMES か CODES) と, 正解と比べられない理由 (比べられれば
        None. 目的の列を書き換えずに学習した推論パッケージと, 正解の無い表も
        None)
    """
    raw = raw_of(bundle)
    values = values.dropna().drop_duplicates()
    if values.empty or not rewrites_classes(raw):
        return prefer, None
    words = class_words(bundle)
    names = {
        label_text(name): code
        for code, name in written_names(raw).items()
    }
    codes = {code: code for code in map(label_text, words)}
    # CSV の 01 は数の 1 になり, 番号の 1 と見分けられない
    numbers = {str(number_name(name)): code
               for name, code in names.items() if zero_led(name)}
    readings = {CODES: codes, NAMES: names} if prefer == CODES else {
        NAMES: names, CODES: codes
    }
    readings.update({BEFORE: before_labels(raw, values), NUMBERS: numbers})
    texts = [label_text(value) for value in values]
    found = read_words(texts, readings)
    # 番号の表に入るのは番号だけ. ほかの値があれば, 自分で 1 から付けた番号
    # などかもしれない
    strays = [text for text in texts
              if text not in codes and text != UNKNOWN_CODE]
    if found == NAMES or (found == CODES and not strays):
        return found, None

    target = raw.dataset.target
    shown = values_text(texts, SHOWN_VALUES)
    listed = values_text(names, SHOWN_CLASSES)
    known = {text for text in texts
             if any(text in labels for labels in readings.values())}
    only = [name for name in names if name not in codes]
    if found == BEFORE:
        before = [text for text in texts if text not in names]
        unread = Unread(
            BEFORE_REASON.format(
                target=target, values=values_text(before, SHOWN_VALUES)
            ), NAMES_NEXT.format(classes=listed)
        )
    elif any(text in numbers for text in texts):
        unread = Unread(
            NUMBERS_REASON.format(target=target, values=shown, classes=listed),
            NUMBERS_NEXT
        )
    elif found == CODES:
        unread = Unread(
            STRAY_REASON.format(
                target=target, values=values_text(strays, SHOWN_VALUES)
            ), NAMES_NEXT.format(classes=listed)
        )
    elif not known:
        unread = Unread(
            UNKNOWN_REASON.format(target=target, values=shown),
            NAMES_NEXT.format(classes=listed)
        )
    elif not words:
        unread = Unread(
            SPLIT_REASON.format(target=target, values=shown), RENAME_NEXT
        )
    else:
        unread = Unread(
            EITHER_REASON.format(target=target, values=shown),
            EITHER_NEXT.format(
                classes=listed, only=values_text(only, SHOWN_VALUES)
            ) if only else PLAIN_NEXT.format(target=target)
        )

    return NAMES, unread


def answered(
    bundle: ml_inference.Bundle,
    infer: Callable[[ml_inference.Bundle], dict[str, Any]],
    settled: bool = False
) -> tuple[ml_inference.Bundle, dict[str, Any], Optional[Unread]]:
    """
    渡した表の正解の列と同じ書き方で答える推論パッケージで推論する関数

    番号で書いた表 (学習に使った表をそのまま渡した場合など) は, 番号で
    答え直す

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ (worded の値)
    infer: Callable[[ml_inference.Bundle], dict[str, Any]]
        推論パッケージで推論し, ml_inference.infer の値を返す関数
    settled: bool = False
        正解の列が推論パッケージの答える名前で書かれていると分かっているか
        (書き出した分割は ML-Inference が名前に戻す)

    Returns
    ----------
    found: tuple[ml_inference.Bundle, dict[str, Any], Optional[Unread]]
        推論した推論パッケージ, 推論の結果, 正解と比べられない理由
    """
    result = infer(bundle)
    if settled or not rewrites_classes(bundle):
        return bundle, result, None
    target = bundle.dataset.info.get("target")
    if target not in result["frame"].columns:
        return bundle, result, None
    words, unread = truth_words(bundle, result["frame"][target])
    if words == CODES and isinstance(bundle, WordedBundle):
        bundle = bundle.raw
        result = infer(bundle)

    return bundle, result, unread


def refused_truth(
    bundle: ml_inference.Bundle, values: pd.Series
) -> Optional[Unread]:
    """
    保存した結果の予測と, 正解の列を比べられない理由を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        結果の予測と同じ名前で答える推論パッケージ
    values: pd.Series
        正解の列

    Returns
    ----------
    unread: Optional[Unread]
        比べられない理由 (比べられれば None)
    """
    prefer = NAMES if isinstance(bundle, WordedBundle) else CODES
    words, unread = truth_words(bundle, values, prefer)
    if unread is not None or words == prefer or not class_words(bundle):
        return unread
    target = raw_of(bundle).dataset.target
    if prefer == CODES:
        return Unread(SAVED_REASON.format(target=target), SAVED_NEXT)
    # 推論した後に, 同じ場所のファイルが番号の表に変わった場合
    shown = values_text(values.dropna().drop_duplicates(), SHOWN_VALUES)
    unread = Unread(
        UNKNOWN_REASON.format(target=target, values=shown), SAVED_NEXT
    )

    return unread


def worded_rivals(value: Any, words: dict[str, str]) -> Any:
    """
    学習のときの評価の相手の名前 (常に「0」を返すモデル) の番号を, 元の値に
    する関数

    Parameters
    ----------
    value: Any
        文か, 文を持つ辞書と並び (学習のときの判定など)
    words: dict[str, str]
        番号から元の値への対応 (空ならそのまま返す)

    Returns
    ----------
    value: Any
        名前を直した, 同じ形の値
    """
    if not words:
        return value
    if isinstance(value, dict):
        return {key: worded_rivals(item, words)
                for key, item in value.items()}
    if isinstance(value, list):
        return [worded_rivals(item, words) for item in value]
    if not isinstance(value, str):
        return value
    codes = "|".join(re.escape(code) for code in words)
    text = re.sub(
        rf"常に「({codes})」を返すモデル",
        lambda matched: f"常に「{words[matched[1]]}」を返すモデル", value
    )

    return text


def learned_values(bundle: ml_inference.Bundle, column: str) -> list[str]:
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
    values: list[str]
        比べる文字にした, 種類の一覧か条件で比べる値 (列を最初に使う手順の
        もの. 数として使う列には残らないので空)
    """
    values: list[Any] = []
    for step in raw_of(bundle).dataset.recipe.get("steps") or []:
        kept = (step.get("state") or {}).get("categories") or {}
        if column in kept:
            values = kept[column]
        elif step["op"] == "condition" and step.get("column") == column:
            values = compared_values(step)
        if values:
            break

    return [label_text(value) for value in values]


def codes_read(meta: dict[str, Any]) -> Optional[str]:
    """
    正解の列のどの番号を, どのクラスとして読んだかの文を返す関数

    自分で付けた番号 (低を 0 とした場合など) が学習のときの番号と違っていても,
    値だけでは見分けられないので, 使う人が気付けるように伝える

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    text: Optional[str]
        文 (正解の列を番号として読んでいなければ None)
    """
    codes = meta.get(TRUTH_CODES)
    if not isinstance(codes, dict) or not meta.get("has_target"):
        return None
    pairs = [f"{code} を「{name}」" for code, name in codes.items()]
    left = len(pairs) - SHOWN_CLASSES
    text = CODES_READ.format(
        pairs="、".join(pairs[:SHOWN_CLASSES]),
        rest=f" (ほかに {left} クラス)" if left > 0 else ""
    )

    return text


def mixed_words(metas: list[dict[str, Any]]) -> bool:
    """
    クラスの番号で保存した結果と, 元の値で保存した結果が混ざっているかを返す
    関数

    元の値が 1 と 2 で番号が 0 と 1 なら, 同じ「1」が別のクラスを指す. 作り
    直した推論パッケージどうしでも起きるので, 推論パッケージは見ない

    Parameters
    ----------
    metas: list[dict[str, Any]]
        result.yaml の中身の並び

    Returns
    ----------
    mixed: bool
        元の値で答えた結果と, クラスが 0 からの番号でその並びと違う結果が
        あれば真 (番号に変えずに学習したモデルの結果とは比べられる)
    """
    written: list[list[str]] = []
    coded: list[list[str]] = []
    for meta in metas:
        names = [label_text(name) for name in meta.get("classes") or []]
        numbers = set(names) - {UNKNOWN_CODE}
        if meta.get(CLASS_WORDS):
            written.append(names)
        elif numbers and numbers == set(map(str, range(len(numbers)))):
            coded.append(names)
    mixed = any(names != codes for names in written for codes in coded)

    return mixed


def linked_values(
    before: ml_inference.Bundle, after: ml_inference.Bundle,
    values: pd.Series, column: str
) -> pd.Series:
    """
    前の段の予測を, 次の段が学習した書き方にする関数

    次の段は, つなぎの列に書いてある値で学習する. 元の値と番号のどちらで
    学習したかは, 次の段の前処理に残った値 (learned_values) で決める. 決めら
    れなければ, 学習のデータの列にふつう入っている元の値とみなす. 元の値が
    文字なのに, 次の段がその列を数として使っているときだけ, 番号とみなす

    Parameters
    ----------
    before: ml_inference.Bundle
        前の段の推論パッケージ
    after: ml_inference.Bundle
        次の段の推論パッケージ
    values: pd.Series
        前の段の予測 (before が答える名前)
    column: str
        次の段の, つなぎの列

    Returns
    ----------
    values: pd.Series
        次の段に渡す値 (前の段がクラスを番号に変えて学習していなければ,
        渡したもの)
    """
    words = class_words(before)
    if not words:
        return values
    learned = learned_values(after, column)
    names = {label_text(name): code for code, name in words.items()}
    codes = {label_text(code): code for code in words}
    wanted = read_words(learned, {NAMES: names, CODES: codes})
    if wanted is None:
        number = value_kind(learned) == "number"
        wanted = CODES if number and value_kind(list(names)) != "number" else (
            NAMES
        )
    if isinstance(before, WordedBundle) == (wanted == NAMES):
        return values
    table = words if wanted == NAMES else {
        name: code for code, name in words.items()
    }
    values = values.map(lambda value: table.get(value, value))

    return values
