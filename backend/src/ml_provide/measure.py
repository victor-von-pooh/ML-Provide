"""
推論パッケージ, 今のやり方, 簡単なやり方を, 決めた評価で測って残す

評価と問いは, 呼ぶ側が ML-Quest の形のまま渡す. 測った結果も ml_quest.measured
の形のまま, 保存場所の measurements に 1 つずつ残す.

結果の番号は, 測ったものと測り方の中身から決める. 同じ推論パッケージを, 同じ
評価と同じデータで測ると同じ番号になるので, 測り直さずに前の結果を返せる.
データのファイルが書き換わっていれば番号が変わり, 測り直しになる.

「時間とともに進むデータ」の評価では, 推論パッケージごとに, 学習に使っていない
いちばん新しい期間だけを測る. 比べるときの期間のそろえ方は periods.py, その期間
での今のやり方と簡単なやり方の測り方は period_rivals.py
"""

import contextlib
import hashlib
import json
import logging
import math
import re
import threading
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import ml_inference
import ml_quest
from ml_inference.evaluation import evaluation_rows, path_version
from ml_inference.measure import (
    POSITIVE_METRICS,
    checked_metrics,
    measurable_metrics,
)
from ml_inference.predict import TABLE_KINDS, lead_step, load_source
from ml_inference.recent import ahead_form
from ml_inference.set_aside import ROW_ORDER_OPS
from ml_quest import measurement as quest_measurement
from ml_quest import verdict as quest_verdict
from ml_quest.measurement import MEASUREMENT_VERSION, require_same
from ml_quest.theme import EVALUATION_UNVERSIONED, has_evaluation_shape

from ml_provide.cache import (
    Stamp,
    bundle_stamp,
    open_bundle,
    read_bundle,
    weights_of,
)
from ml_provide.class_words import label_text, positive_class, written_names
from ml_provide.decided import (
    DECIDED_METRICS,
    decision_rule,
    measure_decided,
    rule_limits,
    rule_note,
)
from ml_provide.mask_results import (
    CLASSES,
    UNKNOWN,
    chosen_value,
    class_word,
    folders_beside,
    is_mask,
    mask_classes,
    mask_groups,
    mask_mismatch,
    renamed_notes,
    uncounted_notes,
)
from ml_provide.periods import (
    PERIOD_METHOD,
    RECUT,
    cut_like,
    is_same_period,
    lacks_recut,
    narrow_notes,
    past_notes,
    period_mismatch,
    period_record,
    same_period,
    shared_period,
)
from ml_provide.problem_files import linked_problem
from ml_provide.reasons import UNREADABLE_FILE
from ml_provide.rivals import (
    POSITIVE_KEY,
    UNIT_NOTE,
    class_current,
    has_current,
    problem_value,
)
from ml_provide.store import Store

LOGGER = logging.getLogger(__name__)

# 測った結果を置くディレクトリ (保存場所の中) と, 番号の形
MEASUREMENTS_DIR = "measurements"
ID_PATTERN = re.compile(r"[0-9a-f]{32}")

# 残した結果を置き換えるか消す間の鍵. 出し直している間に消されたか測り直された結
# 果を, 前の結果で書き直さないため
FILE_LOCK = threading.Lock()

# 残した結果の値と幅を出した式の印. 幅を求める ML-Quest のコードの中身から決
# めるので, 式を直した版に上げると替わる
FORMULA_KEY = "formula"
FORMULA = hashlib.sha256(b"".join(
    Path(str(module.__file__)).read_bytes()
    for module in (quest_measurement, quest_verdict)
)).hexdigest()[:16]

# 予測と数え方のバージョン. ML-EDA か ML-Inference の直しで, 同じモデルを同じ
# データで測った値が変わるときに上げる. 直す前に測った結果は使い回さず, 番号で
# 渡されても, 直した後の結果とは比べない. 2 で直ったのは, 重複とみなした行の
# 予測, 番号の列の読み方, 番号に変えた後に型を変えたクラスの数え方. 3 で直った
# のは, 1〜N 期先の全てを当てるモデルの対数の戻し方と, 条件や番号や自作の手順で
# 作り直した目的の値を当てるモデルの予測の単位
COUNTING_VERSION = 3

# 測れる評価の測り方 (名前は ml_quest の MEASURE_METHOD_NAMES)
MEASURED_METHODS = ("fixed", PERIOD_METHOD)

# まとまりごとに学習のデータを分ける, 分け方の名前 (ほかの分け方の column は, 時刻
# か, train や valid を書いた列)
GROUP_SPLITS = ("group", "group_time", "stratified_group")

# 問題の設定の, 同じ相手の行をまとめる列の問いの場所
GROUP_KEY = f"{ml_quest.PART}.group_column"

# クラスだけの答えでは測れない指標 (クラスごとの確率が要る)
CHANCE_METRIC = "loss"

# 前の期の行から値を作る, 今のやり方の種類 (k 期前と, k 期の平均)
PAST_TYPES = ("lag", "mean")

# モデルが使う列が足りないという ML-EDA の失敗の文. 手順の名前か, 読み込みの
# 関数の名前を含む
ABSENT_FORMS = (
    re.compile(
        r"(?:[a-z_]+ にかける|時刻の|系列を分ける)列がありません: "
        r"(?P<names>.+?)。?"
    ),
    re.compile(
        r"前処理の後に、学習に使う列が足りません: (?P<names>.+) "
        r"\(元のデータと同じ列を渡してください。.+"
    ),
)

# 比べられるのが同じ設定で測った結果だけの, 測り方の設定と画面の名前
SAME_SETTINGS = {
    "targets": "正解の列", "positive": "陽性のクラス",
    "id_column": "件を見分ける列", "decision": "当たりと答える行の決め方",
}

# 測れない理由と, 結果に添える文 (画面の文)
BAD_EVALUATION = (
    "評価の形が違います。測り方 (method) と主な項目 (metric) を書き、守る線"
    "には、名前と向きと線の数を書いてください。"
)
OTHER_METHOD = (
    "この評価の測り方は「{name}」です。今は{measured}で測る評価だけを使え"
    "ます。"
)
NO_SOURCE = "評価にデータの場所 (data.source) がありません。"
BAD_OPTIONS = (
    "評価のデータの読み込みの設定 (data.options) は、名前と値の組で書いて"
    "ください。"
)
CHANGED = (
    "測っている間に評価のデータが書き換わりました。もう一度測ってください。"
)
REBUILT = (
    "測っている間に推論パッケージが作り直されました。もう一度測ってください。"
)
UNREADABLE = "測った結果 {name} のファイルを読めません。測り直してください。"
OLD_PERIOD = (
    "測った結果 {name} は、アプリを新しくする前に測ったものなので使えません。"
    "測り直してください。"
)
MANY_TARGETS = (
    "目的変数が 2 つ以上あるモデルなので、行ごとの答えを 1 つに決められませ"
    "ん。正解の列を 1 つ選ぶと測れます。"
)
CLASS_ONLY = (
    "答えがクラスだけで確率が無いので、{name} では測れません。評価の主な項目"
    "を accuracy にすると測れます。"
)
BROKEN = (
    "学習の結果の評価の表が壊れているので、比べる相手を決められません。"
)
NO_SIMPLE = (
    "学習用のデータで、いつも同じ答えを返すとしたら何を答えるかが分かりません"
    "。学習の結果の評価の表がある推論パッケージなら測れます。"
)
NO_UNIT = (
    "目的の値を対数などに変えて学習しているので、いつも同じ答えを返すやり方の"
    "値を元の単位に戻せず、測れません。"
)
NO_PROBLEM = (
    "この推論パッケージには問題がつながっていないので、今のやり方が分かりま"
    "せん。"
)
LOST_PROBLEM = (
    "つないだ問題のファイルが無いか、読めないか、別の問題に変わっているので、"
    "今のやり方が分かりません。問題をつなぎ直してください。"
)
UNANSWERED = (
    "今のやり方をデータで書いていないので、比べられません。比べるには、問題の"
    "「{question}」に答えてください。"
)
NOT_ASKED = "この問題では、今のやり方をデータで書いていません。"
CLASS_CURRENT = (
    "問題に書いた今のやり方から、行ごとの答えを作れません。分類では、当たりの"
    "クラスを決めた 2 クラスの問題で、今のやり方を列で書いたときに作れます。"
)
NO_TIME = (
    "問題に書いた今のやり方は前の期の値を使いますが、時刻の列が分からないので"
    "作れません。"
)
LEAD_CURRENT = (
    "先の期を当てるモデルでは、決める日に分かっている値から今のやり方を作る"
    "必要があります。評価のデータからは、まだ作れません。"
)
ASIDE_CURRENT = (
    "今のやり方が前の期の値を使いますが、取り分けた評価の行には前の期の行が"
    "揃っていないので作れません。"
)
ASIDE_MODEL = (
    "このモデルは前後の行の値も使って予測しますが、取り分けた評価の行には前後の"
    "行が揃っていないので、正しく測れません。"
)
MISSING_COLUMNS = (
    "モデルが予測に使う列 ({names}) が評価のデータに無いので、測れません。学習に"
    "使ったデータと同じ列があるデータを選んでください。"
)
NO_COLUMN = "今のやり方の列「{name}」が評価のデータにありません。"
NO_CURRENT_ROWS = (
    "評価のデータの行から、今のやり方の答えを 1 件も作れませんでした。"
)
OTHER_SETTING = (
    "{name}が違う測り方の結果なので、比べられません。同じ{name}で測り直して"
    "ください。"
)
OLD_COUNTING = (
    "アプリを新しくする前に測った結果が混ざっているので、比べられません。測り"
    "直してください。"
)
NO_RIVAL = "比べる相手を測れなかったので、{what}。"
NO_ANSWER = (
    "「どうなっているか」の問いには、良し悪しの答えを出しません。測った数を"
    "見てください。"
)
SPLIT_NOTE = (
    "正解の列「{name}」の値は、2 つに分ける前とも分けた後とも読めます。分けた"
    "後の値として測りました。分ける前の値を入れていたら、直して測り直してくだ"
    "さい。"
)
# 当たりのクラスを数える指標では, 答えたクラスも同じようにどちらとも読める.
# 取り分けた行の正解は分けた後の値と決まっているので, クラスだけを知らせる
SPLIT_CLASS_NOTE = (
    "正解の列「{name}」の値と当たりのクラス「{positive}」は、2 つに分ける前と"
    "も分けた後とも読めます。どちらも分けた後の値として測りました。正解に分け"
    "る前の値を入れていたら、直して測り直してください。"
)
ASIDE_CLASS_NOTE = (
    "当たりのクラス「{positive}」は、2 つに分ける前とも分けた後とも読めます。"
    "分けた後の値として測りました。"
)
OTHER_CLASS_NOTE = (
    "分ける前の「{positive}」を当たりと答えていたら、逆のクラスを数えている"
    "ことがあります。そのときは、データの分析の段階で分けた後の値を「解約」の"
    "ような言葉にし、当たりのクラスもその言葉で答えて、学習し直してください。"
)
PART_NOTE = (
    "モデルが測れた {total} {unit}のうち {count} {unit}は、答えを作れなかった"
    "ので比べていません。"
)
UNCHECKED_OTHER = (
    "比べる相手が学習に使った件を確かめられないので、差が相手に有利に出ている"
    "かもしれません。"
)
UNCHECKED_RESULT = (
    "このモデルが学習に使った件を確かめられないので、差がこのモデルに有利に"
    "出ているかもしれません。"
)

EASIER_ROWS = (
    "ただし、外した行のために、残った行はやさしい行に偏っています。その分を控え"
    "めに見ると、線に届いたとは言い切れません。"
)
UNCHECKED_ROWS = (
    "ただし、外した行があり、残った行がやさしい行に偏っていないかを確かめられない"
    "ので、線に届いたとは言い切れません。"
)
EASIER_GAP = (
    "ただし、外した行のために、残った行は今のやり方との差が良く出る行に偏って"
    "います。その分を控えめに見ると、今のやり方より良いとは言い切れません。"
)
UNCHECKED_GAP = (
    "ただし、外した行があり、残った行が今のやり方との差が良く出る行に偏っていない"
    "かを確かめられないので、今のやり方より良いとは言い切れません。"
)


# 測った結果の番号と, ml_quest.measured の値
Found = tuple[str, dict[str, Any]]

# 場所ごとの, 前に読んだときの (目印, 重みの場所, 中身の印)
MARKS: dict[str, tuple[Stamp, Optional[Path], str]] = {}

# 開いている間に推論パッケージが作り直されたときに, 開き直す回数の上限
OPEN_TRIES = 3


@dataclass(frozen=True)
class Basis:
    """
    同じ条件で測るための, 評価とデータの読み方

    Attributes
    ----------
    evaluation: dict[str, Any]
        評価 (checked_evaluation の値)
    source: Path
        評価のデータの場所
    mark: str
        評価のデータのファイルの中身の印
    targets: tuple[str, ...]
        正解の列
    positive: Optional[str]
        陽性のクラス (適合率と再現率を測らなければ None). 画像を塗り分ける
        モデルでは, IoU を測るクラスの領域の値
    id_column: Optional[str]
        件を見分ける列 (None ならデータの中の位置)
    group_column: Optional[str]
        まとまりの列 (無ければ None)
    decision: Optional[dict[str, Any]] = None
        当たりと答える行を決める損得 (decided.decision_rule の値. 無ければ
        確率の一番高い種類を答えとみなす)
    beside: tuple[Path, ...] = ()
        評価のデータの場所の外にある, 一緒に読むフォルダ (画像を塗り分ける
        モデルの, 別の場所に置いた領域など)
    """
    evaluation: dict[str, Any]
    source: Path
    mark: str
    targets: tuple[str, ...]
    positive: Optional[str]
    id_column: Optional[str]
    group_column: Optional[str]
    decision: Optional[dict[str, Any]] = None
    beside: tuple[Path, ...] = ()

    @property
    def options(self) -> Optional[dict[str, Any]]:
        """
        評価のデータの読み込みの設定を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        options: Optional[dict[str, Any]]
            読み込みの設定 (無ければ None)
        """
        # 読み込みの名前 (data.loader) は渡さない. 推論と同じく, ML-Inference
        # が推論パッケージの記録とファイルの形式から選ぶため
        options: Optional[dict[str, Any]] = self.evaluation["data"].get(
            "options"
        )

        return options

    @property
    def moving(self) -> bool:
        """
        学習に使っていない期間を選んで測る評価かを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        moving: bool
            「時間とともに進むデータ」の評価か
        """
        moving: bool = self.evaluation["method"] == PERIOD_METHOD

        return moving

    def reading(self) -> dict[str, Any]:
        """
        結果に残す, 評価の形に無い測り方の設定を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        reading: dict[str, Any]
            targets, positive, id_column, group_column と, 数え方のバージョン
            (counting). 損得で答えを決めたときだけ, その決め方 (decision)
        """
        reading: dict[str, Any] = {
            "targets": list(self.targets), "positive": self.positive,
            "id_column": self.id_column, "group_column": self.group_column,
            "counting": COUNTING_VERSION,
        }
        # (いつも入れると, 決め方の無い課題の前の結果まで測り直しになる)
        if self.decision is not None:
            reading["decision"] = self.decision

        return reading

    def arguments(self) -> dict[str, Any]:
        """
        ML-Inference の 2 つの測る関数に共通の引数を返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        arguments: dict[str, Any]
            options, positive, id_column, group_column
        """
        arguments = {
            "options": self.options, "positive": self.positive,
            "id_column": self.id_column, "group_column": self.group_column,
        }

        return arguments


def metrics_of(evaluation: dict[str, Any]) -> list[str]:
    """
    評価の主な項目と守る線の指標の名前を返す関数

    Parameters
    ----------
    evaluation: dict[str, Any]
        評価

    Returns
    ----------
    names: list[str]
        指標の名前 (先頭が主な項目. 重なりは除く)
    """
    entries = [evaluation["metric"], *(evaluation.get("guards") or [])]
    names = list(dict.fromkeys(str(entry["name"]) for entry in entries))

    return names


def checked_evaluation(evaluation: dict[str, Any]) -> dict[str, Any]:
    """
    渡された評価を測れるかを確かめ, 結果に残す中身にする関数

    Parameters
    ----------
    evaluation: dict[str, Any]
        評価 (ML-Quest の theme_of の evaluation の形)

    Returns
    ----------
    kept: dict[str, Any]
        識別子と名前とバージョンを除いた評価

    Raises
    ----------
    ValueError
        評価の形が違うか, 測れる測り方でないか, データの場所が無い場合
    """
    if not has_evaluation_shape(evaluation):
        raise ValueError(BAD_EVALUATION)
    if evaluation["method"] not in MEASURED_METHODS:
        names = ml_quest.MEASURE_METHOD_NAMES
        raise ValueError(OTHER_METHOD.format(
            name=names[evaluation["method"]],
            measured="か".join(f"「{names[one]}」" for one in MEASURED_METHODS)
        ))
    data = evaluation.get("data")
    source = data.get("source") if isinstance(data, dict) else None
    if not isinstance(source, str) or not source.strip():
        raise ValueError(NO_SOURCE)
    options = evaluation["data"].get("options")
    if options is not None and not isinstance(options, dict):
        raise ValueError(BAD_OPTIONS)

    # 識別子と名前は呼ぶ側のもの. 残すと, 中身が同じ別の評価で測ったときに,
    # 前の評価の名前が付いた結果を返すことになる
    kept = {key: value for key, value in evaluation.items()
            if key not in EVALUATION_UNVERSIONED}

    return kept


def positive_of(
    bundle: ml_inference.Bundle, problem: Optional[dict[str, Any]]
) -> Optional[str]:
    """
    陽性のクラスを, つないだ問題か推論パッケージから決める関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    problem: Optional[dict[str, Any]]
        つないだ問題 (無ければ None)

    Returns
    ----------
    positive: Optional[str]
        問題の当たりのクラス, 推論パッケージの意思決定か結論の決め方の陽性の
        クラスの順に, 最初に見つけたものの, データに書いてある名前 (どれも
        無ければ None)
    """
    # 問題の答えはデータに書いてある値で, 決め方は推論パッケージのクラスで
    # 書かれている. どのクラスでもない値は, 断る文に出すのでそのまま返す
    written = written_names(bundle)
    if problem is not None:
        value = problem_value(problem, POSITIVE_KEY)
        if value not in (None, ""):
            label = positive_class(bundle, value)
            return label_text(value) if label is None else written[label]
    found = [(bundle.info.get(key) or {}).get("positive")
             for key in ("decision", "conclusion")]
    label = next(
        (label_text(value) for value in found if value not in (None, "")),
        None
    )
    positive = None if label is None else written.get(label, label)

    return positive


def group_of(
    bundle: ml_inference.Bundle, problem: Optional[dict[str, Any]]
) -> Optional[str]:
    """
    まとまり (同じ人の行など) の列を, 学習のときの分け方か問題から決める関数

    同じ人の行を別々に数えると信頼区間が狭くなりすぎるので, 分かっていれば
    渡されなくても使う

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    problem: Optional[dict[str, Any]]
        つないだ問題 (無ければ None)

    Returns
    ----------
    column: Optional[str]
        列の名前 (どちらにも無ければ None)
    """
    split = bundle.dataset.recipe.get("split") or {}
    column = split.get("column") if split.get("method") in GROUP_SPLITS else (
        None
    )
    if not column and problem:
        column = problem_value(problem, GROUP_KEY)
    name = str(column) if column else None

    return name


def basis_of(
    evaluation: dict[str, Any], source: Path, mark: str,
    entry: dict[str, Any], bundle: ml_inference.Bundle,
    target: Optional[str] = None, positive: Optional[str] = None,
    id_column: Optional[str] = None, group_column: Optional[str] = None
) -> Basis:
    """
    評価と推論パッケージから, 測り方の設定を決める関数

    Parameters
    ----------
    evaluation: dict[str, Any]
        評価 (checked_evaluation の値)
    source: Path
        評価のデータの場所
    mark: str
        評価のデータのファイルの中身の印
    entry: dict[str, Any]
        推論パッケージの登録
    bundle: ml_inference.Bundle
        推論パッケージ
    target: Optional[str] = None
        正解の列 (省くと推論パッケージの全ての目的変数)
    positive: Optional[str] = None
        陽性のクラス (省くと positive_of)
    id_column: Optional[str] = None
        件を見分ける列 (省くとデータの中の位置)
    group_column: Optional[str] = None
        まとまりの列 (省くと group_of. 期間で測る評価では, 1 週間などのまと
        まりで数えるので使わない)

    Returns
    ----------
    basis: Basis
        測り方の設定 (推論パッケージと指標を測れるかは, ML-Inference が推論
        の前に確かめる)

    Raises
    ----------
    ValueError
        期間で測る評価なのに, 先の期を予測する推論パッケージでない場合と, 画像
        を塗り分けるモデルで, 測るクラスかまとまりかフォルダが決まらない場合
    """
    if is_mask(bundle):
        # (指標を先に確かめる. 測れない指標なのに, IoU のクラスを選ぶように
        # 言わないため)
        checked_metrics(
            metrics_of(evaluation), measurable_metrics(bundle), None
        )
        options = evaluation["data"].get("options")
        basis = Basis(
            evaluation=evaluation, source=source, mark=mark,
            targets=(target or str(bundle.info["items"]["target"]),),
            positive=chosen_value(bundle, positive), id_column=id_column,
            group_column=group_column or mask_groups(bundle, options),
            beside=folders_beside(bundle, source, options)
        )
        return basis
    problem = linked_problem(entry)
    names = set(metrics_of(evaluation))
    needs = bool(names & set(POSITIVE_METRICS))
    decision = decision_rule(
        bundle, problem, positive_of(bundle, problem)
    ) if names & set(DECIDED_METRICS) else None
    if needs and positive is None:
        positive = positive_of(bundle, problem)
    targets = tuple(bundle.targets)
    if evaluation["method"] == PERIOD_METHOD:
        # (1 期先からの全てを予測するときの bundle.targets は y_lead1 など, 学習
        # 用に作った列の名前)
        targets = ahead_form(bundle).targets
    elif not group_column:
        group_column = group_of(bundle, problem)
    basis = Basis(
        evaluation=evaluation, source=source, mark=mark,
        targets=(target,) if target else targets,
        # (使わない設定を残すと, 同じ測り方が別の結果になる)
        positive=positive if needs else None,
        id_column=id_column, group_column=group_column or None,
        decision=decision,
    )

    return basis


def measurement_file(store: Store, measurement_id: str) -> Path:
    """
    測った結果のファイルの場所を返す関数

    Parameters
    ----------
    store: Store
        保存場所
    measurement_id: str
        測った結果の番号

    Returns
    ----------
    path: Path
        ファイルの場所 (無いこともある)
    """
    path = store.home / MEASUREMENTS_DIR / f"{measurement_id}.json"

    return path


def file_mark(path: Path) -> Optional[tuple[int, int, int]]:
    """
    ファイルが書き直されたかを見分ける印を返す関数

    Parameters
    ----------
    path: Path
        ファイルの場所

    Returns
    ----------
    mark: Optional[tuple[int, int, int]]
        ファイルの番号, 書いた時刻, 大きさ (ファイルが無ければ None)
    """
    try:
        found = path.stat()
    except FileNotFoundError:
        return None
    mark = (found.st_ino, found.st_mtime_ns, found.st_size)

    return mark


def read_kept(
    place: Path, key: str, version: int, unreadable: str
) -> Optional[tuple[dict[str, Any], Optional[tuple[int, int, int]]]]:
    """
    番号を名前にして残した結果のファイルを読む関数

    Parameters
    ----------
    place: Path
        ファイルを置くディレクトリ
    key: str
        番号
    version: int
        読めるバージョン
    unreadable: str
        読めないときの文 (name に番号が入る)

    Returns
    ----------
    found: Optional[tuple[dict[str, Any], Optional[tuple[int, int, int]]]]
        中身と, 読む前のファイルの印 (無いか, 番号の形が違う場合は None)

    Raises
    ----------
    ValueError
        ファイルが壊れているか, 読めないバージョンの場合
    """
    # 番号の形だけ (保存場所の外を指せないように)
    if not ID_PATTERN.fullmatch(key):
        return None
    reason = unreadable.format(name=key)
    path = place / f"{key}.json"
    try:
        mark = file_mark(path)
        content = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as error:
        raise ValueError(reason) from error
    if not isinstance(content, dict) or (
        content.get("format_version") != version
    ):
        raise ValueError(reason)

    return content, mark


def write_kept(
    path: Path, content: dict[str, Any],
    kept: Optional[tuple[int, int, int]] = None
) -> None:
    """
    番号を名前にして残す結果を, 隣に書いてから置き換える関数

    Parameters
    ----------
    path: Path
        ファイルの場所
    content: dict[str, Any]
        中身
    kept: Optional[tuple[int, int, int]] = None
        書き直す前に読んだファイルの印 (file_mark). 今も同じファイルのときだけ
        置き換える. 省くといつも書く

    Returns
    ----------
    None

    Raises
    ----------
    OSError
        書けない場合 (書きかけのファイルは残さない)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}-{uuid.uuid4().hex[:8]}")
    try:
        temporary.write_text(json.dumps(content, ensure_ascii=False),
                             encoding="utf-8")
        with FILE_LOCK:
            if kept is None or file_mark(path) == kept:
                temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def read_measurement(
    store: Store, measurement_id: str
) -> Optional[dict[str, Any]]:
    """
    測った結果を読む関数

    Parameters
    ----------
    store: Store
        保存場所
    measurement_id: str
        測った結果の番号

    Returns
    ----------
    content: Optional[dict[str, Any]]
        ml_quest.measured の値 (無いか, 番号の形が違う場合は None). 前の式で
        残した結果の値と幅は, 残した 1 件ごとの数から今の式で出し直し, 次から
        そのまま読めるように書き直す

    Raises
    ----------
    ValueError
        ファイルが壊れているか, 読めないバージョンの場合と, 期間で測った古い
        結果で, ほかの結果と切りそろえられない場合
    """
    found = read_kept(
        store.home / MEASUREMENTS_DIR, measurement_id, MEASUREMENT_VERSION,
        UNREADABLE
    )
    if found is None:
        return None
    content, mark = found
    reason = UNREADABLE.format(name=measurement_id)
    if lacks_recut(content):
        raise ValueError(OLD_PERIOD.format(name=measurement_id))
    if content.pop(FORMULA_KEY, None) == FORMULA:
        return content
    try:
        content = recounted(content)
    except (ArithmeticError, AttributeError, LookupError, TypeError,
            ValueError) as error:
        # ファイルではなく ML-Quest の不具合でも, 測り直しで隠れないように残す
        LOGGER.warning("測った結果 %s の幅を出し直せません: %r",
                       measurement_id, error)
        raise ValueError(reason) from error
    try:
        write_measurement(store, measurement_id, content, mark)
    except OSError as error:
        # 書き直せなくても, 出し直した値は返せる
        LOGGER.warning("測った結果 %s を書き直せません: %r",
                       measurement_id, error)

    return content


def recounted(content: dict[str, Any]) -> dict[str, Any]:
    """
    残した結果の値と幅を, 1 件ごとの数から出し直す関数

    幅の式を直した ML-Quest に上げても, 残した結果には前の式の幅が入って
    いる. そのまま使うと, 今の式で出す相手の幅と混ざって, 前に測ったか新しく
    測ったかで答えが変わってしまう

    Parameters
    ----------
    content: dict[str, Any]
        残した ml_quest.measured の値

    Returns
    ----------
    fresh: dict[str, Any]
        値と幅だけを今の式で出し直した値 (元は変えない)
    """
    metrics = [
        {**entry, **asdict(ml_quest.summarize(
            content["items"], entry["name"], entry["form"]
        ))}
        for entry in content["metrics"]
    ]
    fresh = {**content, "metrics": metrics}

    return fresh


def write_measurement(
    store: Store, measurement_id: str, content: dict[str, Any],
    kept: Optional[tuple[int, int, int]] = None
) -> None:
    """
    測った結果を, 値と幅を出した式の印と一緒に, 隣に書いてから置き換える関数

    Parameters
    ----------
    store: Store
        保存場所
    measurement_id: str
        測った結果の番号
    content: dict[str, Any]
        ml_quest.measured の値
    kept: Optional[tuple[int, int, int]] = None
        出し直す前に読んだファイルの印 (file_mark). 今も同じファイルのときだけ
        置き換える. 省くといつも書く

    Returns
    ----------
    None
    """
    path = measurement_file(store, measurement_id)
    write_kept(path, {**content, FORMULA_KEY: FORMULA}, kept)


def measurement_key(basis: Basis, identity: dict[str, Any]) -> str:
    """
    測ったものと測り方の中身から, 測った結果の番号を決める関数

    Parameters
    ----------
    basis: Basis
        測り方の設定
    identity: dict[str, Any]
        測るものを見分ける値

    Returns
    ----------
    measurement_id: str
        番号 (32 桁の 16 進)
    """
    content = [
        MEASUREMENT_VERSION, ml_quest.evaluation_version(basis.evaluation),
        basis.mark, basis.reading(), identity,
    ]
    text = json.dumps(content, ensure_ascii=False, sort_keys=True)
    measurement_id = hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

    return measurement_id


def measured_once(
    store: Store, basis: Basis, identity: dict[str, Any],
    make: Callable[[], dict[str, Any]]
) -> Found:
    """
    前に測った結果があれば返し, 無ければ測って残す関数

    Parameters
    ----------
    store: Store
        保存場所
    basis: Basis
        測り方の設定
    identity: dict[str, Any]
        測るものを見分ける値
    make: Callable[[], dict[str, Any]]
        測って ml_quest.measured の値を返す関数

    Returns
    ----------
    found: Found
        番号と, ml_quest.measured の値

    Raises
    ----------
    ValueError
        測れない場合と, 測っている間に評価のデータが書き換わった場合
    """
    measurement_id = measurement_key(basis, identity)
    try:
        content = read_measurement(store, measurement_id)
    except ValueError:
        # 壊れたファイルと古い結果は, 測り直して書き直す
        content = None
    if content is None:
        content = make()
        # 前のデータの番号に, 新しいデータの結果を残さないため
        if folders_mark(basis.source, basis.beside) != basis.mark:
            raise ValueError(CHANGED)
        write_measurement(store, measurement_id, content)

    return measurement_id, content


def content_of(
    basis: Basis, subject: dict[str, Any], counted: dict[str, Any],
    learned_checked: Optional[bool]
) -> dict[str, Any]:
    """
    ML-Inference が数えた 1 件ごとの数を, 測った結果の形にする関数

    Parameters
    ----------
    basis: Basis
        測り方の設定
    subject: dict[str, Any]
        測ったもの (kind と name など)
    counted: dict[str, Any]
        measure_bundle か measure_answers の値
    learned_checked: Optional[bool]
        学習に使った件を照らし合わせられたか (学習しないやり方は None)

    Returns
    ----------
    content: dict[str, Any]
        ml_quest.measured の値. subject に, 測り方の設定 (reading) と, 正解を
        2 つに分けた後の値として読んだことを知らせるか (split_target) を足す.
        期間で測ったなら, 切りそろえるための記録 (recut) も, 画像を塗り分ける
        モデルなら, 数えなかった領域の値ごとの画像の数 (unknown_values) も
        入れる
    """
    # 学習に無い種類の正解は, ML-Inference が名前ごとに数え, ML-Quest は合計
    # で受け取る
    unknown = sum((counted["unknown_classes"] or {}).values())
    content: dict[str, Any] = ml_quest.measured(
        basis.evaluation,
        {**subject, "reading": basis.reading(),
         "split_target": counted["split_target"]},
        counted["items"], counted["unit"],
        datetime.now().astimezone().isoformat(), counted["data_version"],
        counted["left_out"], learned_checked, unknown
    )
    content.update({
        key: counted[key] for key in (RECUT, UNKNOWN) if key in counted
    })

    return content


def bundle_mark(path: Path, weights: Optional[Path]) -> str:
    """
    推論パッケージの中身の印を返す関数

    同じ場所の推論パッケージが作り直されたときに, 前のモデルの結果を返さない
    ため, 登録の id や場所では見分けない

    Parameters
    ----------
    path: Path
        推論パッケージのディレクトリ
    weights: Optional[Path]
        重みのファイル (無ければ None)

    Returns
    ----------
    mark: str
        ディレクトリの中の全てのファイルと, 外に置いた重みの中身の印
    """
    marks = [path_version(path)]
    if weights is not None and not weights.resolve().is_relative_to(
        path.resolve()
    ):
        marks.append(path_version(weights))
    mark = "-".join(marks)

    return mark


def folders_mark(source: Path, beside: Sequence[Path]) -> str:
    """
    評価のデータの場所と, その外にある一緒に読むフォルダの, 中身の印を返す関数

    Parameters
    ----------
    source: Path
        評価のデータの場所
    beside: Sequence[Path]
        外にあるフォルダ (mask_results.folders_beside の値)

    Returns
    ----------
    mark: str
        中身の印

    Raises
    ----------
    ValueError
        読めないファイルの場合
    """
    try:
        mark = "-".join(path_version(place) for place in (source, *beside))
    except PermissionError as error:
        name = Path(error.filename or source).name
        raise ValueError(UNREADABLE_FILE.format(name=name)) from error

    return mark


def data_mark(
    bundle: ml_inference.Bundle, source: Path,
    options: Optional[dict[str, Any]] = None
) -> str:
    """
    評価のデータの中身の印を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    source: Path
        評価のデータの場所
    options: Optional[dict[str, Any]] = None
        読み込みの設定 (画像を塗り分けるモデルの, 領域のフォルダの場所を読む)

    Returns
    ----------
    mark: str
        ファイルかフォルダの中身の印

    Raises
    ----------
    ValueError
        表の推論パッケージにフォルダを渡されたか, 画像と領域のフォルダが決まら
        ないか, 読めないファイルの場合
    """
    # 表の推論パッケージは推論と同じ文でフォルダを断る. 印を取るために, 中の
    # ファイルを全て読む前に
    if source.is_dir() and bundle.kind in TABLE_KINDS:
        load_source(bundle, source)
    mark = folders_mark(source, folders_beside(bundle, source, options))

    return mark


def current_mark(path: str) -> str:
    """
    推論パッケージの今の中身の印を, 要るときだけ中身を読んで返す関数

    ファイルの大きさと更新時刻が前に読んだときと同じなら, 前の印を返す. 一覧の
    ように何度も呼ぶ所で, 重みの全体を毎回読まないため

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    mark: str
        bundle_mark の値

    Raises
    ----------
    OSError, ValueError など
        推論パッケージか重みを読めない場合
    """
    known = MARKS.get(path)
    if known is not None and known[0] == bundle_stamp(path, known[1]):
        return known[2]
    weights = weights_of(read_bundle(path))
    if weights is not None and not weights.is_file():
        raise FileNotFoundError(weights)
    # (読んでいる間に書き換わったら次に読み直すように, 目印を先に取る)
    stamp = bundle_stamp(path, weights)
    mark = bundle_mark(Path(path), weights)
    MARKS[path] = (stamp, weights, mark)

    return mark


def steady_bundle(path: str) -> tuple[ml_inference.Bundle, str]:
    """
    推論パッケージを開き, 開いたものと同じ中身の印と一緒に返す関数

    開いてから印を取るまでに作り直されると, 新しい中身の番号に古いモデルの
    結果が残り, 測り直しても直らなくなるため

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    opened: tuple[ml_inference.Bundle, str]
        推論パッケージと, 中身の印 (bundle_mark)

    Raises
    ----------
    ValueError
        開き直すたびに中身が変わる場合
    """
    for _ in range(OPEN_TRIES):
        bundle = open_bundle(path)
        mark = bundle_mark(Path(path), weights_of(bundle))
        # (中身が変わっていなければ, キャッシュした同じものが返る)
        if open_bundle(path) is bundle:
            return bundle, mark
    raise ValueError(REBUILT)


def recipe_steps(bundle: ml_inference.Bundle) -> list[dict[str, Any]]:
    """
    推論パッケージの前処理の手順を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    steps: list[dict[str, Any]]
        手順 (前処理の無い推論パッケージなら空)
    """
    recipe = getattr(bundle.dataset, "recipe", None) or {}
    steps = list(recipe.get("steps") or [])

    return steps


def missing_columns(
    bundle: ml_inference.Bundle, error: Exception
) -> Optional[str]:
    """
    モデルが使う列が足りないという ML-EDA の失敗から, 評価のデータに無い列の
    名前を読む関数

    元の文は前処理の手順の名前や, 前の行の値から作った列の名前を含み, 使う人
    にはどの列を足せばよいかが分からないので, 元の列の名前で書き直すため

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    error: Exception
        測るときに起きた失敗

    Returns
    ----------
    names: Optional[str]
        「, 」でつないだ列の名前 (列が足りない失敗でなければ None)
    """
    text = str(error)
    found = next((
        matched for matched in (form.fullmatch(text) for form in ABSENT_FORMS)
        if matched is not None
    ), None)
    if found is None:
        return None
    # 前の行の値から作った列 (x_lag1 や x_mean7_gap2) は, 元の列の名前にする
    shifted = "|".join(
        re.escape(str(column)) for step in recipe_steps(bundle)
        if step.get("op") == "lag" for column in step.get("columns") or []
    )
    made = re.compile(rf"({shifted})_(?:lag\d+|mean\d+(?:_gap\d+)?)")
    names = ", ".join(dict.fromkeys(
        made.sub(r"\1", name) if made.fullmatch(name) else name
        for name in found["names"].split(", ")
    ))

    return names


@contextlib.contextmanager
def naming_columns(bundle: ml_inference.Bundle) -> Iterator[None]:
    """
    モデルが使う列が足りずに失敗したら, 無い列の名前を挙げた文にする関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    iterator: Iterator[None]
        評価のデータに前処理をかけている間

    Raises
    ----------
    ValueError
        列が足りない場合 (他の失敗は, そのまま投げ直す)
    """
    try:
        yield
    except ValueError as error:
        names = missing_columns(bundle, error)
        if names is None:
            raise
        raise ValueError(MISSING_COLUMNS.format(names=names)) from error


def check_set_aside(bundle: ml_inference.Bundle) -> None:
    """
    問題のデータから取り分けた行で, 推論パッケージを正しく測れるかを確かめる
    関数

    抜き出した行でも予測はできてしまい, 黙って違う値になる場合を断る

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        前後の行の値を使うモデルの場合
    """
    # (重複を除く手順は, 過去の値の列を作るモデルでなければ推論ではかけない
    # ので, 取り分けた行に重複があっても自分の値で予測する)
    if any(step["op"] in ROW_ORDER_OPS for step in recipe_steps(bundle)):
        raise ValueError(ASIDE_MODEL)


def measure_model(
    store: Store, entry: dict[str, Any], bundle: ml_inference.Bundle,
    mark: str, basis: Basis, set_aside: bool
) -> Found:
    """
    推論パッケージを測る関数

    Parameters
    ----------
    store: Store
        保存場所
    entry: dict[str, Any]
        推論パッケージの登録
    bundle: ml_inference.Bundle
        推論パッケージ
    mark: str
        推論パッケージの中身の印 (steady_bundle の値)
    basis: Basis
        測り方の設定
    set_aside: bool
        問題のデータから取り分けた評価の行か

    Returns
    ----------
    found: Found
        番号と, ml_quest.measured の値

    Raises
    ----------
    ValueError
        測れない場合と, 測っている間に推論パッケージが作り直された場合
    """
    # (同じ評価を取り分けた行でないとして測った結果も, 使い回さずに断る)
    if set_aside:
        check_set_aside(bundle)
    identity = {
        "kind": "bundle", "bundle_id": entry["id"], "bundle_mark": mark
    }

    def make() -> dict[str, Any]:
        # 期間は比べる相手によらずに選ぶ. 相手を測れなくてもこの結果を返せて,
        # 後で別の相手と比べるときにも使えるため
        period = None
        with naming_columns(bundle):
            if basis.moving:
                period = ml_inference.recent_period(
                    [bundle], basis.source, basis.options
                )
            # (目的変数が複数あって 1 つを選んでいなければ, 全てで測る)
            target = basis.targets[0] if len(basis.targets) == 1 else None
            names = metrics_of(basis.evaluation)
            arguments = {
                **basis.arguments(),
                "positive": class_word(bundle, basis.positive),
            }
            if basis.decision is None:
                counted = ml_inference.measure_bundle(
                    bundle, basis.source, names, target=target,
                    period=period, **arguments
                )
            else:
                counted = measure_decided(
                    bundle, basis.source, names, basis.decision, target,
                    **arguments
                )
        if bundle_mark(Path(entry["path"]), weights_of(bundle)) != mark:
            raise ValueError(REBUILT)
        subject = {**identity, "name": entry.get("name")}
        if period is not None:
            subject["period"] = period_record(period)
        if basis.decision is not None:
            subject["limits"] = rule_limits(basis.decision)
        if is_mask(bundle):
            subject[CLASSES] = mask_classes(bundle)
        content = content_of(
            basis, subject, counted, counted["learned_checked"]
        )

        return content

    found = measured_once(store, basis, identity, make)

    return found


def rival_metrics(basis: Basis) -> list[str]:
    """
    今のやり方と簡単なやり方で測る指標を返す関数

    Parameters
    ----------
    basis: Basis
        測り方の設定

    Returns
    ----------
    names: list[str]
        指標の名前. 分類の答えはクラスだけなので loss を除く. 守る線の loss
        は, 測れなかった指標として結果に残る

    Raises
    ----------
    ValueError
        主な項目が loss の場合
    """
    names = metrics_of(basis.evaluation)
    if names[0] == CHANCE_METRIC:
        raise ValueError(CLASS_ONLY.format(
            name=ml_quest.METRIC_NAMES[CHANCE_METRIC]
        ))
    names = [name for name in names if name != CHANCE_METRIC]

    return names


def measure_simple(
    store: Store, bundle: ml_inference.Bundle, basis: Basis,
    spec: dict[str, Any], rows: int
) -> list[Found]:
    """
    簡単なやり方 (学習用のデータの平均や一番多い種類をいつも答える) を, 候補
    ごとに測る関数

    一番手強い候補は, モデルが測れた件によって変わる. ここでは選ばずに全て
    残し, 比べるときに選ぶ (hardest)

    Parameters
    ----------
    store: Store
        保存場所
    bundle: ml_inference.Bundle
        推論パッケージ
    basis: Basis
        測り方の設定
    spec: dict[str, Any]
        比べる相手 (rivals.rival_spec の値)
    rows: int
        評価のデータの行の数

    Returns
    ----------
    found: list[Found]
        候補 (平均と中央値など) ごとの, 番号と ml_quest.measured の値

    Raises
    ----------
    ValueError
        測れない場合
    """
    names = rival_metrics(basis)
    if spec["broken"]:
        raise ValueError(BROKEN)
    if not spec["answers"]:
        raise ValueError(NO_UNIT if spec["unrestored"] else NO_SIMPLE)
    written = written_names(bundle)

    def measure_one(name: str, answer: Any) -> Found:
        # 番号は, データに書いてある名前に戻した答えから決める. 学習のときの
        # 番号のままだと, 0 が別のクラスを指すモデルの結果を返してしまう
        identity = {"kind": "simple", "name": name, "answer": answer,
                    "unrestored": spec["unrestored"]}

        def make() -> dict[str, Any]:
            counted = ml_inference.measure_answers(
                basis.source, [answer] * rows, names, basis.targets[0],
                **basis.arguments()
            )
            content = content_of(basis, identity, counted, None)

            return content

        return measured_once(store, basis, identity, make)

    found = []
    for item in spec["answers"]:
        label = label_text(item["answer"])
        answer = written.get(label, item["answer"])
        found.append(measure_one(
            # (名前の中の番号も, 書いてある名前にする)
            str(item["name"]).replace(f"「{label}」", f"「{answer}」"), answer
        ))

    return found


def hardest(found: list[Found]) -> Found:
    """
    主な項目の値が一番良い結果を選ぶ関数

    Parameters
    ----------
    found: list[Found]
        同じ件で測った結果 (1 つ以上)

    Returns
    ----------
    chosen: Found
        一番良い結果 (同じなら先のもの)

    Raises
    ----------
    ValueError
        どの結果にも値が無い場合
    """
    mains = [content["metrics"][0] for _, content in found]
    places = [place for place, main in enumerate(mains)
              if main["value"] is not None]
    if not places:
        raise ValueError(mains[0]["reason"])
    sign = -1 if mains[0]["better"] == "higher" else 1
    chosen = found[min(places,
                       key=lambda place: sign * mains[place]["value"])]

    return chosen


def current_plan(
    entry: dict[str, Any], bundle: ml_inference.Bundle,
    spec: dict[str, Any], set_aside: bool, moving: bool = False
) -> dict[str, Any]:
    """
    今のやり方の決まりを, 評価のデータから作れるときだけ返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    bundle: ml_inference.Bundle
        推論パッケージ
    spec: dict[str, Any]
        比べる相手 (rivals.rival_spec の値)
    set_aside: bool
        問題のデータから取り分けた評価の行か
    moving: bool = False
        期間で測るか (予測を出す時点で分かっている値から作れる)

    Returns
    ----------
    rule: dict[str, Any]
        今のやり方の決まり (rivals.current_rule の値)

    Raises
    ----------
    ValueError
        今のやり方が分からないか, 評価のデータから作れない場合
    """
    rule: Optional[dict[str, Any]] = spec["current"]
    if rule is not None:
        # 答えの日の行から作ると, 決める日には分からない値を使うことになる
        if lead_step(bundle) is not None and not moving:
            raise ValueError(LEAD_CURRENT)
        # 抜けた期があっても平均は残った行だけで求まり, 違う値になる
        if set_aside and rule.get("type") in PAST_TYPES:
            raise ValueError(ASIDE_CURRENT)
        return rule

    # 決まりにできなかった理由
    if spec["broken"]:
        raise ValueError(BROKEN)
    if spec["question"]:
        raise ValueError(UNANSWERED.format(question=spec["question"]))
    problem = linked_problem(entry)
    if problem is None:
        raise ValueError(
            LOST_PROBLEM if isinstance(entry.get("problem"), str)
            else NO_PROBLEM
        )
    if not has_current(problem):
        raise ValueError(NOT_ASKED)
    raise ValueError(
        CLASS_CURRENT if bundle.task == "classification" else NO_TIME
    )


def current_answers(basis: Basis, rule: dict[str, Any]) -> Any:
    """
    今のやり方の決まりを, measure_answers に渡す答えにする関数

    Parameters
    ----------
    basis: Basis
        測り方の設定
    rule: dict[str, Any]
        今のやり方の決まり (クラスはデータに書いてある名前)

    Returns
    ----------
    answers: Any
        量は決まりのまま (値は ML-Inference が作る). 分類は, 行ごとのクラス
        の並び (作れない行は None)

    Raises
    ----------
    ValueError
        今のやり方の列が無い場合
    """
    if "positive" not in rule:
        return rule
    frame = evaluation_rows(basis.source, basis.options).frame
    values = class_current(frame, rule)
    if values is None:
        raise ValueError(NO_COLUMN.format(name=rule["column"]))
    answers = values.tolist()

    return answers


def measure_current(
    store: Store, entry: dict[str, Any], bundle: ml_inference.Bundle,
    basis: Basis, spec: dict[str, Any], set_aside: bool
) -> Found:
    """
    今のやり方を測る関数

    Parameters
    ----------
    store: Store
        保存場所
    entry: dict[str, Any]
        推論パッケージの登録
    bundle: ml_inference.Bundle
        推論パッケージ
    basis: Basis
        測り方の設定
    spec: dict[str, Any]
        比べる相手 (rivals.rival_spec の値)
    set_aside: bool
        問題のデータから取り分けた評価の行か

    Returns
    ----------
    found: Found
        番号と, ml_quest.measured の値

    Raises
    ----------
    ValueError
        今のやり方が分からないか, 評価のデータから作れないか, 測れない場合
    """
    rule = current_plan(entry, bundle, spec, set_aside)
    if "positive" in rule:
        written = written_names(bundle)
        rule = {**rule, **{key: written.get(rule[key], rule[key])
                           for key in ("positive", "other")}}
    names = rival_metrics(basis)
    identity = {"kind": "current", "name": spec["current_name"], "rule": rule}

    def make() -> dict[str, Any]:
        counted = ml_inference.measure_answers(
            basis.source, current_answers(basis, rule), names,
            basis.targets[0], **basis.arguments()
        )
        if not counted["items"]:
            raise ValueError(NO_CURRENT_ROWS)
        content = content_of(basis, identity, counted, None)

        return content

    found = measured_once(store, basis, identity, make)

    return found


def require_same_setting(
    first: dict[str, Any], second: dict[str, Any]
) -> None:
    """
    2 つの結果が, 評価の形に無い設定も同じ測り方かを確かめる関数

    評価とデータのバージョンが同じかは ML-Quest が確かめる. まとまりの列は,
    片方にだけあれば ML-Quest がそれを使うので見ない

    Parameters
    ----------
    first: dict[str, Any]
        測った結果
    second: dict[str, Any]
        比べる測った結果

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        正解の列, 陽性のクラス, 件を見分ける列, 数え方のバージョンのどれかが
        違う場合と, 期間で測ったのに予測するものか期間の区切りが違う場合と,
        画像を塗り分ける 2 つのモデルで, 数える画素が違う場合
    """
    readings = [item["subject"].get("reading") or {}
                for item in (first, second)]
    if readings[0].get("counting") != readings[1].get("counting"):
        raise ValueError(OLD_COUNTING)
    reason = period_mismatch(first, second) or mask_mismatch(first, second)
    if reason is not None:
        raise ValueError(reason)
    for key, name in SAME_SETTINGS.items():
        if readings[0].get(key) != readings[1].get(key):
            raise ValueError(OTHER_SETTING.format(name=name))


def aligned(
    rival: dict[str, Any], result: dict[str, Any]
) -> dict[str, Any]:
    """
    比べる相手の結果を, モデルが測れた件だけにそろえる関数

    モデルは, 学習に使った件と予測できなかった件を除いて測る. 相手はその件
    も測れるので, 残した値のまま並べると, 違う件の値を比べてしまう. 残した
    結果は変えずに, 相手を選ぶとき, 線と比べるとき, 差を出すとき, 値を返す
    ときの全てで, この関数の値を使う

    Parameters
    ----------
    rival: dict[str, Any]
        比べる相手を測った結果
    result: dict[str, Any]
        モデルを測った結果

    Returns
    ----------
    content: dict[str, Any]
        両方で測れた件だけの ml_quest.measured の値. left_out の failed は,
        モデルが測れた件のうち, 相手が答えを作れなかった件の数

    Raises
    ----------
    ValueError
        評価, 評価のデータ, 測り方の設定, 期間のどれかが違う結果の場合
    """
    require_same(result, rival)
    require_same_setting(result, rival)
    # (まとまりは期間の最後から区切るので, 期間が違うと, 同じ件が別のまとまりに
    # 入る)
    if not is_same_period(result, rival):
        raise ValueError(OTHER_SETTING.format(name="期間"))
    names = {item["id"] for item in result["items"]}
    items = [item for item in rival["items"] if item["id"] in names]
    content: dict[str, Any] = ml_quest.measured(
        rival["evaluation"], rival["subject"], items, rival["unit"],
        rival["measured_at"], rival["data_version"],
        {"failed": len(names) - len(items)}, rival["learned_checked"]
    )

    return content


def table_rows(content: dict[str, Any]) -> int:
    """
    測った評価の表の, 行の数を返す関数

    Parameters
    ----------
    content: dict[str, Any]
        測った結果 (aligned でそろえる前の値)

    Returns
    ----------
    rows: int
        数えた件と, 数えなかった件を合わせた数
    """
    rows: int = len(content["items"]) + sum(content["left_out"].values())

    return rows


def eased_by(before: float, after: float, better: str) -> float:
    """
    残った行で, 値が良くなった分を返す関数

    Parameters
    ----------
    before: float
        全ての行での値
    after: float
        残った行での値
    better: str
        指標の向き (lower か higher)

    Returns
    ----------
    eased: float
        良くなった分. 悪くなったか同じなら 0
    """
    # (足す順の違いで, 同じ値がわずかにずれることがある)
    if math.isclose(after, before, rel_tol=1e-9, abs_tol=1e-12):
        return 0.0
    gain = after - before if better == "higher" else before - after
    eased = max(gain, 0.0)

    return eased


def eased_gap(
    result: dict[str, Any], other: dict[str, Any],
    current: Optional[dict[str, Any]], every: dict[str, Any],
    every_current: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    前のモデルと今のやり方の差が, 残った行で良くなった分を調べる関数

    Parameters
    ----------
    result: dict[str, Any]
        モデルを測った結果
    other: dict[str, Any]
        前のモデルを, 同じ評価のデータで測った結果
    current: Optional[dict[str, Any]]
        今のやり方を, 同じ評価のデータで測った結果
    every: dict[str, Any]
        前のモデルを, 行を外す前の評価のデータで測った結果
    every_current: Optional[dict[str, Any]]
        今のやり方を, 行を外す前の評価のデータで測った結果

    Returns
    ----------
    gap: Optional[dict[str, Any]]
        主な項目の差 (前のモデル - 今のやり方) の whole (全ての行), rest (残っ
        た行), eased (残った行で良くなった分). 今のやり方を測れないか, 差を
        求められなければ None
    """
    if current is None or every_current is None:
        return None
    main = result["metrics"][0]
    try:
        require_same_setting(every, every_current)
        gaps = [
            ml_quest.difference(*pair, main["name"], main["form"]).value
            for pair in (
                (every, every_current),
                (aligned(other, result), aligned(current, result)),
            )
        ]
    except ValueError:
        # (前の結果の番号を渡されて, 測り方が違うとき)
        return None
    if gaps[0] is None or gaps[1] is None:
        return None
    gap = {
        "whole": gaps[0], "rest": gaps[1],
        "eased": eased_by(gaps[0], gaps[1], main["better"]),
    }

    return gap


def left_out_effect(
    result: dict[str, Any], others: Sequence[Optional[dict[str, Any]]],
    wholes: Sequence[Optional[dict[str, Any]]], left_out: int
) -> Optional[dict[str, Any]]:
    """
    行を外したことで, 残った行がやさしい行に偏ったかを, 前のモデルの値で調べる
    関数

    正解を直した行や学習に使った行を外すと, 残った行の値は全ての行の値とは違っ
    てくる. 前のモデルと今のやり方は外す前の行でも測れるので, その値と差の変わ
    り方で偏りが分かる. 前のモデルを測れないか, 外す前の結果の行の数が合わなけ
    れば, 偏りは分からないものとして返す

    Parameters
    ----------
    result: dict[str, Any]
        モデルを測った結果
    others: Sequence[Optional[dict[str, Any]]]
        前のモデルと今のやり方を, 同じ評価のデータで測った結果 (渡されないか,
        測れなければ None)
    wholes: Sequence[Optional[dict[str, Any]]]
        前のモデルと今のやり方を, 行を外す前の評価のデータで測った結果 (渡さ
        れないか, 測れなければ None)
    left_out: int
        評価のデータを書くときに外した行の数 (外していなければ 0)

    Returns
    ----------
    effect: Optional[dict[str, Any]]
        外した行が無く, 外す前の結果の行の数も合っていれば None. ほかは次の
        項目

        - count: 外した行の数 (モデルが学習に使った件と, 予測できなかった件
          も数える)
        - metrics: 主な項目と守る線の順の, name, better, whole (全ての行で
          の前のモデルの値), rest (残った行での値), eased (残った行で良く
          なった分). 偏りを確かめられなければ None
        - gap: 今のやり方との差の偏り (eased_gap の値)
    """
    other, current = others
    if other is not None:
        # (期間の長さの違いを, 外した行と取り違えないように)
        result, other = same_period(result, other)
        current = None if current is None else cut_like(current, result)
    lost = result["left_out"]
    count = left_out + lost["learned"] + lost["failed"]
    every, every_current = wholes if left_out else (other, current)
    # (外した後の表の結果を渡されると, 前後が同じ値になり, 偏りが無いように
    # 見える)
    whole_rows = table_rows(result) + left_out
    strayed = any(one is not None and table_rows(one) != whole_rows
                  for one in wholes)
    if not count and not strayed:
        return None
    effect: dict[str, Any] = {"count": count, "metrics": None, "gap": None}
    if strayed or other is None or every is None:
        return effect
    try:
        require_same_setting(every, other)
        kept = aligned(other, result)
        pairs = list(zip(every["metrics"], kept["metrics"], strict=True))
        gap = eased_gap(result, other, current, every, every_current)
    except ValueError:
        # (前の結果の番号を渡されて, 測り方が違うとき)
        return effect
    if any(one["value"] is None for pair in pairs for one in pair):
        return effect
    metrics = [
        {
            "name": before["name"], "better": before["better"],
            "whole": before["value"], "rest": after["value"],
            "eased": eased_by(before["value"], after["value"],
                              before["better"]),
        }
        for before, after in pairs
    ]
    effect.update(metrics=metrics, gap=gap)

    return effect


def effect_use(
    question: Optional[dict[str, Any]], current: Optional[dict[str, Any]]
) -> Optional[str]:
    """
    残った行の偏りを, どう決める答えに使うかを返す関数

    Parameters
    ----------
    question: Optional[dict[str, Any]]
        問い (無ければ None)
    current: Optional[dict[str, Any]]
        今のやり方を測った結果 (測れなければ None)

    Returns
    ----------
    use: Optional[str]
        「使ってよいか」の問いを, 使ってよい線に届いたかで決めるなら line,
        今のやり方との差で決めるなら current (守る線はどちらでも見る).
        どちらも無ければ, 簡単なやり方と比べて良くても「条件付き」までで,
        偏りは答えを変えないので None
    """
    if question is None or question["kind"] != "usable":
        return None
    if question.get("line") is not None:
        return "line"
    use = None if current is None else "current"

    return use


def raised(line: float, metric: dict[str, Any]) -> float:
    """
    残った行で良くなった分だけ, 線を届きにくいほうへ動かす関数

    測った値と幅を同じだけ悪いほうへ動かすのと, 同じ答えになる

    Parameters
    ----------
    line: float
        線
    metric: dict[str, Any]
        left_out_effect の metrics の 1 つ

    Returns
    ----------
    moved: float
        動かした線
    """
    sign = 1 if metric["better"] == "higher" else -1
    moved = line + sign * float(metric["eased"])

    return moved


def beats_current(
    result: dict[str, Any], current: dict[str, Any], eased: float
) -> bool:
    """
    差の幅を, 残った行で良くなった分だけ悪いほうへ動かしても, 今のやり方より
    良いと言えるかを返す関数

    Parameters
    ----------
    result: dict[str, Any]
        モデルを測った結果
    current: dict[str, Any]
        今のやり方を測った結果 (aligned の値)
    eased: float
        前のモデルと今のやり方の差が, 残った行で良くなった分

    Returns
    ----------
    better: bool
        動かした幅が全て, 今のやり方より良い側にあるか
    """
    main = result["metrics"][0]
    gap = ml_quest.difference(result, current, main["name"], main["form"])
    if main["better"] == "higher":
        better = gap.low is not None and gap.low - eased > 0
    else:
        better = gap.high is not None and gap.high + eased < 0

    return better


def doubt_of(
    result: dict[str, Any], line: Optional[float],
    current: Optional[dict[str, Any]], simple: Optional[dict[str, Any]],
    effect: Optional[dict[str, Any]]
) -> Optional[str]:
    """
    使ってよいと言えても, 残った行の偏りのために言い切れない理由を返す関数

    線があれば線に届いたかを, 無ければ今のやり方との差を, 良くなった分だけ
    厳しく見る. 守る線は, その守る項目が良くなった分だけ厳しく見る

    Parameters
    ----------
    result: dict[str, Any]
        モデルを測った結果 (使ってよいと答えるもの)
    line: Optional[float]
        使ってよい線
    current: Optional[dict[str, Any]]
        今のやり方を測った結果 (aligned の値)
    simple: Optional[dict[str, Any]]
        簡単なやり方を測った結果 (aligned の値). 渡さないと, 線に届いても
        「使ってよい」と答えないので, 偏っているように見える
    effect: Optional[dict[str, Any]]
        left_out_effect の値

    Returns
    ----------
    doubt: Optional[str]
        理由の文. 言い切れれば None
    """
    if effect is None:
        return None
    if effect["metrics"] is None:
        return UNCHECKED_GAP if line is None else UNCHECKED_ROWS
    main, *guards = result["metrics"]
    first, *others = effect["metrics"]
    strict = {**result, "metrics": [main, *(
        {**guard, "line": raised(guard["line"], metric)}
        for guard, metric in zip(guards, others, strict=True)
    )]}
    usable = ml_quest.judge_usable(
        strict, None if line is None else raised(line, first), current, simple
    )
    if usable.level != "good":
        return EASIER_ROWS
    if line is not None or current is None:
        return None
    if effect["gap"] is None:
        return UNCHECKED_GAP
    if beats_current(result, current, effect["gap"]["eased"]):
        return None

    return EASIER_GAP


def judge(
    question: dict[str, Any], result: dict[str, Any],
    current: Optional[dict[str, Any]] = None,
    simple: Optional[dict[str, Any]] = None,
    other: Optional[dict[str, Any]] = None,
    effect: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """
    測った結果から, 問いの答えを求める関数

    Parameters
    ----------
    question: dict[str, Any]
        問い (ML-Quest の theme_of の question の形)
    result: dict[str, Any]
        測った結果
    current: Optional[dict[str, Any]] = None
        今のやり方を測った結果 (aligned の値)
    simple: Optional[dict[str, Any]] = None
        簡単なやり方を測った結果 (aligned の値のうち, 一番手強いもの)
    other: Optional[dict[str, Any]] = None
        「どれにするか」で比べる相手を測った結果
    effect: Optional[dict[str, Any]] = None
        行を外したことの響き (left_out_effect の値). 残った行の偏りを控えめに
        見ると, 線に届いたか今のやり方より良いと言い切れないなら, 「使って
        よい」を「条件付き」までにする

    Returns
    ----------
    answer: dict[str, Any]
        kind (問い方) と reasons, missing, limits. 「使ってよいか」は level
        と label, 「どれにするか」は answer (first が result, second が
        other) と gap (主な項目の差と信頼区間. result - other)

    Raises
    ----------
    ValueError
        答えの無い問い方か, 比べられない結果か, 比べる相手が無い場合
    """
    kind = question["kind"]
    if kind == "describe":
        raise ValueError(NO_ANSWER)
    if kind == "choose":
        if other is None:
            raise ValueError(NO_RIVAL.format(what="答えを出せません"))
        require_same_setting(result, other)
        choice = ml_quest.judge_choice(*same_period(result, other),
                                       question.get("margin"))
        return {"kind": kind, **asdict(choice),
                "limits": [*choice.limits, *narrow_notes(result),
                           *renamed_notes(result, other)]}
    usable = ml_quest.judge_usable(
        result, question.get("line"), current, simple
    )
    if usable.level == "good":
        doubt = doubt_of(
            result, question.get("line"), current, simple, effect
        )
        if doubt is not None:
            usable = replace(usable, level="unclear",
                             reasons=[*usable.reasons, doubt])
    answer = {"kind": kind, "label": usable.label(), **asdict(usable),
              "limits": [*usable.limits, *narrow_notes(result)]}

    return answer


def gap_between(
    result: dict[str, Any], other: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """
    比べる相手との, 主な項目の差と信頼区間を求める関数

    「使ってよいか」の答えは今のやり方か簡単なやり方と比べて決めるので, 前の
    モデルから良くなったかは答えに出てこない. 問い方によらず見せられるよう
    に, 答えとは別に求める

    Parameters
    ----------
    result: dict[str, Any]
        測った結果
    other: Optional[dict[str, Any]]
        比べる相手を測った結果 (測れなかったなら None)

    Returns
    ----------
    gap: dict[str, Any]
        差 (result - other) と信頼区間 (ml_quest.difference の値. count は
        両方で測れた件の数) と, 同じ件での双方の値 (measurement が result,
        other が other) と, 差を求めた期間 (period. periods.shared_period の
        値) と, 知らせる文 (notes). 差だけが分かって信頼区間を出せなければ,
        low と high が None で reason に理由

    Raises
    ----------
    ValueError
        比べる相手が無いか, 違う測り方の結果か, 差を求められない場合
    """
    if other is None:
        raise ValueError(NO_RIVAL.format(what="差を求められません"))
    # それぞれの全ての件の値を並べると, 差と逆に読めることがある
    mine, rival = same_period(result, other)
    first, second = aligned(mine, rival), aligned(rival, mine)
    main = first["metrics"][0]
    interval = ml_quest.difference(first, second, main["name"], main["form"])
    if interval.value is None:
        raise ValueError(interval.reason)
    gap = {
        **asdict(interval), "measurement": main["value"],
        "other": second["metrics"][0]["value"],
        "period": shared_period(first, second),
        "notes": [note for content, note in (
            (result, UNCHECKED_RESULT), (other, UNCHECKED_OTHER)
        ) if content["learned_checked"] is False] + narrow_notes(first)
        + renamed_notes(first, second),
    }

    return gap


def notes_of(content: dict[str, Any], set_aside: bool) -> list[str]:
    """
    測った結果に添えて知らせる文を返す関数

    Parameters
    ----------
    content: dict[str, Any]
        測った結果 (今のやり方と簡単なやり方は aligned の値)
    set_aside: bool
        問題のデータから取り分けた評価の行か

    Returns
    ----------
    notes: list[str]
        知らせる文. 取り分けた行は正解を分けた後の値で書いてあると分かって
        いるので, 正解の読み方は知らせず, 当たりのクラスの読み方だけを知らせ
        る
    """
    subject = content["subject"]
    decision = (subject.get("reading") or {}).get("decision")
    # (今のやり方と簡単なやり方の答えは, 損得で決めていない)
    notes = [rule_note(decision)] if (
        decision is not None and subject.get("kind") == "bundle"
    ) else []
    if subject.get("split_target"):
        reading = subject["reading"]
        name, positive = "、".join(reading["targets"]), reading["positive"]
        if positive is not None:
            text = ASIDE_CLASS_NOTE if set_aside else SPLIT_CLASS_NOTE
            notes.append((text + OTHER_CLASS_NOTE).format(
                name=name, positive=positive
            ))
        elif not set_aside:
            notes.append(SPLIT_NOTE.format(name=name))
    failed = content["left_out"]["failed"]
    if subject.get("kind") != "bundle" and failed:
        notes.append(PART_NOTE.format(
            total=len(content["items"]) + failed, count=failed,
            unit=content["unit"]
        ))
    if subject.get("unrestored"):
        notes.append(UNIT_NOTE.format(
            names="、".join(f"「{name}」" for name in subject["unrestored"]),
            where="評価のデータ"
        ))
    notes += past_notes(content) + uncounted_notes(content)

    return notes
