"""
推論の結果を正解と比べるときの比べる相手

学習・評価の段階の判定と同じ相手 (学習用のデータから作った, 常に同じ値
を返すモデルと, 今のやり方) を, 元の実験の評価の表と, つないだ問題の今のやり方から決める.
相手の選び方と名前は ml_quest.verdict と同じにする
"""

import logging
import math
import re
from pathlib import Path
from typing import Any, Optional

import ml_inference
import ml_quest
import numpy as np
import pandas as pd
from ml_inference.predict import inverse_column
from ml_quest.problem import applies
from ml_quest.questions import BY_ID
from ml_quest.verdict import (
    DECISION_EVALUATIONS,
    KIND_NAMES,
    UNTESTED_EVALUATION,
    VERDICT_EVALUATIONS,
    MetricRow,
    accuracy_upper,
    has_current_row,
    judge_column,
    judged_tables,
)
from ml_quest.verdict_files import (
    EVALUATIONS_DIR,
    load_evaluations,
    verdict_file_paths,
)

from ml_provide.class_words import (
    WordedBundle,
    label_text,
    positive_class,
    rebuilt_steps,
    worded_rivals,
)
from ml_provide.metric_table import (
    AMOUNT_METRIC,
    CLASS_METRIC,
    NAMED_AMOUNTS,
    metric_name,
)
from ml_provide.problem_files import SHAPE_ERRORS, linked_problem
from ml_provide.result_verdicts import traced_run
from ml_provide.store import Store

LOGGER = logging.getLogger(__name__)

# 列ごとのずれの表の名前. 判定の表と損の差の表には値の単位が書いていないので,
# 同じ実験のこの表で見分ける (単位は実験ごとに 1 つ)
TARGET_ERRORS = "target_errors_{split}"

# 学習用の値を常に返すモデルの名前 (ML-Quest の学習のスクリプトが評価の
# 表に書く名前. 量は返す値を有効数字 4 桁で, 分類はクラスを「」で囲む)
AMOUNT_NAME = re.compile(
    r"常に(?:列ごとの)?(?P<label>平均値|中央値|最頻値) "
    r"\((?P<answer>[^()]+)\) を返すモデル"
)
CLASS_NAME = re.compile(r"常に「(?P<answer>.+)」を返すモデル")

# 目的の値を対数にして学習しても, 戻せば元の値のものになる相手. 順番と
# 等しさは対数にしても変わらない. 平均は, 戻しても元の値の平均にならない
CURVE_LABELS = frozenset({"中央値", "最頻値"})

# 元の単位に戻せずに外した相手を知らせる文. 外した相手の方が手強いことがある
# ので, 黙って外さない. 学習のときの評価では比べているので, どのデータで比べて
# いないか (where) も書く
UNIT_NOTE = (
    "目的の値を対数などに変えて学習しているので、{names}は元の単位に戻せず、"
    "{where}では比べていません。"
)

# 量を決める型の損の差の表で, 学習用の分位点を常に答える相手の名前 (ML-Quest
# の学習のスクリプトが書く名前. 答える値は有効数字 4 桁. 丸めない値は行の
# trivial_answer)
QUANTILE_NAME = re.compile(
    r"常に学習用データの (?P<percent>[0-9]+)% 分位点 \((?P<answer>[^()]+)\) "
    r"を答える場合"
)

# 判定の表と損の差の表の相手の行の種類 (trivial_kind. ML-Quest の学習の
# スクリプトが書く) のうち, 推論パッケージに無いモデルで, 推論の段階で数え
# 直せない種類 (微調整の前のモデルと, 既製の特徴の上に頭だけ学習したモデル)
# と, 今のやり方の種類
UNCOUNTED_KINDS = frozenset({"before", "head"})
CURRENT_KIND = "current"

# 種類の無い前の行で, 推論の段階で数え直せない相手と確かに分かる名前の
# 始まり (ML-Quest の学習のスクリプトが書く, 微調整の前のモデルと, 既製の
# 特徴の上に頭だけ学習したモデルの名前)
UNCOUNTED_HEADS = (
    "微調整の前の既製のモデル (", "既製の特徴の上に頭だけ学習したモデル (",
)

# 今のやり方の名前 (学習のスクリプトと同じ「今のやり方 (<名前>)」) と,
# 比べる相手を答えていない問題の名前 (呼び方は ML-Quest の判定の文と同じ物)
DEFAULT_CURRENT = KIND_NAMES["current"]
CURRENT_NAME = DEFAULT_CURRENT + " ({name})"

# 元のデータセットのテスト用の分割の結果に足す, 今のやり方の値の列 (分割には
# 前処理で落とした列が無いので, 元のデータから作る)
CURRENT_COLUMN = "current_method"

# 今のやり方と比べられない理由 (「今のやり方とは、<理由>ので比べていません」と
# 続ける)
ABSENT_COLUMN = "渡した表に「{column}」の列が無い"
ABSENT_VALUES = "渡した表から今のやり方の値を作れない"
ABSENT_SOURCE = "元のデータから今のやり方の値を作れない"
ABSENT_CHANGED = "元のデータが学習のときから変わっている"
ABSENT_MISSING = "問題の設定の元のデータが見つからない"
ABSENT_ROWS = "正解と比べる行に今のやり方の値が無い"
ABSENT_TRUTH = "学習のときの目的変数の値が元のデータの値と違う"
ABSENT_TIME = "前の期の値を数える時刻の列が分からない"
ABSENT_CLASSES = "当たりのクラスと、そのクラスに回したかの列が決まっていない"
ABSENT_BROKEN = "学習の評価の表を読めない"
ABSENT_LOSS = "見逃しと空振りの損を今のやり方では数えていない"

# 今のやり方と比べるためにすること (GIVE_COLUMN と GIVE_PAST は, 渡した表に
# 値が足りないとき. 今のやり方を列で書いたか, 前の期の値で書いたかで分ける)
GIVE_COLUMN = (
    "今のやり方の値も入っている表を渡すと、今のやり方より良いかを確かめられます。"
)
GIVE_PAST = (
    "時刻の列と前の期の行も入っている表を渡すと、今のやり方より良いかを確かめ"
    "られます。"
)
LEARN_AGAIN = (
    "今のやり方と比べるには、学習のプロジェクトを書き出し直してから、学習し直して"
    "ください。"
)
RESTORE_SOURCE = (
    "問題の設定の元のデータを、学習に使ったときのファイルに戻してから、"
    "推論し直してください。"
)
ABSENT_STEPS = {
    ABSENT_CHANGED: RESTORE_SOURCE,
    ABSENT_MISSING: RESTORE_SOURCE,
    ABSENT_TRUTH: (
        "データの分析の段階で、目的変数の値を変える手順を外してデータセットを"
        "書き出し直してから、学習し直してください。"
    ),
    ABSENT_TIME: "問題の設定で時刻の列を答えてから、推論し直してください。",
    ABSENT_CLASSES: (
        "問題の設定で、当たりのクラスと、そのクラスに回したかの列を答えてから、"
        "推論し直してください。"
    ),
    ABSENT_BROKEN: LEARN_AGAIN,
    ABSENT_LOSS: LEARN_AGAIN,
}

# 今のやり方の問いの場所 (段に分けた問題の最後でない段は段の問い)
CURRENT_KEYS = ("action.current", f"{ml_quest.PART}.current")

# 問題の設定で答えた比べる相手の名前の問いの場所
NAMED_KEY = f"{ml_quest.PART}.baseline"

# 分類の今のやり方の当たりのクラスの問いの場所
POSITIVE_KEY = f"{ml_quest.PART}.positive"

# 今のやり方を書く問い (比べるために答える問いの題を文に出す)
CURRENT_QUESTION = "action.current"

# 行動したかの列の, 行動した値と行動しなかった値 (ML-Quest の学習の
# スクリプトの acted と同じ)
ACTED_YES = ("yes", "y", "true", "1", "はい", "済")
ACTED_NO = ("no", "n", "false", "0", "いいえ", "未")


def trivial_rows(run: Path) -> Optional[list[dict[str, Any]]]:
    """
    実験の評価の表 (trivial_<分割>.json) の行を返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    rows: Optional[list[dict[str, Any]]]
        学習・評価の判定と同じ順 (テスト用, 無ければ検証用) で見つけた
        表の行. 表が無いか読めなければ空. 表の形が崩れていれば None
        (ml_quest.verdict.verdict_of と同じく判定できないとするため)
    """
    folder = run / EVALUATIONS_DIR
    files = verdict_file_paths(folder)
    evaluations = load_evaluations(folder, files) if files else []
    by_name = {evaluation.name: evaluation for evaluation in evaluations}
    for name, split in VERDICT_EVALUATIONS:
        evaluation = by_name.get(name)
        if evaluation is None or evaluation.split != split:
            continue
        if (
            evaluation.kind != "table" or evaluation.total_rows < 1
            or len(evaluation.rows) != evaluation.total_rows
        ):
            return None
        return [row for row in evaluation.rows if isinstance(row, dict)]

    return []


def table_unit(run: Path, column: str) -> Optional[str]:
    """
    実験の評価の表 (判定の表と損の差の表) の, 目的の値の単位を返す関数

    ML-Quest の学習のスクリプトは, 前は前処理の後の単位で, 今は元の単位で
    書く. 目的の値を条件や番号などで作り直した実験では, 推論パッケージの予測
    と同じ, 作り直した後の単位で書く. 知らない単位の値をどれかと決めつけると,
    相手がおかしな値になり, 悪いモデルでも良く見えるので, 分からないことを
    返す

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    column: str
        比べる正解の列

    Returns
    ----------
    unit: Optional[str]
        元の単位なら ml_quest.ORIGINAL_UNIT. 作り直した後の単位なら
        ml_quest.REBUILT_UNIT. 前処理の後の単位なら
        ml_quest.EXPORTED_UNIT (単位の書いていない前の実験の表と, 列ごとの
        ずれの表が無い実験も同じ). 列ごとのずれの表を読めないか, 知らない
        単位なら None
    """
    folder = run / EVALUATIONS_DIR
    names = [TARGET_ERRORS.format(split=split)
             for _, split in VERDICT_EVALUATIONS]
    files = [path for path in verdict_file_paths(folder, every=True)
             if path.stem in names]
    evaluations = load_evaluations(folder, files) if files else []
    if len(evaluations) < len(files):
        return None
    rows = [row for evaluation in evaluations
            for row in evaluation.rows if isinstance(row, dict)]

    # その列の行 (列の名前が合わなければ全ての行) の単位が 1 つに決まるか
    own = [row for row in rows if row.get("column") == column] or rows
    units = {ml_quest.target_error_unit([row]) for row in own} or {
        ml_quest.EXPORTED_UNIT
    }
    known = (ml_quest.ORIGINAL_UNIT, ml_quest.REBUILT_UNIT,
             ml_quest.EXPORTED_UNIT)
    unit = next((name for name in known if units == {name}), None)

    return unit


def untested_row(run: Path) -> Optional[dict[str, str]]:
    """
    実験の, 今のやり方と比べなかったことの評価 (current_untested.json) の
    名前と問いを返す関数

    ML-Quest の学習のスクリプトが判定の表と同じ分割で書き, ML-Quest の判定
    が文に足すもの. 読み方は ml_quest.verdict の untested_note と同じ

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    untested: Optional[dict[str, str]]
        name (問題の設定で答えた比べる相手の名前) と question (答えると
        比べられる問いの題). どちらも無ければ空の文字. 評価が無いか, 判定
        の表と分割か形が合わなければ None
    """
    folder = run / EVALUATIONS_DIR
    files = verdict_file_paths(folder)
    evaluations = load_evaluations(folder, files) if files else []
    by_name = {evaluation.name: evaluation for evaluation in evaluations}
    # (判定の表と同じ分割の評価だけを使う)
    split = next((
        split for name, split in VERDICT_EVALUATIONS
        if name in by_name and by_name[name].split == split
    ), None)
    evaluation = by_name.get(UNTESTED_EVALUATION)
    if (
        split is None or evaluation is None or evaluation.kind != "table"
        or evaluation.split != split or not isinstance(evaluation.rows, list)
        or len(evaluation.rows) != 1
        or not isinstance(evaluation.rows[0], dict)
    ):
        return None
    row = evaluation.rows[0]
    untested = {
        key: value.strip() if isinstance(value, str) else ""
        for key, value in (
            ("name", row.get("name")), ("question", row.get("question"))
        )
    }

    return untested


def quantile_answer(run: Path) -> Optional[dict[str, Any]]:
    """
    実験の損の差の表 (decision_<分割>.json) から, 学習用の分位点を常に答える
    相手の名前と値を返す関数

    量を決める型の学習・評価の判定 (ML-Quest の read_verdict) と同じ表を
    使う. 推論の段階でも同じ相手と損で比べるため

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    found: Optional[dict[str, Any]]
        name (表の名前のまま), percent (分位点の水準の %), answer (答える
        値. 行の trivial_answer が有限の数ならその値, 違えば名前の中の値).
        テスト用 (無ければ検証用) の表に相手の行が無いか, 表が無いか
        読めなければ None
    """
    folder = run / EVALUATIONS_DIR
    files = verdict_file_paths(folder)
    evaluations = load_evaluations(folder, files) if files else []
    by_name = {evaluation.name: evaluation for evaluation in evaluations}
    for name, split in DECISION_EVALUATIONS:
        evaluation = by_name.get(name)
        if evaluation is None or evaluation.split != split:
            continue
        rows = evaluation.rows if isinstance(evaluation.rows, list) else []
        for row in rows:
            title = row.get("trivial_name") if isinstance(row, dict) else None
            if not isinstance(title, str):
                continue
            title = title.strip()
            matched = QUANTILE_NAME.fullmatch(title)
            if matched is None:
                continue
            answer = exact_answer(row.get("trivial_answer"), matched["answer"])
            if answer is not None:
                found = {"name": title,
                         "percent": int(matched["percent"]),
                         "answer": answer}
                return found
        return None

    return None


def exact_answer(value: Any, written: str) -> Optional[float]:
    """
    学習用の分位点を常に答える相手の, 答える値を決める関数

    損の差の表の行の trivial_answer (ML-Quest が丸めずに書く数) を先に
    使う. それが有限の数でないとき (列の無い前の実験, 文字, 真偽, nan,
    inf) は名前の中の値 (有効数字 4 桁) を使う

    Parameters
    ----------
    value: Any
        行の trivial_answer (無ければ None)
    written: str
        名前の中の値の文字

    Returns
    ----------
    answer: Optional[float]
        有限の数にできなければ None
    """
    # 数で書いた値 (真偽は数として扱わない)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        exact = float(value)
        if math.isfinite(exact):
            return exact
    # 名前の中の値 (trivial_answer が有限の数でないとき)
    try:
        answer = float(written)
    except ValueError:
        return None

    return answer if math.isfinite(answer) else None


def answer_of(name: str, exact: Any, amount: bool) -> Any:
    """
    学習用の値を常に返すモデルの, 返す値を決める関数

    Parameters
    ----------
    name: str
        相手の名前
    exact: Any
        同じ名前の, 指標の無い行の trivial_answer (無ければ None)
    amount: bool
        量 (回帰と時系列) か

    Returns
    ----------
    answer: Any
        量は数 (指標の無い行の値, 無ければ名前の値), 分類はクラスの文字.
        学習用の値を常に返すモデルでなければ None
    """
    if amount:
        if isinstance(exact, (int, float)) and not isinstance(exact, bool):
            return float(exact) if math.isfinite(exact) else None
        matched = AMOUNT_NAME.fullmatch(name)
        if matched is None:
            return None
        try:
            number = float(matched["answer"])
        except ValueError:
            return None
        return number if math.isfinite(number) else None
    matched = CLASS_NAME.fullmatch(name)
    answer = matched["answer"] if matched is not None else None

    return answer


def table_answers(
    rows: list[dict[str, Any]], column: str, amount: bool
) -> list[dict[str, Any]]:
    """
    評価の表から, 学習用の値を常に返すモデルの名前と返す値を集める関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        評価の表の行
    column: str
        比べる正解の列
    amount: bool
        量 (回帰と時系列) か

    Returns
    ----------
    answers: list[dict[str, Any]]
        name (表の名前のまま) と answer の並び (表の順). 選んだ指標の行
        (列ごと) があればそこから, 無ければ指標の無い行から集める. 今の
        やり方と, 別のデータで数えた値の行は除く (今のやり方は推論した表
        で作り直すため)
    """
    # 指標の無い行の返す値 (量は名前ごとの正確な値, 分類は最頻値)
    exact: dict[str, Any] = {}
    for row in rows:
        # (評価のファイルを読むと, 他の行にだけある列も None で埋まるので,
        # 列の名前でなく値で見る)
        if any(row.get(key) is not None for key in (
            "metric", "trivial_rate", "trivial_error"
        )):
            continue
        answer = row.get("trivial_answer")
        if answer is None or isinstance(answer, bool):
            continue
        name = row.get("trivial_name")
        if not isinstance(name, str) or not name.strip():
            # 名前の無い分類の行は, 学習・評価の判定と同じ名前にする
            name = f"常に「{answer}」を返すモデル"
        exact[name.strip()] = answer

    # 選んだ指標の, その列の行 (指標のキーは雛形が評価の表に書くキー)
    names = [
        str(row.get("trivial_name") or "").strip() for row in rows
        if row.get("column") == column and row.get("metric") in (
            (AMOUNT_METRIC, "rmse", *NAMED_AMOUNTS) if amount
            else (CLASS_METRIC,)
        ) and row.get("diff_mean") is not None
    ]
    if not names:
        names = list(exact)
    answers: list[dict[str, Any]] = []
    for name in dict.fromkeys(names):
        answer = answer_of(name, exact.get(name), amount)
        if answer is not None:
            answers.append({"name": name, "answer": answer})

    return answers


def uncounted_names(
    rows: list[dict[str, Any]], column: str, current: bool
) -> list[str]:
    """
    評価の表の相手のうち, 推論の段階で渡した表を使って数え直せない相手の
    名前を集める関数

    数え直せるのは, 学習用の値を常に返すモデル (名前から返す値が分かる)
    と, 今のやり方 (問題の設定の決まりで作り直せるとき) だけ. 頭だけ学習
    したモデルや微調整の前のモデルのように, 推論パッケージに無いモデルの
    相手は数え直せない. 行に相手の種類 trivial_kind があれば種類で見分け
    (before と head は数え直せない. current は作り直せなければ数え直せ
    ない. constant は答えの形によらず数え直せる). 種類の無い前の行は,
    数え直せないと名前で確かに分かる行 (微調整の前のモデル, 頭だけ学習
    したモデル, 作り直せない今のやり方) だけを挙げる. 分からない行は挙げ
    ない (列ごとの平均値を返すモデルのように, 名前から答えを読めなくても
    数え直せる相手を取り違えて, 比べていないと言うのを避けるため). 数え直せない
    相手を挙げるのは, 黙って外して比べると, 学習・評価で赤の実験が推論の
    段階で緑になりうるため

    Parameters
    ----------
    rows: list[dict[str, Any]]
        評価の表の行
    column: str
        比べる正解の列
    current: bool
        今のやり方を推論した表で作り直せるか

    Returns
    ----------
    names: list[str]
        数え直せない相手の名前 (表の順. 重なりは除く). 別のデータで数えた
        値の行は, 推論の段階でも数え直さない相手なので含めない
    """
    names: list[str] = []
    for row in rows:
        # (評価のファイルを読むと, 他の行にだけある列も None で埋まるので,
        # 列の名前でなく値で見る)
        if row.get("trivial_rate") is not None or (
            row.get("trivial_error") is not None
        ):
            continue
        # 相手の行は, 指標の無い行 (当たりの数か誤差の大小の数) と, 選んだ
        # 指標のその列の行 (行ごとの差)
        if row.get("metric") is not None:
            if row.get("column") != column or row.get("diff_mean") is None:
                continue
        elif row.get("trivial_correct") is None and (
            row.get("better_rows") is None
        ):
            continue
        name = row.get("trivial_name")
        if not isinstance(name, str) or not name.strip():
            # 名前の無い行は, 学習用の値を常に返すモデル
            continue
        name = name.strip()
        kind = row.get("trivial_kind")
        if isinstance(kind, str) and kind:
            if kind in UNCOUNTED_KINDS or (kind == CURRENT_KIND and not current):
                names.append(name)
            continue
        if name.startswith(UNCOUNTED_HEADS) or (
            name.startswith(DEFAULT_CURRENT) and not current
        ):
            names.append(name)

    return list(dict.fromkeys(names))


def center_answers(
    bundle: ml_inference.Bundle, column: str
) -> list[dict[str, Any]]:
    """
    評価の表が無いときに, 推論パッケージの学習用の平均を相手にする関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    column: str
        比べる正解の列

    Returns
    ----------
    answers: list[dict[str, Any]]
        目的の値の標準化の中心 (学習用の平均) を返すモデル 1 つ. 中心が
        無いか, 列の中心が分からなければ空
    """
    scale = (bundle.info.get("model") or {}).get("target_scale")
    center = scale.get("center") if isinstance(scale, dict) else None
    if isinstance(center, list):
        targets = [str(name) for name in bundle.dataset.info.get("targets")
                   or []]
        # (正解の列が 1 つなら先頭. 並びに無い列は別の列の値を使わない)
        index = (
            targets.index(column) if column in targets
            else 0 if not targets else None
        )
        center = (
            center[index] if index is not None and index < len(center)
            else None
        )
    if not isinstance(center, (int, float)) or isinstance(center, bool) or (
        not math.isfinite(center)
    ):
        return []
    answers = [{
        "name": f"常に平均値 ({float(center):.4g}) を返すモデル",
        "answer": float(center),
    }]

    return answers


def original_answers(
    bundle: ml_inference.Bundle, column: str, answers: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[str]]:
    """
    学習用の値を常に返すモデルの, 返す値と名前の中の値を, 目的の値の元の
    単位に戻す関数

    標準化の中心と, 前の実験の評価の表の値は前処理の後の単位で書かれているが,
    比べる正解は元の単位のため (元の単位で書いてある表の値には使わない.
    table_unit)

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ (レシピの目的の値の変え方)
    column: str
        比べる正解の列
    answers: list[dict[str, Any]]
        量の相手 (table_answers か center_answers の値)

    Returns
    ----------
    restored: tuple[list[dict[str, Any]], list[str]]
        元の単位の相手と, 戻すと名前と中身が合わなくなるので外した相手の
        名前. 目的の値を変えずに学習していれば, 渡した相手のまま
    """
    # 目盛りの間が等しいままなら, 足し算と掛け算だけの変え方 (標準化など)
    marks = np.arange(3, dtype=np.float64)
    points = inverse_column(bundle, marks, column)
    if np.array_equal(points, marks):
        return answers, []
    steps = np.diff(points)
    straight = bool(np.isclose(steps[0], steps[1], atol=0.0))
    kept: list[dict[str, Any]] = []
    lost: list[str] = []
    for item in answers:
        matched = AMOUNT_NAME.fullmatch(item["name"])
        label = matched["label"] if matched is not None else None
        value = float(inverse_column(bundle, item["answer"], column))
        if not math.isfinite(value) or not (
            straight or label in CURVE_LABELS
        ):
            lost.append(item["name"])
            continue
        kept.append({"name": renamed(item["name"], matched, value),
                     "answer": value})

    return kept, lost


def original_quantile(
    bundle: ml_inference.Bundle, column: str,
    quantile: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    学習用の分位点を常に答える相手の値を, 目的の値の元の単位に戻す関数 (元の
    単位で書いてある表の値には使わない. table_unit)

    大小の順は対数や標準化で変わらないので, 戻した値も同じ水準の分位点に
    なる

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ (レシピの目的の値の変え方)
    column: str
        比べる正解の列
    quantile: Optional[dict[str, Any]]
        quantile_answer の値

    Returns
    ----------
    restored: Optional[dict[str, Any]]
        元の単位の相手. 目的の値を変えずに学習していれば渡したまま. 相手が
        無いか, 有限の値に戻せなければ None
    """
    if quantile is None:
        return None
    value = float(inverse_column(bundle, quantile["answer"], column))
    if value == quantile["answer"]:
        return quantile
    if not math.isfinite(value):
        return None
    name = renamed(quantile["name"], QUANTILE_NAME.fullmatch(quantile["name"]),
                   value)
    restored = {**quantile, "name": name, "answer": value}

    return restored


def renamed(name: str, matched: Optional[re.Match[str]], value: float) -> str:
    """
    相手の名前の中の値を書き換える関数

    Parameters
    ----------
    name: str
        名前
    matched: Optional[re.Match[str]]
        名前を AMOUNT_NAME か QUANTILE_NAME で読んだもの (合わなければ
        None)
    value: float
        新しい値

    Returns
    ----------
    text: str
        値を有効数字 4 桁で入れた名前 (値の無い名前はそのまま)
    """
    if matched is None:
        return name
    start, end = matched.span("answer")
    text = f"{name[:start]}{value:.4g}{name[end:]}"

    return text


def problem_value(problem: dict[str, Any], key: str) -> Any:
    """
    問題の設定の今の答えを, 形が崩れていれば None にして返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    key: str
        問いの場所

    Returns
    ----------
    value: Any
        答え (崩れていれば None)
    """
    try:
        value = ml_quest.active_value(problem, key)
    except SHAPE_ERRORS:
        value = None

    return value


def current_answer(problem: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    問題の設定の, 今のやり方をデータの上の決まりで答えた答えを返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        推論パッケージを作った段の問題の設定

    Returns
    ----------
    current: Optional[dict[str, Any]]
        type と, periods か column (答えていなければ None)
    """
    current = next((
        value for value in (problem_value(problem, key) for key in CURRENT_KEYS)
        if isinstance(value, dict) and value.get("type")
    ), None)

    return current


def current_rule(
    problem: dict[str, Any], bundle: ml_inference.Bundle, target: str
) -> Optional[dict[str, Any]]:
    """
    つないだ問題の今のやり方を, ML-Inference の今のやり方の決まりにする関数

    Parameters
    ----------
    problem: dict[str, Any]
        推論パッケージを作った段の問題の設定
    bundle: ml_inference.Bundle
        推論パッケージ (時刻の列を問題に書いていない場合に, 過去の値の
        手順の時刻の列を使う)
    target: str
        比べる正解の列

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        type と, periods か column. k 期前と平均は time, by, freq, target.
        分類は class_rule の形. 今のやり方をデータで書いていないか, k 期前
        と平均で時刻の列が分からなければ None
    """
    current = current_answer(problem)
    if current is None:
        return None
    if bundle.task == "classification":
        return class_rule(problem, bundle, current)
    if current.get("type") == "column":
        return {"type": "column", "column": current.get("column")}

    # k 期前と平均は時刻の列で数える (予測の時刻の列, 分割の時刻の列,
    # 推論パッケージの過去の値の手順の時刻の列の順)
    times = {
        str(step["time"]) for step in bundle.dataset.recipe.get("steps", [])
        if step.get("op") == "lag" and step.get("time")
    }
    time = (
        problem_value(problem, f"{ml_quest.PART}.time_column")
        or problem_value(problem, f"{ml_quest.PART}.split_time_column")
        or (next(iter(times)) if len(times) == 1 else None)
    )
    if not time:
        return None
    rule: dict[str, Any] = {
        "type": current.get("type"), "periods": current.get("periods"),
        "time": time, "target": target,
        "by": list(problem_value(problem, f"{ml_quest.PART}.series_by")
                   or []),
    }
    seconds = ml_quest.get_value(problem, "data.interval_seconds")
    if isinstance(seconds, (int, float)) and seconds >= 1:
        rule["freq"] = f"{int(seconds)}s"

    return rule


def class_rule(
    problem: dict[str, Any], bundle: ml_inference.Bundle,
    current: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    分類の今のやり方を, 行動したかの列から選んだクラスを作る決まりにする
    関数

    ML-Quest の学習のスクリプトと同じく, 当たりのクラスに回したかの列で
    書いた今のやり方を, 当たりのクラスのある 2 クラスの分類でだけ使う

    Parameters
    ----------
    problem: dict[str, Any]
        推論パッケージを作った段の問題の設定
    bundle: ml_inference.Bundle
        推論パッケージ (クラスの並び)
    current: dict[str, Any]
        問題の今のやり方の答え

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        type (column), column, positive (当たりのクラス), other (もう 1
        つのクラス). 使えなければ None
    """
    hit = positive_class(bundle, problem_value(problem, POSITIVE_KEY))
    classes = [label_text(value) for value in bundle.classes]
    column = current.get("column")
    if current.get("type") != "column" or not isinstance(column, str) or (
        hit is None
    ) or len(classes) != 2:
        return None
    rule = {
        "type": "column", "column": column, "positive": hit,
        "other": next(name for name in classes if name != hit),
    }

    return rule


def linked_rule(
    problem: Optional[dict[str, Any]], bundle: ml_inference.Bundle,
    target: str
) -> Optional[dict[str, Any]]:
    """
    つないだ問題の今のやり方のうち, 予測と同じ単位で比べられる決まりを
    返す関数

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        推論パッケージを作った段の問題の設定 (つないでいなければ None)
    bundle: ml_inference.Bundle
        推論パッケージ
    target: str
        比べる正解の列

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        current_rule の決まり. 目的の値を戻せない値に作り直していれば, 学習・
        評価と同じく, 元の値の今のやり方とは比べないので None
    """
    if problem is None or rebuilt_steps(bundle, target):
        return None
    rule = current_rule(problem, bundle, target)

    return rule


def absence(reason: str, rule: Any = None) -> dict[str, str]:
    """
    今のやり方と比べられない理由と, 比べるためにすることを返す関数

    Parameters
    ----------
    reason: str
        理由 (ABSENT_ で始まる定数)
    rule: Any = None
        今のやり方の決まり (渡した表に値が足りないときに, 足すものを決める)

    Returns
    ----------
    absent: dict[str, str]
        reason と next
    """
    past = isinstance(rule, dict) and rule.get("type") != "column"
    following = ABSENT_STEPS.get(reason, GIVE_PAST if past else GIVE_COLUMN)

    return {"reason": reason, "next": following}


def unruled(
    problem: Optional[dict[str, Any]], bundle: ml_inference.Bundle,
    target: str, broken: bool
) -> Optional[dict[str, str]]:
    """
    今のやり方をデータの上の決まりで答えているのに, 比べる決まりにできない
    訳を返す関数

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        推論パッケージを作った段の問題の設定 (つないでいなければ None)
    bundle: ml_inference.Bundle
        推論パッケージ
    target: str
        比べる正解の列
    broken: bool
        学習の評価の表の形が崩れているか

    Returns
    ----------
    absent: Optional[dict[str, str]]
        理由 reason と, 比べるためにすること next (今のやり方をデータで答えて
        いなければ None)
    """
    if problem is None or not has_current(problem):
        return None
    reason = (
        ABSENT_BROKEN if broken
        else ABSENT_TRUTH if rebuilt_steps(bundle, target)
        else ABSENT_CLASSES if bundle.task == "classification"
        else ABSENT_TIME
    )

    return absence(reason)


def usable_rule(
    rule: Optional[dict[str, Any]], frame: Optional[pd.DataFrame],
    target: str, split: Optional[dict[str, Any]]
) -> tuple[Optional[dict[str, Any]], Optional[dict[str, str]]]:
    """
    今のやり方の決まりのうち, 推論した表から値を作れるものだけを残す関数

    値を作れないのに決まりを残すと, 今のやり方と比べたように読めるため

    Parameters
    ----------
    rule: Optional[dict[str, Any]]
        つないだ問題の今のやり方の決まり (linked_rule)
    frame: Optional[pd.DataFrame]
        予測の表 (同じ行の正解と比べない結果は None. 確かめない)
    target: str
        比べる正解の列
    split: Optional[dict[str, Any]]
        テスト用の分割の結果で, 元のデータから作った値を読む決まり
        (member_ids.restore_current. 他の結果は None)

    Returns
    ----------
    usable: tuple[Optional[dict[str, Any]], Optional[dict[str, str]]]
        残した決まりと, 比べられない理由と次にすること (absence. 決まりが
        無いか, 値を作れれば None)
    """
    if rule is None or frame is None:
        return rule, None
    chosen = rule if split is None else split["rule"]
    values = current_values(frame, chosen, target)
    if values is not None and values.notna().any():
        return chosen, None
    column = rule.get("column")
    reason = (
        split["reason"] or ABSENT_SOURCE if split is not None
        else ABSENT_COLUMN.format(column=column)
        if column is not None and column not in frame.columns
        else ABSENT_VALUES
    )

    return None, absence(reason, rule)


def trained_current(run: Path) -> Optional[bool]:
    """
    元の実験の判定に使った表に, 今のやり方と比べた行があるかを返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    compared: Optional[bool]
        判定の表か損の差の表に今のやり方の行があれば True (表が無ければ
        None)
    """
    folder = run / EVALUATIONS_DIR
    files = verdict_file_paths(folder)
    evaluations = load_evaluations(folder, files) if files else []
    tables = judged_tables({item.name: item for item in evaluations})
    if tables is None:
        return None
    compared = any(has_current_row(table) for table in tables[1:])

    return compared


def has_current(problem: dict[str, Any]) -> bool:
    """
    今のやり方をデータで答えた問題かを返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        推論パッケージを作った段の問題の設定

    Returns
    ----------
    answered: bool
        答えていれば True (答えから行ごとの値を作れるかは見ない)
    """
    answered = any(
        isinstance(value, dict) and "type" in value
        for value in (problem_value(problem, key) for key in CURRENT_KEYS)
    )

    return answered


def current_question(problem: dict[str, Any]) -> Optional[str]:
    """
    今のやり方と比べるために答える問いの題を返す関数

    ML-Quest の学習のスクリプト (untested_code) と同じく, 今のやり方を
    データでまだ答えておらず, その問いが出る問題のときだけ返す (答えた
    問いに, もう一度答えるよう案内しないため)

    Parameters
    ----------
    problem: dict[str, Any]
        推論パッケージを作った段の問題の設定

    Returns
    ----------
    title: Optional[str]
        問いの題 (ML-Quest の問い). 今のやり方をデータで答えているか, 問い
        がこの問題に出ないか, 題を取れなければ None
    """
    question = BY_ID.get(CURRENT_QUESTION)
    if has_current(problem) or question is None:
        return None
    try:
        shown = applies(problem, question)
    except SHAPE_ERRORS:
        shown = False
    title = question.get("title") if shown else None
    if not isinstance(title, str) or not title.strip():
        return None

    return title.strip()


def rival_spec(
    store: Optional[Store], bundle_id: str, bundle: ml_inference.Bundle,
    meta: dict[str, Any], target: str,
    frame: Optional[pd.DataFrame] = None,
    split: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """
    推論した結果の比べる相手を決める関数 (結果に残し, 数え直しでも使う)

    Parameters
    ----------
    store: Optional[Store]
        登録の保存場所
    bundle_id: str
        推論パッケージの id
    bundle: ml_inference.Bundle
        推論パッケージ
    meta: dict[str, Any]
        結果の中身 (bundle の path で元の実験をたどる)
    target: str
        比べる正解の列
    frame: Optional[pd.DataFrame] = None
        予測の表 (渡すと, この表から値を作れない今のやり方を相手にしない)
    split: Optional[dict[str, Any]] = None
        テスト用の分割の結果の, 今のやり方の値を読む決まり (usable_rule)

    Returns
    ----------
    spec: dict[str, Any]
        answers (学習用のデータから作った, 常に同じ値を返すモデルの name
        と answer), current (今のやり方の決まり. 無ければ None),
        current_name (今のやり方の名前), absent (今のやり方をデータの上の
        決まりで答えているのに, この表では比べられない理由 reason と, 比べる
        ためにすること next. 無ければ None),
        trained_current (元の実験の判定が今のやり方とも比べたか. 表が無ければ
        None), other_metric (元の実験が, 推論の段階と違う指標で比べたか),
        uncounted (評価の表の相手のうち,
        渡した表で数え直せない相手の名前. uncounted_names), unrestored (目的の
        値を変えて学習したので, 元の単位に戻せずに外した相手と, 単位の
        分からない相手の名前), named (問題
        の設定で答えた比べる相手の名前. 学習で今のやり方と比べなかったことの
        評価の名前が先. 無ければ None), question (今のやり方を書く問いの題. 評価があれば
        その問い. 今のやり方を答えた問題, 問いが出ない問題と, 問題が
        無ければ None), broken (評価の表の形が崩れているか), quantile
        (量を決める型の損の差の表の, 学習用の分位点を常に答える相手.
        quantile_answer の中身. 無ければ None), metric (元の実験が量を
        平均位置誤差で比べたならその指標. 結論の数をその名前で出す. 他は
        None), chosen_metric (元の実験が分類を accuracy 以外の指標で比べたなら
        その指標の名前. 他は None)
    """
    amount = bundle.task in ("regression", "forecasting")
    entry = store.find(bundle_id) if store is not None else None

    # 元の実験の評価の表 (たどれなければ, 量は目的の値の標準化の中心).
    # 表の形が崩れていれば, 学習・評価と同じく判定できないので相手を作らない
    answers: list[dict[str, Any]] = []
    table: list[dict[str, Any]] = []
    broken = False
    unit: Optional[str] = ml_quest.EXPORTED_UNIT
    untested: Optional[dict[str, str]] = None
    quantile: Optional[dict[str, Any]] = None
    metric: Optional[str] = None
    chosen: Optional[str] = None
    trained: Optional[bool] = None
    other = False
    try:
        run = traced_run({**meta, "bundle_id": bundle_id}, store)
        rows = trivial_rows(run) if run is not None else []
        if rows is None:
            broken = True
        else:
            table = rows
            if amount and run is not None:
                unit = table_unit(run, target)
            answers = table_answers(rows, target, amount)
            metric = named_amount(rows, target) if amount else None
            # 学習で今のやり方と比べなかったこと (ML-Quest が書いた名前と問い)
            untested = untested_row(run) if run is not None else None
            trained = trained_current(run) if run is not None else None
            other = other_metric(rows, target, amount)
            # 量を決める型の損の差の表の相手 (推論の段階も損で比べるため)
            if amount and run is not None:
                quantile = quantile_answer(run)
            if bundle.task == "classification":
                chosen = chosen_metric(rows, target)
            # 評価の表のクラスは番号なので, 予測と同じ元の値にする
            if isinstance(bundle, WordedBundle):
                answers = [
                    {"name": worded_rivals(item["name"], bundle.words),
                     "answer": bundle.words.get(
                         label_text(item["answer"]), item["answer"]
                     )} for item in answers
                ]
    except Exception as error:
        LOGGER.warning("比べる相手の表を読めません", exc_info=error)
    unrestored: list[str] = []
    if amount and unit is None:
        # 単位の分からない値とは比べない (元の単位に戻せない相手と同じ扱い)
        unrestored = [item["name"] for item in answers]
        answers, quantile = [], None
    elif amount:
        # 前処理の後の単位の値だけを元に戻す (標準化の中心はいつも前処理の後)
        exported = unit == ml_quest.EXPORTED_UNIT
        centered = not answers and not broken
        if centered:
            answers = center_answers(bundle, target)
        if exported or centered:
            answers, unrestored = original_answers(bundle, target, answers)
        if exported:
            quantile = original_quantile(bundle, target, quantile)

    # つないだ問題の今のやり方と, 問題の設定で答えた比べる相手の名前
    problem = linked_problem(entry) if entry is not None else None
    rule = linked_rule(problem, bundle, target) if not broken else None
    usable, absent = usable_rule(rule, frame, target, split)
    if rule is None:
        absent = unruled(problem, bundle, target, broken)
    # 学習で今のやり方と比べなかったことの評価があれば, ML-Quest が書いた
    # 名前と問いを使う (問題をつないでいない推論パッケージでも, 答えた比べる
    # 相手と比べていないことを言うため). 無ければ, つないだ問題から読む
    named = (
        untested["name"] if untested is not None and untested["name"]
        else problem_value(problem, NAMED_KEY) if problem is not None
        else None
    )
    named = named.strip() if isinstance(named, str) and named.strip() else None
    question = (
        untested["question"] or None if untested is not None
        else current_question(problem) if problem is not None else None
    )
    spec = {
        "answers": answers, "current": usable,
        "absent": absent, "trained_current": trained, "other_metric": other,
        "uncounted": uncounted_names(table, target, rule is not None),
        "unrestored": unrestored,
        "current_name": (
            CURRENT_NAME.format(name=named) if named else DEFAULT_CURRENT
        ),
        "named": named,
        "question": question,
        "broken": broken,
        "quantile": quantile,
        "metric": metric,
        "chosen_metric": chosen,
    }

    return spec


def other_metric(
    rows: list[dict[str, Any]], column: str, amount: bool
) -> bool:
    """
    元の実験の判定が, 推論の段階の確認と違う指標で比べたかを返す関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        元の実験の判定の表の行
    column: str
        比べる正解の列
    amount: bool
        量を答えるタスクか (推論の段階は, 量を MAE, 分類を accuracy で
        比べる. 平均位置誤差は MAE と同じ値)

    Returns
    ----------
    other: bool
        その列の行に, 推論の段階と違う指標の行 (RMSE など) があれば True
    """
    same = {AMOUNT_METRIC, *NAMED_AMOUNTS} if amount else {CLASS_METRIC}
    other = any(
        row.get("metric") is not None and row["metric"] not in same
        and row.get("column") == column for row in rows
    )

    return other


def chosen_metric(rows: list[dict[str, Any]], column: str) -> Optional[str]:
    """
    元の実験が, 分類を accuracy 以外の指標で比べたかを返す関数

    推論の段階は, 渡した表をいつも accuracy で比べる. 学習・評価の段階が
    別の指標で比べたときは相手も違う (cross-entropy loss の相手は, 常に
    学習用の割合を返すモデル) ので, 同じ相手と比べたとは言わないため

    Parameters
    ----------
    rows: list[dict[str, Any]]
        元の実験の判定の表の行
    column: str
        比べる正解の列

    Returns
    ----------
    metric: Optional[str]
        その列の指標の行が accuracy 以外なら, 評価の表に書かれた指標の名前.
        他は None
    """
    metric = next((
        str(row.get("metric_name") or row["metric"]) for row in rows
        if row.get("metric") not in (None, CLASS_METRIC)
        and row.get("column") == column
    ), None)

    return metric


def named_amount(rows: list[dict[str, Any]], column: str) -> Optional[str]:
    """
    元の実験が, 量を名前の違う指標 (平均位置誤差) で比べたかを返す関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        元の実験の判定の表の行
    column: str
        比べる正解の列

    Returns
    ----------
    metric: Optional[str]
        判定の表のその列の行の指標が NAMED_AMOUNTS のどれかなら, その
        指標 (座標の列が複数で, 列の名前を並べた行は比べる列と違うので
        None). 他は None
    """
    metric = next((
        str(row["metric"]) for row in rows
        if row.get("metric") in NAMED_AMOUNTS and row.get("column") == column
    ), None)

    return metric


def current_values(
    frame: pd.DataFrame, rule: Any, target: str
) -> Optional[pd.Series]:
    """
    予測の表から, 行ごとの今のやり方の値を作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (答え合わせでは, 正解の列を実際の値に置き換えた表)
    rule: Any
        今のやり方の決まり (rival_spec の current)
    target: str
        比べる正解の列

    Returns
    ----------
    values: Optional[pd.Series]
        数にした今のやり方の値 (frame と同じ index. 分類は選んだクラスの
        比べる文字). 決まりが無いか, 作れなければ None
    """
    if not isinstance(rule, dict):
        return None
    if rule.get("answers"):
        # 元のデータから作った列は, 選んだクラスそのもの
        return chosen_answers(frame, rule)
    if "positive" in rule:
        return class_current(frame, rule)
    try:
        values = ml_inference.current_from_baseline(frame, rule, target)
    except (ValueError, KeyError, TypeError) as error:
        LOGGER.info("今のやり方の値を作れません: %s", error)
        return None
    numbers: pd.Series = pd.to_numeric(values, errors="coerce")

    return numbers


def chosen_answers(
    frame: pd.DataFrame, rule: dict[str, Any]
) -> Optional[pd.Series]:
    """
    今のやり方が選んだクラスの列から, 行ごとの比べる文字を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表
    rule: dict[str, Any]
        元のデータから作った列を読む決まり (column)

    Returns
    ----------
    values: Optional[pd.Series]
        選んだクラスの比べる文字 (値の無い行は欠損). 列が無ければ None
    """
    column = rule.get("column")
    if column not in frame.columns:
        return None
    values = pd.Series(
        [None if pd.isna(value) else label_text(value)
         for value in frame[column]], index=frame.index, dtype=object
    )

    return values


def acted(column: pd.Series) -> pd.Series:
    """
    行動したかの列を真偽値にする関数 (ML-Quest の学習のスクリプトと同じ)

    Parameters
    ----------
    column: pd.Series
        列 (真偽値, 数, yes や true の文字)

    Returns
    ----------
    flags: pd.Series
        行動したか (読めない値と欠損は欠損)
    """
    # 数は 0 より大きいか, 文字は決まった言葉 (読めない文字は欠損)
    if pd.api.types.is_bool_dtype(column):
        flags: pd.Series = column.astype("boolean")
        return flags
    numbers = pd.to_numeric(column, errors="coerce")
    if pd.api.types.is_numeric_dtype(column):
        flags = (numbers > 0).astype("boolean").where(numbers.notna())
        return flags
    text = column.astype(str).str.strip().str.lower()
    yes = text.isin(ACTED_YES)
    no = text.isin(ACTED_NO)
    flags = yes.astype("boolean").where(yes | no)

    return flags


def class_current(
    frame: pd.DataFrame, rule: dict[str, Any]
) -> Optional[pd.Series]:
    """
    行動したかの列から, 行ごとに今のやり方が選んだクラスを作る関数

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表 (答え合わせでは, 答えの日の行の値に置き換えた表)
    rule: dict[str, Any]
        class_rule の決まり

    Returns
    ----------
    values: Optional[pd.Series]
        行動した行は当たりのクラス, しなかった行はもう 1 つのクラス (比べる
        文字. 読めない行は欠損). 列が無ければ None
    """
    column = rule.get("column")
    if column not in frame.columns:
        LOGGER.info("今のやり方の列 %s がありません", column)
        return None
    flags = acted(frame[column])
    values = pd.Series(
        [None if pd.isna(flag) else rule["positive"] if flag
         else rule["other"] for flag in flags],
        index=frame.index, dtype=object,
    )

    return values


def amount_entries(
    truth: pd.Series, guess: pd.Series, column: str,
    rivals: dict[str, Any], current: Optional[pd.Series]
) -> list[MetricRow]:
    """
    量の結果で, 比べる相手ごとに MAE を数えた行を作る関数

    Parameters
    ----------
    truth: pd.Series
        比べる行の正解 (数)
    guess: pd.Series
        比べる行の予測 (数. truth と同じ index)
    column: str
        正解の列
    rivals: dict[str, Any]
        rival_spec の中身
    current: Optional[pd.Series]
        行ごとの今のやり方の値 (無ければ None)

    Returns
    ----------
    entries: list[MetricRow]
        学習用の値を常に返すモデル (全ての行) と, 今のやり方 (値を作れた
        行だけ) の行
    """
    model = (guess - truth).abs()
    entries: list[MetricRow] = []

    def entry_of(rival: pd.Series, mask: pd.Series, name: str) -> None:
        # 行ごとの差 (モデル - 相手) の平均と標準偏差 (1 行なら 0)
        mine, theirs = model[mask], (rival[mask] - truth[mask]).abs()
        if mine.empty:
            return
        diff = mine - theirs
        entries.append(MetricRow(
            column=column, metric=AMOUNT_METRIC,
            metric_name=metric_name(AMOUNT_METRIC),
            value=float(mine.mean()),
            trivial_name=name, trivial_value=float(theirs.mean()),
            rows=int(len(diff)), diff_mean=float(diff.mean()),
            diff_sd=float(diff.std()) if len(diff) > 1 else 0.0,
        ))

    every = pd.Series(True, index=truth.index)
    for item in rivals.get("answers") or []:
        answer = item.get("answer")
        if isinstance(answer, (int, float)) and not isinstance(answer, bool):
            entry_of(pd.Series(float(answer), index=truth.index), every,
                     str(item.get("name")))
    if current is not None:
        aligned = current.reindex(truth.index)
        entry_of(aligned, aligned.notna(),
                 str(rivals.get("current_name") or DEFAULT_CURRENT))

    return entries


def chosen_amount(entries: list[MetricRow]) -> Optional[MetricRow]:
    """
    量の相手のうち, 学習・評価の判定と同じ決め方で最も手強い相手を選ぶ関数

    Parameters
    ----------
    entries: list[MetricRow]
        amount_entries の行

    Returns
    ----------
    chosen: Optional[MetricRow]
        ml_quest.verdict.judge_column が選ぶ相手 (差の割合が最も小さい
        相手). 行が無ければ None
    """
    judged = judge_column(entries) if entries else None
    if judged is None:
        return None
    column = judged[0]
    chosen = next((
        entry for entry in entries if entry.trivial_name == column.trivial_name
        and entry.trivial_value == column.trivial_value
    ), None)

    return chosen


def class_entries(
    truth: pd.Series, guess: pd.Series, column: str,
    rivals: dict[str, Any], current: Optional[pd.Series] = None
) -> list[MetricRow]:
    """
    分類の結果で, 学習用の最頻値を常に返すモデルの accuracy を数えた行を
    作る関数

    Parameters
    ----------
    truth: pd.Series
        比べる行の正解 (比べる文字)
    guess: pd.Series
        比べる行の予測 (比べる文字)
    column: str
        正解の列
    rivals: dict[str, Any]
        rival_spec の中身
    current: Optional[pd.Series] = None
        行ごとに今のやり方が選んだクラス (無ければ None)

    Returns
    ----------
    entries: list[MetricRow]
        学習用の最頻値を常に返すモデル (全ての行) と, 今のやり方 (クラスを
        作れた行だけ) の行
    """
    hits = float((truth == guess).mean())
    entries: list[MetricRow] = []
    for item in rivals.get("answers") or []:
        answer = item.get("answer")
        if answer is None:
            continue
        entries.append(MetricRow(
            column=column, metric=CLASS_METRIC,
            metric_name=metric_name(CLASS_METRIC), value=hits,
            trivial_name=str(item.get("name")),
            trivial_value=float((truth == label_text(answer)).mean()),
            rows=int(len(truth)), diff_mean=None, diff_sd=None,
        ))
    if current is not None:
        aligned = current.reindex(truth.index)
        mask = aligned.notna()
        if mask.any():
            entries.append(MetricRow(
                column=column, metric=CLASS_METRIC,
                metric_name=metric_name(CLASS_METRIC),
                value=float((truth[mask] == guess[mask]).mean()),
                trivial_name=str(
                    rivals.get("current_name") or DEFAULT_CURRENT
                ),
                trivial_value=float((truth[mask] == aligned[mask]).mean()),
                rows=int(mask.sum()), diff_mean=None, diff_sd=None,
            ))

    return entries


def chosen_class(entries: list[MetricRow]) -> Optional[MetricRow]:
    """
    分類の相手のうち, 学習・評価の判定と同じ決め方で最も手強い相手を選ぶ
    関数

    Parameters
    ----------
    entries: list[MetricRow]
        class_entries の行

    Returns
    ----------
    chosen: Optional[MetricRow]
        上回る側の片側の確率が最も大きい相手 (同じなら先の行. ML-Quest の
        accuracy_columns と同じ). 行が無ければ None
    """
    if not entries:
        return None
    uppers = [accuracy_upper(entry) for entry in entries]
    chosen = entries[uppers.index(max(uppers))]

    return chosen
