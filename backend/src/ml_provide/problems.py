import hashlib
import logging
from pathlib import Path
from typing import Any, Optional

import ml_inference
import ml_quest
from fastapi import APIRouter, HTTPException, Query, Request
from ml_quest import (
    PART,
    ROLES,
    TARGET_KINDS,
    active_value,
    decision_text,
    get_value,
    is_column_part,
)
from ml_quest.problem import skips_payoff
from pydantic import BaseModel, Field

from ml_provide.api import find_bundle, get_store
from ml_provide.cache import describe, light_bundle
from ml_provide.class_words import spoken, worded
from ml_provide.problem_files import (
    DECISION_KINDS,
    SHAPE_ERRORS,
    bundle_problem,
    handoff_once,
    problem_file,
    project_file,
    read_problem,
    stored_id,
    uses_problem,
)
from ml_provide.sentences import inner
from ml_provide.unexpected import mark_user_code
from ml_provide.units import unit_hint

LOGGER = logging.getLogger(__name__)

router = APIRouter()

# 推論パッケージの場所から問題の設定の候補を探す, 上のディレクトリの数
HINT_DEPTH = 4

# 問題の設定の出力の形 (ML-Quest の OUTPUTS の値) のうち, 推論パッケージの
# 出力の形 (ML-Inference の FORM_NAMES の鍵) と呼び方が違うもの. 他は同じ
# 呼び方なのでそのまま比べる
PROBLEM_FORMS = {"region": "mask", "shape": "point_cloud"}

# 書いた式で求める値の推論パッケージの印 (bundle_form の値)
FORMULA = "formula"

# 言語モデルが文を書く推論パッケージの印 (bundle_form の値). 出力の形は文だが, 式で
# 書いた問題は出力の形を持たないので, 文の形とは分ける
LANGUAGE = "language"

# 役割の短い名前 (ML-Quest の選択肢の名前の括弧の前) と, 正解の種類
# の名前 (表の列と合成の表を見分けるため, 括弧も残す)
ROLE_NAMES: dict[str, str] = {
    str(item["value"]): str(item["label"]).split(" (")[0] for item in ROLES
}
KIND_NAMES: dict[str, str] = {
    str(item["value"]): str(item["label"]) for item in TARGET_KINDS
}


class ProblemLink(BaseModel):
    path: Optional[str] = Field(
        default=None,
        description="problem.yaml か、それが入ったディレクトリ (空で外す)"
    )


def version_of(path: Path) -> str:
    """
    問題の設定のファイルの中身のハッシュ値 (sha256) を返す関数

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    version: str
        中身の sha256 の 16 進 (画面が変わったことに気付くため)
    """
    # ファイルの中身の要約 (読んだ後に消えた場合も 422)
    try:
        version = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise HTTPException(
            422, f"問題を読めません: {inner(error)}。"
        ) from error

    return version


def leaves_budget(
    problem: dict[str, Any], stages: dict[str, Any], kind: Optional[str]
) -> bool:
    """
    効果の推論パッケージにつなぐ, 配る数の上限を問題の設定で聞かない課題かを
    返す関数

    作る課題と知る課題では上限を聞かないので, 判断が空でも合う問題として
    つなぐ (上限は推論の欄で書ける)

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    stages: dict[str, Any]
        受け渡しの値
    kind: Optional[str]
        推論パッケージのデータの種類

    Returns
    ----------
    leaves: bool
        効果の見積もりの問題で, 上限を聞いていなければ真
    """
    leaves = (
        kind == "uplift" and stages.get("uplift") is not None
        and skips_payoff(problem)
    )

    return leaves


def is_usable(
    path: Path, kind: Optional[str] = None,
    entry: Optional[dict[str, Any]] = None, form: Optional[str] = None
) -> bool:
    """
    推論に渡せる問題の設定のファイルかを確かめる関数

    Parameters
    ----------
    path: Path
        problem.yaml
    kind: Optional[str] = None
        渡す推論パッケージのデータの種類 (DECISION_KINDS は型の合う判断の
        ある問題の設定を探す. 他は列の予測)
    entry: Optional[dict[str, Any]] = None
        つなぐ推論パッケージの登録 (段に分けた問題は, パッケージを作った段で確かめる.
        無ければ段に分けた問題は渡せない)
    form: Optional[str] = None
        渡す推論パッケージの, 列でない出力の形 (bundle_form. 文, 時間の区間
        など. 列の出力は None)

    Returns
    ----------
    usable: bool
        読めて, 受け渡しが通り, 推論パッケージに合う役割 (列の予測, 型の合う
        判断, 上限を聞かない効果の見積もり, 出力の形が推論パッケージと同じ)
        なら True
    """
    # 読めないファイルと, 推論パッケージに合わない役割は使わない
    try:
        if not path.is_file():
            return False
        problem = read_problem(path)
        if entry is not None:
            problem = bundle_problem(problem, entry)
        stages = ml_quest.handoff(problem)
        inference = stages["inference"]
        if kind in DECISION_KINDS:
            usable = (inference.get("decision") or {}).get("type") == (
                DECISION_KINDS[kind]
            ) or leaves_budget(problem, stages, kind)
        elif form in (FORMULA, LANGUAGE):
            usable = ml_quest.is_composed(problem) or (
                form == LANGUAGE and problem_form(stages) == "text"
            )
        elif form is not None:
            usable = problem_form(stages) == form
        else:
            usable = bool(is_column_part(problem))
    except (HTTPException, OSError, *SHAPE_ERRORS):
        usable = False

    return usable


def origin_hint(
    copy: Path, kind: Optional[str] = None, form: Optional[str] = None
) -> tuple[str, str]:
    """
    コピーした問題の設定から, 候補に出す問題の設定と添える文を決める関数

    骨組みのプロジェクトと実験の problem.yaml は学習の時点のコピーで, 元の
    問題の設定 (ML-Pathfinder の保存場所) の場所を origin に持つ

    Parameters
    ----------
    copy: Path
        推論パッケージの上で見つけた problem.yaml
    kind: Optional[str] = None
        候補をつなぐ推論パッケージのデータの種類 (is_usable と同じ)
    form: Optional[str] = None
        候補をつなぐ推論パッケージの列でない出力の形 (is_usable と同じ)

    Returns
    ----------
    hint: tuple[str, str]
        候補の場所と, コピーか元かを伝える文
    """
    # 元の場所があり, 推論に渡せるなら元. 無いか使えなければコピー
    try:
        origin = ml_quest.problem_origin(read_problem(copy))
    except HTTPException:
        origin = None
    if origin is None:
        hint = (
            str(copy),
            "この問題には元の場所がありません (origin が無い)。コピーの場合は"
            "、問題の設定の段階で直した損得は届かないので、元があれば元を"
            "つないでください。"
        )
        return hint
    if Path(origin) != copy and is_usable(
        Path(origin), kind, form=form
    ):
        hint = (
            origin,
            f"学習の時点のコピー ({copy}) が指す元の問題です。"
            "問題の設定の段階で直した損得が推論に届きます。"
        )
        return hint
    hint = (
        str(copy),
        f"コピーが指す元の問題 ({origin}) が無いか推論に渡せないので、"
        "学習の時点のコピーを候補にしました。問題の設定の段階で直した損得は"
        "届きません。"
    )

    return hint


def find_hint(
    bundle_path: Path, home: Path, kind: Optional[str] = None,
    form: Optional[str] = None
) -> tuple[Optional[str], Optional[str]]:
    """
    推論パッケージの場所から上にたどり, 問題の設定のファイルの候補を探す関数

    骨組みのプロジェクトは problem.yaml を持ち, 学習の実験の中に推論パッケージを
    作るため. 見つけたファイルが元の場所を持つコピーなら, 元を候補にする

    Parameters
    ----------
    bundle_path: Path
        推論パッケージのディレクトリ
    home: Path
        このアプリの保存場所 (保存場所の中の推論パッケージは探さない)
    kind: Optional[str] = None
        推論パッケージのデータの種類 (パッケージに合う問題の設定を探す. is_usable と同じ)
    form: Optional[str] = None
        推論パッケージの列でない出力の形 (is_usable と同じ)

    Returns
    ----------
    found: tuple[Optional[str], Optional[str]]
        最初に見つけた, 推論に渡せる問題の設定のファイルの場所
        (元の場所を持つコピーなら元) と, コピーか元かを伝える文 (無ければ
        どちらも None)
    """
    # 保存場所の中とホームより上は探さない. 推論に渡せるものだけ
    found: tuple[Optional[str], Optional[str]] = (None, None)
    top = Path.home().resolve()
    place = bundle_path.resolve()
    if place.is_relative_to(home.resolve()):
        return found
    for _ in range(HINT_DEPTH + 1):
        if place == top or place == place.parent:
            break
        candidate = place / "problem.yaml"
        place = place.parent
        if not is_usable(candidate, kind, form=form):
            continue
        found = origin_hint(candidate, kind, form)
        return found

    return found


def named_columns(value: Any) -> list[str]:
    """
    レシピの手順の引数や当てはめた値から, 列の名前を取り出す関数

    Parameters
    ----------
    value: Any
        列の名前 1 つか並び (auto などの文字もそのまま 1 つの名前)

    Returns
    ----------
    names: list[str]
        列の名前 (並びでない値と空は空)
    """
    # 文字 1 つか, 文字の並び
    if isinstance(value, str):
        names = [value] if value else []
    elif isinstance(value, list):
        names = [str(item) for item in value if isinstance(item, str)]
    else:
        names = []

    return names


def recipe_columns(bundle: ml_inference.Bundle) -> Optional[list[str]]:
    """
    推論パッケージのデータセットの説明とレシピから, 学習のデータの列の名前を集める
    関数

    学習に使う列, 目的の列, レシピの手順が読む列 (当てはめた列を含む),
    読み込みの設定の列を合わせる. 手順で作った列 (ワンホットの列など) も
    入るので, 実際の列より多いことがある

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    columns: Optional[list[str]]
        列の名前 (表と時系列でない推論パッケージは None. 表の列が説明に残らないため)
    """
    # 表と時系列だけ (画像や文は学習に使う列を持たない)
    info = bundle.dataset.info
    if info.get("kind", "table") not in ("table", "timeseries"):
        return None
    names = [str(item.get("name")) for item in info.get("features") or []
             if isinstance(item, dict) and item.get("name") is not None]
    names += named_columns(info.get("target"))

    # 手順の引数と当てはめた値の列 (auto は列の名前でない)
    for step in bundle.dataset.recipe.get("steps") or []:
        if not isinstance(step, dict):
            continue
        state = step.get("state")
        if not isinstance(state, dict):
            state = {}
        for value in (step.get("columns"), step.get("by"), step.get("time"),
                      step.get("column"), state.get("columns")):
            names += [n for n in named_columns(value) if n != "auto"]
    split = bundle.dataset.recipe.get("split") or {}
    if isinstance(split, dict):
        names += named_columns(split.get("column"))

    # 読み込みの設定の列 (時刻の列など)
    source = info.get("source") or {}
    options = source.get("options") if isinstance(source, dict) else None
    for key, value in (options or {}).items():
        if str(key).endswith("_column"):
            names += named_columns(value)
    columns = list(dict.fromkeys(names))

    return columns


def training_columns(
    bundle: ml_inference.Bundle
) -> tuple[Optional[list[str]], bool]:
    """
    推論パッケージの学習に使ったデータの列の名前を返す関数 (推論するデータも同じ列
    を持つ)

    次の順で取る. 1. 元のデータの場所 (source.path. 手元の場所を残すバージョン
    1 の書き出し) が読めればそのファイルの列 2. 説明に残る入力の列
    (source.columns. 今の ML-EDA は手元の場所の代わりに残す) 3. 説明と
    レシピから集めた列 (自動で見つけた時刻の列などが抜けるので, 列が全てとは
    限らない)

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    found: tuple[Optional[list[str]], bool]
        列の名前 (どこからも分からなければ None) と, 列が全てか (1 と 2 は
        True, 3 は False)
    """
    # 元のデータの場所の 1 行目, 説明の入力の列, 説明とレシピの順
    source = bundle.dataset.info.get("source") or {}
    if not isinstance(source, dict):
        source = {}
    path = source.get("path")
    if path:
        try:
            found = (ml_quest.read_columns(str(path)), True)
            return found
        except (OSError, *SHAPE_ERRORS):
            pass
    listed = source.get("columns")
    if isinstance(listed, list) and listed:
        found = ([str(name) for name in listed], True)
        return found
    found = (recipe_columns(bundle), False)

    return found


def problem_form(stages: dict[str, Any]) -> Optional[str]:
    """
    問題の設定の出力の形を, 推論パッケージの出力の形の呼び方で返す関数

    Parameters
    ----------
    stages: dict[str, Any]
        問題の設定の受け渡し (ml_quest.handoff)

    Returns
    ----------
    form: Optional[str]
        出力の形 (ML-Inference の FORM_NAMES の鍵. 領域は mask, 3D の形は
        point_cloud. 合うテンプレートの無い問題は出力の形を自由に書くので None)
    """
    output = stages["part"]["output"]
    if output is None:
        return None
    output = str(output)
    form = PROBLEM_FORMS.get(output, output)

    return form


def learned_target(bundle: ml_inference.Bundle) -> Optional[str]:
    """
    推論パッケージが学習のデータのどの列を当てるかを返す関数

    1 期先から N 期先までの全てを当てるデータセットでは, 説明の目的の列は先へ
    ずらして作った列 (y_lead1 など) になる. 元の列 (y) はレシピに残る

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    target: Optional[str]
        目的の列 (分からなければ None)
    """
    recipe = bundle.dataset.recipe
    ranged = any(
        step.get("op") == "lead" and step.get("mode") == "range"
        for step in recipe.get("steps") or []
    )
    named = bundle.dataset.info.get("target")
    target: Optional[str] = (
        (recipe.get("target") or named) if ranged else named
    )

    return target


def target_issues(
    bundle: ml_inference.Bundle, target: Optional[str]
) -> list[str]:
    """
    問題の設定の目的の列と推論パッケージの目的の列の食い違いを文で返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    target: Optional[str]
        問題の設定の目的の列 (受け渡しの data.target)

    Returns
    ----------
    issues: list[str]
        食い違いの文 (どちらかが無いか, 同じなら空)
    """
    issues = []
    bundle_target = learned_target(bundle)
    if target and bundle_target and target != bundle_target:
        issues.append(
            f"問題の目的変数の列 {target} と、推論パッケージの目的変数の列 "
            f"{bundle_target} が違います (別の問題かもしれません)。"
        )

    return issues


def output_issues(
    bundle: ml_inference.Bundle, stages: dict[str, Any], form: str
) -> list[str]:
    """
    列でない出力の推論パッケージと, つないだ問題の設定の食い違いを文で返す
    関数

    出力の形ごとの結論 (文, 時間の区間など) は問題の設定の意思決定と結論の
    決め方を読まないので, 比べるのは目的の列と出力の形だけにする

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    stages: dict[str, Any]
        問題の設定の受け渡し (ml_quest.handoff)
    form: str
        推論パッケージの出力の形

    Returns
    ----------
    issues: list[str]
        食い違いの文 (無ければ空)
    """
    issues = target_issues(bundle, stages["data"]["target"])
    # 合うテンプレートの無い問題の出力の形は自分の言葉なので, 比べない
    found = problem_form(stages)
    if found is not None and found != form:
        names = ml_inference.FORM_NAMES
        issues.append(
            f"問題の出力の形 {names.get(found, found)} と、推論パッケージの"
            f"出力の形 {names.get(form, form)} が違います (別の問題かもしれ"
            "ません)。"
        )

    return issues


def issues_of(
    bundle: ml_inference.Bundle, target: Optional[str],
    decision: Optional[dict[str, Any]], conclusion: dict[str, Any]
) -> list[str]:
    """
    問題の設定から読んだ値と推論パッケージの食い違いを文で返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    target: Optional[str]
        問題の設定の目的の列 (受け渡しの data.target)
    decision: Optional[dict[str, Any]]
        問題の設定の意思決定 (ML-Inference の形)
    conclusion: dict[str, Any]
        推論パッケージの既定値に問題の設定の値を重ねた結論の決め方

    Returns
    ----------
    issues: list[str]
        食い違いの文 (無ければ空)
    """
    # 目的の列, 意思決定の型と推論パッケージのタスクと列, 結論の決め方
    issues = target_issues(bundle, target)
    # 「データに無い」の通知は列が全て分かる場合だけ (説明とレシピから
    # 集めた列では, 自動で見つけた列を誤って無いと通知するため)
    known, complete = training_columns(bundle)
    columns = known if complete else None
    if decision:
        issues += [
            f"意思決定: {inner(message)}。" for message in
            ml_inference.check_decision(
                decision, bundle, columns, with_current=False
            )
        ]

    # 今のやり方の決まりの列は学習のデータで確かめる (たどり直しで初めて
    # エラーになる前に)
    rule = (decision or {}).get("current")
    if isinstance(rule, dict) and columns:
        issues += [
            f"今のやり方: {inner(message)}。" for message in
            ml_inference.check_baseline(rule, columns)
            if "データにありません" in message
        ]
    issues += [
        f"結論の決め方: {inner(message)}。" for message in
        ml_inference.check_rules(conclusion, bundle.task, bundle.classes)
    ]

    # まとめる列は推論するデータの列 (学習のデータで確かめる)
    group = conclusion.get("group_by")
    if columns and isinstance(group, str) and group not in columns:
        issues.append(
            f"結論の決め方: まとめる列 {group} が推論パッケージの学習のデータに"
            "ありません (このままでは推論がエラーになります)。"
        )

    return issues


def bundle_time(bundle: ml_inference.Bundle) -> Optional[str]:
    """
    推論パッケージが使う, 過去の値を作る手順の時刻の列を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    time: Optional[str]
        時刻でずらす手順の時刻の列 (1 つだけの場合. 無ければ None)
    """
    # レシピの lag の手順の time
    times = {
        str(step["time"]) for step in bundle.dataset.recipe.get("steps", [])
        if step.get("op") == "lag" and step.get("time")
    }
    time = next(iter(times)) if len(times) == 1 else None

    return time


def with_baseline(
    problem: dict[str, Any], decision: Optional[dict[str, Any]],
    fallback_time: Optional[str] = None
) -> tuple[Optional[dict[str, Any]], list[str]]:
    """
    問題の設定の今のやり方 (action.current) を, たどり直しで比べる今のやり方
    の決まりとして意思決定の current に入れる関数

    量を決める型は, 列, k 期前, 平均を ML-Inference の決まりにする (決まり
    の値は置いた後の量なので, 今ある量があっても意味が同じ). 選ぶと振り分け
    は受け渡しの列の名前のまま

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    decision: Optional[dict[str, Any]]
        受け渡しの意思決定 (ML-Inference の形)
    fallback_time: Optional[str] = None
        問題の設定に時刻の列が無い場合の時刻の列 (推論パッケージの過去の値の手順の
        時刻の列. 系列を分ける列も推論パッケージの手順から ML-Inference が補う)

    Returns
    ----------
    result: tuple[Optional[dict[str, Any]], list[str]]
        今のやり方を入れた意思決定と, 入れられなかった理由の文
    """
    # 量を決める型で, 今のやり方を書いた場合だけ
    current = active_value(problem, "action.current")
    notes: list[str] = []
    if not decision or decision.get("type") != "quantity" or not (
        isinstance(current, dict)
    ):
        result = (decision, notes)
        return result
    if current.get("type") == "column":
        rule: dict[str, Any] = {"type": "column",
                                "column": current.get("column")}
        result = ({**decision, "current": rule}, notes)
        return result

    # k 期前と平均: 時刻の列 (予測の時刻の列, 分割の時刻の列, 推論パッケージの
    # 過去の値の手順の順), 系列を分ける列, 1 期の間隔 (データを入れた
    # ときに求めた値. 無ければ推論するデータの時刻の差から)
    time = active_value(problem, f"{PART}.time_column") or active_value(
        problem, f"{PART}.split_time_column"
    )
    rule = {"type": current.get("type"), "periods": current.get("periods")}
    if time:
        rule["time"] = time
        rule["by"] = list(active_value(problem, f"{PART}.series_by") or [])
    elif fallback_time:
        rule["time"] = fallback_time
    else:
        notes.append(
            "今のやり方 (k 期前と平均) は時刻の列で数えるので、問題にも"
            "推論パッケージの過去の値の手順にも時刻の列が無いと、バックテストで比べません。"
        )
        result = (decision, notes)
        return result
    seconds = get_value(problem, "data.interval_seconds")
    if isinstance(seconds, (int, float)) and seconds >= 1:
        rule["freq"] = f"{int(seconds)}s"
    result = ({**decision, "current": rule}, notes)

    return result


def decision_view(
    bundle: ml_inference.Bundle, problem: dict[str, Any],
    stages: dict[str, Any], kind: str
) -> dict[str, Any]:
    """
    判断だけを読む推論パッケージにつないだ問題の設定から, 推論の欄の既定の判断を
    読む関数

    型の合う判断 (DECISION_KINDS) だけを既定にする. 結論の決め方は使わない

    Parameters
    ----------
    bundle: ml_inference.Bundle
        異常の度合い, 効果, 値段, 需要の推論パッケージ
    problem: dict[str, Any]
        問題の設定
    stages: dict[str, Any]
        受け渡しの値
    kind: str
        推論パッケージのデータの種類 (DECISION_KINDS の鍵)

    Returns
    ----------
    view: dict[str, Any]
        handled (常に偽), decision (型の合う問題の設定の判断. 無ければ
        None), unasked (配る数の上限を聞かない課題か), conclusion (推論
        パッケージの既定値のまま), basis, text, issues
    """
    # 型の合わない判断 (役割が違う, 判断を答えていない) は使わない
    decision = stages["inference"].get("decision")
    conclusion = dict(bundle.info.get("conclusion") or {})
    view: dict[str, Any]
    if not isinstance(decision, dict) or (
        decision.get("type") != DECISION_KINDS[kind]
    ):
        unasked = leaves_budget(problem, stages, kind)
        view = {
            "handled": False, "decision": None, "unasked": unasked,
            "conclusion": conclusion, "basis": None, "issues": [],
            "text": (
                "この課題では、配る数の上限を問題の設定で聞きません。推論の欄に"
                "上限を書くと、効果の高い順にその数まで、配る相手を選びます。"
                "空のままなら、効果の見積もりだけを出します。"
            ) if unasked else (
                "この問題にはこの推論パッケージに合う判断が無いので、使いません。"
                "推論の欄の既定は推論パッケージの既定値のままです。"
            ),
        }
        return view
    view = {
        "handled": False, "decision": decision, "unasked": False,
        "conclusion": conclusion,
        "basis": active_value(problem, "action.basis"),
        "text": decision_text(decision),
        "issues": [],
    }

    return view


def part_name(part: dict[str, Any]) -> str:
    """
    受け渡しの役割を, 画面に出す短い名前にする関数

    Parameters
    ----------
    part: dict[str, Any]
        受け渡しの part (role, target_kind など)

    Returns
    ----------
    name: str
        役割の名前 (正解の種類があれば添える)
    """
    # 予測と生成では正解の種類も (点群, 画像の領域など)
    role = part.get("role")
    name = ROLE_NAMES.get(str(role), str(role))
    kind = part.get("target_kind")
    if kind:
        name += f"、正解の種類は{KIND_NAMES.get(str(kind), str(kind))}"

    return name


def linked_view(
    entry: dict[str, Any], path: Path, problem: dict[str, Any]
) -> dict[str, Any]:
    """
    問題の設定から推論の値を読み, 画面に出す形にする関数

    列の予測でない役割は推論の値を持たないため, 推論パッケージの既定値の
    結論の決め方と, まだ扱わないことの文を返す. 列でない出力の推論パッケージ
    (文, 時間の区間など) は, 出力の形ごとの結論を作ることの文と, 出力の形と
    目的の列の食い違いを返す. 判断だけを読む推論パッケージ (異常
    の度合い, 効果, 値段, 需要) は, 型の合う判断を返す (結論の決め方
    は推論パッケージの既定値のまま)

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    path: Path
        problem.yaml
    problem: dict[str, Any]
        問題の設定 (バージョン 2. バージョン 1 は読んだときに移したもの.
        段に分けた問題は, 推論パッケージを作った段だけにして読む)

    Returns
    ----------
    view: dict[str, Any]
        name, path, version, created_at, role (役割の名前), handled
        (推論の結論を扱う役割か), output (列でない出力の推論パッケージの
        出力の形の名前. 他は None), decision, conclusion, horizon,
        basis (損得の根拠), text (意思決定の文), issues (推論パッケージとの食い違い),
        unasked (判断だけを読む推論パッケージで, 配る数の上限を聞かない課題か),
        guard_note (列の予測でない役割で, ガードレール指標を推論の段階で
        数えないことの文. 無ければ None)

    Raises
    ----------
    HTTPException
        後ろの段階に渡せない問題の設定, 推論パッケージを作った段が分からない段に
        分けた問題と, 読めない推論パッケージは 422
    """
    # 渡せる問題の設定かの確認 (機械学習を使わない, 直すところがある場合
    # は断り). 段に分けた問題は推論パッケージを作った段
    problem = bundle_problem(problem, entry)
    form = bundle_form(str(entry["path"]))
    # (文を出力する役割の問題につないだ言語モデルは, 文の形の推論パッケージと同じ)
    if form == LANGUAGE and not ml_quest.is_composed(problem):
        form = "text"
    try:
        stages = handoff_once(problem)
        # 問題の意思決定と結論の決め方は, 列の出力の推論パッケージにだけ使う
        handled = is_column_part(problem) and form is None
    except SHAPE_ERRORS as error:
        raise HTTPException(
            422, f"問題を推論に渡せません: {inner(error)}。"
        ) from error
    try:
        # (陽性クラスは, 問題と同じくデータに書いてある値で扱う)
        bundle = worded(light_bundle(str(entry["path"])))
    except Exception as error:
        message = unit_hint(error) or f"推論パッケージを読めません: {inner(error)}。"
        raise mark_user_code(HTTPException(422, message)) from error

    inference = stages["inference"]
    role = part_name(stages["part"])
    head = {
        "name": problem["name"], "path": str(path),
        "version": version_of(path),
        "created_at": str(problem["created_at"]), "role": role,
        "horizon": None,
        "output": None if form in (None, FORMULA, LANGUAGE)
        else ml_inference.FORM_NAMES.get(form, form),
    }
    # 判断だけを読む推論パッケージ (異常の度合い, 効果, 値段, 需要) は, 型の合う
    # 判断だけを推論の欄の既定に
    kind = bundle_kind(str(entry["path"]))
    head["guard_note"] = guard_note(problem, handled)
    if kind in DECISION_KINDS:
        view = {**head, **decision_view(bundle, problem, stages, kind)}
        return view

    # 結論の決め方は推論パッケージの既定値に重ね, 意思決定は問題の設定のまま
    decision, notes = with_baseline(
        problem,
        spoken(bundle, inference["decision"]) if handled else None,
        bundle_time(bundle)
    )
    conclusion = {
        **(bundle.info.get("conclusion") or {}), **inference["conclusion"]
    }
    if form == FORMULA:
        text = (
            "書いた式で学習する問題です。この推論パッケージは、その式で使う値を"
            "求めるので、意思決定は付けません。"
        )
    elif form == LANGUAGE:
        text = (
            "書いた式で学習する問題です。この推論パッケージは、学習した言語モデルに"
            "文を書かせるので、意思決定は付けません。"
        )
    elif form is not None:
        text = (
            f"この問題の出力は{head['output']}です。意思決定は付けず、結論は"
            "出力の形ごとの決め方で出します。"
        )
    elif not handled:
        # 後から「合うテンプレートは無い」に替えた問題は, 役割の名前で言うと通じない
        text = (
            "合うテンプレートの無い問題なので、問題の設定からは結論の決め方を"
            "決められません。" if ml_quest.is_own(problem)
            else f"この問題の役割 ({role}) の推論の結論はまだ扱いません。"
        ) + "意思決定と結論の決め方は推論パッケージの既定値のままです。"
    elif decision:
        text = decision_text(decision)
    else:
        # 作る課題と知る課題は損得を聞かないので, 人が決めるとは書かない
        reading = (
            "予測をそのまま使う" if skips_payoff(problem)
            else "予測を見て人が決める"
        )
        text = f"{ml_quest.DECISION_TYPE_NAMES['none']} ({reading})"
    view = {
        **head, "handled": handled,
        "decision": decision, "conclusion": conclusion,
        "horizon": inference["horizon"],
        "basis": active_value(problem, "action.basis") if handled else None,
        "text": text,
        "issues": notes + issues_of(
            bundle, stages["data"]["target"], decision, conclusion
        ) if handled else (
            [] if form in (None, FORMULA, LANGUAGE)
            else output_issues(bundle, stages, form)
        ),
    }

    return view


def guard_note(problem: dict[str, Any], handled: bool) -> Optional[str]:
    """
    列の予測でない役割の問題の設定で, ガードレール指標を推論の段階で数え
    ないことの文を返す関数

    推論の段階で数えられるのは, 過去のデータをたどれる列の予測のバック
    テストだけなので, 他の役割では確かめるのはユーザーだと通知する

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    handled: bool
        列の予測の役割か

    Returns
    ----------
    note: Optional[str]
        文 (列の予測か, ガードレール指標を答えていなければ None)
    """
    # 答えたガードレール指標の名前 (要らない問いの古い答えは除く)
    name = active_value(problem, "issue.guard.name")
    if handled or not isinstance(name, str) or not name.strip():
        return None
    note = (
        f"ガードレール指標「{name.strip()}」は、推論の段階では数えません。"
        "この指標はユーザーが確認します (試すときも使い始めた後も、問題に"
        "書いた測り方で測ります)。"
    )

    return note


def bundle_kind(path: str) -> Optional[str]:
    """
    推論パッケージの説明に書かれたデータの種類を返す関数

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    kind: Optional[str]
        データの種類 (NO_PROBLEM_KINDS は問題の設定を読まない推論パッケージ.
        読めないパッケージは None)
    """
    # 一覧と同じキャッシュした説明 (読めない推論パッケージは, 今までどおり読んで理由を出す)
    try:
        description, _ = describe(path)
    except Exception:
        return None
    found = description.get("kind")
    kind = found if isinstance(found, str) else None

    return kind


def bundle_form(path: str) -> Optional[str]:
    """
    推論パッケージの説明に書かれた, 列でない出力の形を返す関数

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    form: Optional[str]
        出力の形 (文, 時間の区間など. ML-Inference の FORM_NAMES の鍵).
        書いた式で求める値は正解と同じ形とは限らないので, 形によらず FORMULA.
        言語モデルは LANGUAGE.
        列の出力と読めない推論パッケージと, 判断だけを読む推論パッケージ
        (DECISION_KINDS. 問題は判断の型で選ぶ) は None
    """
    # 一覧と同じキャッシュした説明 (bundle_kind と同じ)
    if bundle_kind(path) in DECISION_KINDS:
        return None
    try:
        description, _ = describe(path)
    except Exception:
        return None
    if description.get("formula"):
        return FORMULA
    if description.get("language"):
        return LANGUAGE
    if description.get("column_output") is not False:
        return None
    found = (description.get("output") or {}).get("form")
    form = found if isinstance(found, str) else None

    return form


def problem_state(
    entry: dict[str, Any], home: Path, problems_dir: Path,
    project: Optional[str] = None
) -> dict[str, Any]:
    """
    推論パッケージにつないだ問題の設定の今の状態を返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    home: Path
        このアプリの保存場所 (候補を探さない場所)
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所
    project: Optional[str] = None
        ML-Studio で選んだプロジェクト (問題の設定の識別子. 推論パッケージの上に候補が
        無い場合の候補にする)

    Returns
    ----------
    state: dict[str, Any]
        path (つないだ場所. 無ければ None), problem_id (つないだ場所が保存
        場所の問題の設定なら識別子), linked (読んだ値. 読めなければ None),
        error (読めない理由), hint (つないでいない場合の候補), hint_note
        (候補がコピーか元かを伝える文), hint_project (候補が ML-Studio で選んだ
        プロジェクトの問題の設定か)
    """
    # 問題の設定の欄を出さない推論パッケージは, 問題の設定の読み込みも候補の探索も
    # 無し (画面が推論パッケージと並べて要求しても, 結論と意思決定に使わない設定.
    # 並べる件数と反応の表の列, 返す件数と待ち時間の上限は, 推論パッケージが問題の
    # 設定からコピーした値. 群の数と列, 回せる件数の上限, 配る数の上限,
    # 値段の候補と上限, 発注の損と上限は実験の成果物からコピーした値)
    text = entry.get("problem")
    state: dict[str, Any]
    kind = bundle_kind(str(entry["path"]))
    form = bundle_form(str(entry["path"]))
    if not uses_problem(kind):
        place = text if isinstance(text, str) else None
        state = {"path": place, "problem_id": stored_id(place, problems_dir),
                 "linked": None, "error": None, "hint": None,
                 "hint_note": None, "hint_project": False}
        return state

    # つないでいなければ候補だけ. 推論パッケージの上に候補が無ければ, ML-Studio で選んだ
    # プロジェクトの問題の設定 (推論に渡せるもの) の候補
    if not isinstance(text, str):
        hint, note = find_hint(
            Path(str(entry["path"])), home, kind, form
        )
        chosen = project_file(project, problems_dir)
        from_project = hint is None and chosen is not None and is_usable(
            chosen, kind, form=form
        )
        if from_project and chosen is not None:
            hint = str(chosen.resolve())
            note = None
        state = {"path": None, "problem_id": None, "linked": None,
                 "error": None, "hint": hint, "hint_note": note,
                 "hint_project": from_project}
        return state

    # 置き換わったか読めなくなった場合は理由 (つなぎは外さない)
    state = {"path": text, "problem_id": stored_id(text, problems_dir),
             "linked": None, "error": None, "hint": None,
             "hint_note": None, "hint_project": False}
    try:
        path = problem_file(text)
        problem = read_problem(path)
        created = entry.get("problem_created")
        if created and str(problem.get("created_at")) != created:
            raise HTTPException(
                422, f"{path} がつないだときと別の問題で上書きされて"
                "います。"
            )
        state["linked"] = linked_view(entry, path, problem)
    except HTTPException as error:
        state["error"] = str(error.detail)

    return state


def outside(path: Path, problems_dir: Path) -> bool:
    """
    保存場所の <識別子>/problem.yaml が, 保存場所の外を指すか, 普通のファイル
    でないかを返す関数

    Parameters
    ----------
    path: Path
        保存場所の <識別子>/problem.yaml
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所

    Returns
    ----------
    outside: bool
        保存場所の外を指すリンクか, problem.yaml がリンクなら真
    """
    try:
        found = (
            path.parent.resolve().parent != problems_dir.resolve()
            or path.is_symlink()
        )
    except (OSError, RuntimeError):
        found = True

    return found


def project_reason(
    project: str, problems_dir: Path, kind: Optional[str] = None,
    entry: Optional[dict[str, Any]] = None, form: Optional[str] = None
) -> Optional[str]:
    """
    ML-Studio で選んだ問題を推論パッケージにつなげない理由を返す関数 (問題の候補と同じ
    確認. つなげれば None)

    Parameters
    ----------
    project: str
        問題の設定の識別子
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所
    kind: Optional[str] = None
        つなぐ推論パッケージのデータの種類 (is_usable と同じ)
    entry: Optional[dict[str, Any]] = None
        つなぐ推論パッケージの登録 (is_usable と同じ)
    form: Optional[str] = None
        つなぐ推論パッケージの列でない出力の形 (is_usable と同じ)

    Returns
    ----------
    reason: Optional[str]
        つなげない理由 (保存場所に無い, 推論に渡せない)
    """
    # 保存場所の外を指す識別子と, 無いファイルと, 推論に渡せない問題
    reason: Optional[str] = None
    path = project_file(project, problems_dir)
    if path is None or not path.is_file() or outside(path, problems_dir):
        reason = f"問題 {project} が問題の設定の段階の保存先にありません。"
    elif not is_usable(path, kind, entry, form):
        if kind in DECISION_KINDS:
            why = "この推論パッケージに合う判断が無い"
        elif form == FORMULA:
            why = "式を書いて学習する問題でない"
        elif form == LANGUAGE:
            why = "式を書いて学習する問題でも、文を出力する問題でもない"
        elif form is not None:
            why = (
                "問題の出力の形が推論パッケージの出力の形 "
                f"({ml_inference.FORM_NAMES.get(form, form)}) と違う"
            )
        else:
            why = "役割が列の予測でない"
        reason = (
            f"問題 {project} は推論に渡せません ({why}か、問題の設定の段階で"
            "直すところがあります)。"
        )

    return reason


def project_link(
    place: Path, project: str, problems_dir: Path,
    origin: Optional[dict[str, str]] = None
) -> tuple[dict[str, str], Optional[str]]:
    """
    登録する推論パッケージに, ML-Studio で選んだ問題 (保存場所の <識別子>/problem.yaml)
    をつなぐ登録の項目を作る関数

    登録と同じ書き込みでつなぐので, つなぎの途中で失敗しても登録は残る
    (つなげない理由は全て文にして返す)

    Parameters
    ----------
    place: Path
        推論パッケージのディレクトリ
    project: str
        問題の設定の識別子
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所
    origin: Optional[dict[str, str]] = None
        推論パッケージの出どころ (`made_from` など. 登録の項目と同じ形). 段に分けた
        問題は, 推論パッケージの場所と出どころからパッケージを作った段を選んでつなぐ

    Returns
    ----------
    linked: tuple[dict[str, str], Optional[str]]
        登録に足す項目 (`problem` と `problem_created`. つなげなければ空)
        と, つなげなかった理由 (つないだら None)
    """
    # 問題の候補と同じ確認 (読めて, 受け渡しが通り, 推論パッケージに合う問題だけ)
    try:
        kind = bundle_kind(str(place))
        if not uses_problem(kind):
            return {}, "この推論パッケージは問題を使わないので、つないでいません。"
        entry = {**(origin or {}), "path": str(place)}
        reason = project_reason(
            project, problems_dir, kind, entry, bundle_form(str(place))
        )
        path = project_file(project, problems_dir)
        if reason is not None or path is None:
            return {}, reason
        found = problem_file(str(path))
        problem = read_problem(found)
        linked_view(entry, found, problem)
    except HTTPException as error:
        return {}, str(error.detail)
    except Exception as error:
        # 例外の文は問題の設定の中身を含みうるので, 型だけを残す
        LOGGER.warning("問題をつなげません: %s", type(error).__name__)
        return {}, "問題を読めません (問題の設定か推論パッケージを確認してください)。"

    return {
        "problem": str(found), "problem_created": str(problem["created_at"])
    }, None


@router.get("/project-problem")
def get_project_problem(
    request: Request, project: str = Query(max_length=200)
) -> dict[str, Any]:
    """
    ML-Studio で選んだ問題を, 学習の結果から作る推論パッケージにつなげるかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    project: str
        問題の設定の識別子

    Returns
    ----------
    state: dict[str, Any]
        usable (つなげるか), reason (つなげない理由)
    """
    # 作る推論パッケージの種類はまだ分からないので, 列の予測のパッケージとしての確認
    reason = project_reason(project, request.app.state.problems_dir)
    state = {"usable": reason is None, "reason": reason}

    return state


@router.get("/bundles/{bundle_id}/problem")
def get_problem(
    request: Request, bundle_id: str, project: Optional[str] = None
) -> dict[str, Any]:
    """
    推論パッケージにつないだ問題の設定から読んだ推論の値を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id
    project: Optional[str] = None
        ML-Studio で選んだプロジェクト (問題の設定の識別子. つないでいない推論パッケージ
        の候補に使う)

    Returns
    ----------
    state: dict[str, Any]
        path, problem_id, linked, error, hint, hint_note, hint_project
    """
    # 推論のたびの読み直し (キャッシュしない)
    state = problem_state(
        find_bundle(request, bundle_id), get_store(request).home,
        request.app.state.problems_dir, project
    )

    return state


@router.put("/bundles/{bundle_id}/problem")
def link_problem(
    request: Request, bundle_id: str, body: ProblemLink,
    project: Optional[str] = None
) -> dict[str, Any]:
    """
    推論パッケージに問題の設定をつなぐか, つなぎを外す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id
    body: ProblemLink
        問題の設定の場所 (空で外す)
    project: Optional[str] = None
        ML-Studio で選んだプロジェクト (問題の設定の識別子. 外した後の候補に
        使う)

    Returns
    ----------
    state: dict[str, Any]
        つないだ後の状態 (path, problem_id, linked, error, hint,
        hint_note, hint_project)

    Raises
    ----------
    HTTPException
        無い場所は 404, 問題の設定を使わない種類の推論パッケージにつなぐ場合は 400,
        推論に渡せない問題の設定は 422
    """
    # つなぐ前に, 読めて推論に渡せることの確認
    entry = find_bundle(request, bundle_id)
    store = get_store(request)
    if not (body.path or "").strip():
        try:
            entry = store.link_problem(bundle_id, None)
        except KeyError as error:
            raise HTTPException(
                404, f"推論パッケージ {bundle_id} が見つかりません。"
            ) from error
        state = problem_state(
            entry, store.home, request.app.state.problems_dir, project
        )
        return state
    # 問題の設定を使わない種類の推論パッケージ (並べる, 検索など) にはつながない
    if not uses_problem(bundle_kind(str(entry["path"]))):
        raise HTTPException(
            400, "この推論パッケージは問題を使わないので、つなげません。"
        )
    path = problem_file(str(body.path))
    problem = read_problem(path)
    linked_view(entry, path, problem)
    try:
        entry = store.link_problem(
            bundle_id, str(path), str(problem["created_at"])
        )
    except KeyError as error:
        raise HTTPException(
            404, f"推論パッケージ {bundle_id} が見つかりません。"
        ) from error
    state = problem_state(
        entry, store.home, request.app.state.problems_dir, project
    )

    return state
