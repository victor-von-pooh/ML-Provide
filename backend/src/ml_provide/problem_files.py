"""
推論パッケージにつないだ問題の設定 (ML-Quest の problem.yaml) のファイルの読み込み

問題の設定の画面 (problems) と, 結果のたどり直し (api) の両方が読むので,
どちらにも依らない保存場所に分ける
"""

from pathlib import Path
from typing import Any, Optional

import ml_quest
import yaml
from fastapi import HTTPException
from ml_quest.apply import conclusion_scope
from ml_quest.check import choice_label
from ml_quest.handoff import training_of
from ml_quest.parts import part_name

from ml_provide.one_request import once, real_place
from ml_provide.part_names import part_title
from ml_provide.sentences import inner
from ml_provide.terms import terms_of

# 問題の設定のファイルを読めないときの例外
READ_ERRORS = (OSError, ValueError, yaml.YAMLError)

# 問題の設定の形が崩れているときに ML-Quest から出る例外
SHAPE_ERRORS = (ValueError, TypeError, AttributeError, KeyError)

# 問題の設定のファイルの拡張子
SUFFIXES = (".yaml", ".yml")

# ML-Found の実験の出力先 (プロジェクトのディレクトリから)
OUTPUTS = "outputs"

# 推論パッケージを作った段が分からないときの文
NO_PART = (
    "段に分けた問題ですが、この推論パッケージがどの段の学習の結果から"
    "作られたか分かりません (段の学習のプロジェクトの実験から作った"
    "推論パッケージだけをつなげます)。"
)

# 問題の設定の欄を出さず, 問題の設定を読まない推論パッケージの種類 (雑音だけ,
# 並べる, 群分け, 学習済みのモデル, 検索. 結論と意思決定に問題の設定を使わず,
# 件数と列は推論パッケージが問題の設定か実験の成果物からコピーする. 学習済みの
# モデルと検索の推論パッケージは学習しない作り方の問題から作ったもので,
# その作り方は問題の設定で選べなくなり, 合う問題の設定が無い)
NO_PROBLEM_KINDS = frozenset({"noise", "rank", "group", "ready", "search"})

# 問題の設定の判断だけを推論の欄の既定にする推論パッケージの種類と, 読む判断の型
# (異常の度合いは振り分け, 効果は配る判断, 値段は値段の判断, 需要は発注
# の判断. 結論の決め方は使わない)
DECISION_KINDS: dict[str, str] = {
    "anomaly": "triage", "uplift": "treat", "price": "price",
    "demand": "order",
}


def uses_problem(kind: Optional[str]) -> bool:
    """
    推論パッケージの種類から, 問題の設定の欄を出すかを返す関数

    Parameters
    ----------
    kind: Optional[str]
        推論パッケージの説明に書かれたデータの種類 (読めないパッケージは None)

    Returns
    ----------
    uses: bool
        問題の設定の欄を出すか (種類の分からない推論パッケージは出す)
    """
    uses = kind not in NO_PROBLEM_KINDS

    return uses


def problem_file(text: str) -> Path:
    """
    画面から受け取った問題の設定の場所を, problem.yaml の絶対パスにする
    関数

    Parameters
    ----------
    text: str
        problem.yaml か, それが入ったディレクトリ (~ から書ける)

    Returns
    ----------
    path: Path
        problem.yaml の絶対パス

    Raises
    ----------
    HTTPException
        無い場合は 404, YAML のファイルでない場合は 422
    """
    # ディレクトリなら中の problem.yaml (読めない場所の形は 422)
    try:
        path = real_place(Path(text.strip()).expanduser())
        if path.is_dir():
            path = path / "problem.yaml"
        found = path.is_file()
    except (OSError, ValueError, RuntimeError) as error:
        raise HTTPException(
            422, f"問題の場所として読めません: {inner(error)}。"
        ) from error
    if not found:
        raise HTTPException(404, f"問題 {path} が見つかりません。")
    if path.suffix.lower() not in SUFFIXES:
        raise HTTPException(
            422, f"{path.name} は YAML のファイル (.yaml) ではありません。"
        )

    return path


def load_problem(path: Path) -> dict[str, Any]:
    """
    問題の設定のファイルを ML-Quest で読む関数

    進みを 1 件返す間に, 同じ問題の設定が何度も要る. 1 回の要求の中では,
    変わっていないファイルを読み直さない

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定 (同じものを何度も返すので, 書き換えない. 例外は
        ML-Quest の load_problem と同じ)
    """
    # 読む前に取った目印なので, 途中で書き換わっても次は読み直す
    try:
        status = path.stat()
    except (OSError, ValueError):
        found: dict[str, Any] = ml_quest.load_problem(path)
        return found
    key = (
        "load_problem", status.st_dev, status.st_ino, status.st_size,
        status.st_mtime_ns, status.st_ctime_ns
    )
    problem: dict[str, Any] = once(key, lambda: ml_quest.load_problem(path))

    return problem


def handoff_once(problem: dict[str, Any]) -> dict[str, Any]:
    """
    問題の設定を ML-Quest で後ろの段階に渡す形にする関数

    つないだ推論パッケージごとに同じ問題を確かめ直すと遅いので, 1 回の
    要求の中では, load_problem が返した同じ問題を 1 回だけ確かめる

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (段が 1 つ)

    Returns
    ----------
    stages: dict[str, Any]
        ML-Quest の handoff の値 (書き換えない. 例外は handoff と同じ)
    """
    # (問題も一緒に残し, 同じ id が別の問題に使われないようにする)
    found: tuple[dict[str, Any], dict[str, Any]] = once(
        ("handoff", id(problem)),
        lambda: (problem, ml_quest.handoff(problem))
    )
    stages = found[1]

    return stages


def read_problem(path: Path) -> dict[str, Any]:
    """
    問題の設定を読み, 問題の設定のファイルであることを確かめる関数

    Parameters
    ----------
    path: Path
        problem.yaml

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定

    Raises
    ----------
    HTTPException
        読めない場合と, 問題の設定のファイルでない場合 (推論パッケージの設定など)
        は 422
    """
    # バージョンの番号の他に, 名前と作った時刻 (ML-Quest が必ず書く) を持つこと
    try:
        problem = load_problem(path)
    except READ_ERRORS as error:
        raise HTTPException(
            422, f"問題を読めません: {inner(error)}。"
        ) from error
    if not isinstance(problem.get("name"), str) or not problem.get(
        "created_at"
    ):
        raise HTTPException(
            422, f"{path.name} は問題のファイルではありません。"
        )

    return problem


def from_project(entry: dict[str, Any], project: Optional[str]) -> bool:
    """
    推論パッケージの出どころが, 学習のプロジェクトの出力先の下にあるかを返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録 (path, copied_from, made_from を見る)
    project: Optional[str]
        学習のプロジェクトの場所 (記録が無ければ None)

    Returns
    ----------
    found: bool
        出力先の下にあれば True (読めない場所は飛ばす)
    """
    # 実際のパスどうしの比べ
    if not project:
        return False
    try:
        root = real_place(Path(project) / OUTPUTS)
    except (OSError, RuntimeError, ValueError):
        return False
    found = False
    for key in ("path", "copied_from", "made_from"):
        text = entry.get(key)
        if not isinstance(text, str):
            continue
        try:
            place = real_place(Path(text).expanduser())
        except (OSError, RuntimeError, ValueError):
            continue
        found = found or place.is_relative_to(root)

    return found


def bundle_problem(
    problem: dict[str, Any], entry: dict[str, Any]
) -> dict[str, Any]:
    """
    段に分けた問題を, 推論パッケージを作った段だけを持つ問題の設定にする関数

    推論パッケージの出どころがどの段の学習のプロジェクトの出力先の下にあるかで段を
    選ぶ (ML-Quest の part_problem). 段が 1 つの問題はそのまま返す

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    entry: dict[str, Any]
        推論パッケージの登録 (登録する前は path と出どころだけ)

    Returns
    ----------
    scoped: dict[str, Any]
        段が 1 つの問題の設定

    Raises
    ----------
    HTTPException
        段に分けた問題で, 推論パッケージを作った段が分からない場合は 422
    """
    # 段が 1 つなら今まで通り
    try:
        upgraded = ml_quest.upgrade_problem(problem)
        chained = ml_quest.is_chained(upgraded)
    except SHAPE_ERRORS:
        return problem
    if not chained:
        return problem
    for index in range(len(upgraded["ml"]["parts"])):
        part = ml_quest.part_problem(upgraded, index)
        if from_project(entry, ml_quest.project_of(part)["path"]):
            scoped: dict[str, Any] = part
            return scoped
    raise HTTPException(422, NO_PART)


def linked_problem(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    推論パッケージにつないだ問題の設定を, パッケージを作った段だけにして読む関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定. つないでいないか, 読めないか, つないだ後に別の問題で
        上書きされていれば None (推論は通すので, 問題の設定の崩れでは止めない)
    """
    # 推論のたびに読み直す (問題の設定の今の値)
    text = entry.get("problem")
    if not isinstance(text, str):
        return None
    try:
        problem = bundle_problem(read_problem(problem_file(text)), entry)
        created = entry.get("problem_created")
        if created and str(problem.get("created_at")) != created:
            return None
    except (HTTPException, *SHAPE_ERRORS):
        return None

    return problem


def linked_terms(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    推論パッケージにつないだ問題の設定から, 結論の文と答えの表に使う言葉を読む関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    terms: Optional[dict[str, Any]]
        action (行動の言い方), unit (数え方), negative (行動しない言い方).
        つないでいないか, 言葉を答えていないか, 読めなければ None
        (言葉が無くても推論は通すので, 問題の設定の崩れでは止めない)
    """
    problem = linked_problem(entry)
    if problem is None:
        return None
    try:
        terms = terms_of(problem)
    except (HTTPException, *SHAPE_ERRORS):
        return None

    return terms


def text_or_none(value: Any) -> Optional[str]:
    """
    問題の設定の答えを, 空でない文字なら前後の空白を除いて返す関数

    Parameters
    ----------
    value: Any
        答え

    Returns
    ----------
    text: Optional[str]
        文字 (文字でないか空なら None)
    """
    text = value.strip() if isinstance(value, str) and value.strip() else (
        None
    )

    return text


def problem_info(
    problem: dict[str, Any], problem_id: Optional[str]
) -> Optional[dict[str, Any]]:
    """
    結果の画面の「この問題」に出す, 問題の名前と課題の 1 文を作る関数

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定
    problem_id: Optional[str]
        保存場所の識別子 (保存場所の外の問題なら None)

    Returns
    ----------
    info: Optional[dict[str, Any]]
        id, name, kind (課題の種類 `issue.kind`. 答えていなければ None),
        pain (`issue.pain`. 課題の種類により, 困っていること, 作りたい
        もの, 知りたいことのどれか. 無ければ None), what (決めること
        `action.what`. 答えが無いときと, 何かを決める課題でないときは
        None), success (成功の基準
        `verification.success`. 無ければ None), baseline (比べる相手
        `ml.parts.0.baseline`. 無ければ None), decision (意思決定の型
        `action.decision` の type. 無ければ None), others (最良を選ぶ指標を
        その他にした段. other_metrics). 名前が読めなければ None
    """
    name = problem.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    issue = problem.get("issue")
    issue = issue if isinstance(issue, dict) else {}
    # 課題の種類を後から変えると, 前に答えた「決めること」が残る. 今の
    # 種類で聞かない答えは出さない
    try:
        what = ml_quest.active_value(problem, "action.what")
    except SHAPE_ERRORS:
        what = None
    # 成功の基準と比べる相手は, 結果の理由のカードで結論と並べる (今の
    # 答えのもとで要らない問いの古い答えは使わない. 段をつないだ問題の
    # 比べる相手は段ごとにあり, 結論の全体の相手ではないので出さない)
    # (片方を読めなくても, もう片方は出す)
    try:
        success = ml_quest.active_value(problem, "verification.success")
    except SHAPE_ERRORS:
        success = None
    try:
        baseline = None if ml_quest.is_chained(
            ml_quest.upgrade_problem(problem)
        ) else ml_quest.active_value(problem, "ml.parts.0.baseline")
    except SHAPE_ERRORS:
        baseline = None
    # 結果の画面の「何をするか」を問題の答えに合わせるため, 意思決定の型も
    # 返す (意思決定しないと答えた問題に, 損を書くよう勧めないため)
    try:
        decision = ml_quest.active_value(problem, "action.decision")
    except SHAPE_ERRORS:
        decision = None
    kind = decision.get("type") if isinstance(decision, dict) else None
    info = {
        "id": problem_id, "name": name.strip(),
        "kind": text_or_none(issue.get("kind")),
        "pain": text_or_none(issue.get("pain")), "what": text_or_none(what),
        "success": text_or_none(success), "baseline": text_or_none(baseline),
        "decision": kind if isinstance(kind, str) else None,
        "others": other_metrics(problem),
    }

    return info


def other_metrics(problem: dict[str, Any]) -> list[dict[str, Any]]:
    """
    最良を選ぶ指標をその他にした段ごとに, 書いた名前と代わりの指標を返す
    関数

    書き出す学習のスクリプトはその他の指標を記録せず, 最良のモデルを代わり
    の指標で選ぶ (ML-Quest の受け渡しの学習・評価). 結果の理由の箇条で,
    成功の基準をその指標で書いていると判定できないことを伝えるため

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (段に分けた問題の段の推論パッケージは, その段だけの問題)

    Returns
    ----------
    others: list[dict[str, Any]]
        part (段をつないだ問題の段の呼び方. 他は None), name (書いた名前.
        テンプレートが記録しない表の指標は ML-Quest の METRIC_NAMES の名前),
        listed (表の指標なら真), better (lower か higher), stand_in (代わり
        の指標の, 問題の設定の選択肢と同じ言葉) の並び. その他か記録しない
        指標を選んだ段が無いか, 読めなければ空
    """
    # 段をつないだ問題は段ごとに, 他は問題の全体を 1 つの段として見る
    others: list[dict[str, Any]] = []
    try:
        upgraded = ml_quest.upgrade_problem(problem)
        chained = ml_quest.is_chained(upgraded)
        count = len(upgraded["ml"]["parts"]) if chained else 1
        for index in range(count):
            scoped = ml_quest.part_problem(upgraded, index) if chained else (
                upgraded
            )
            training = training_of(scoped)
            other = training.get("other")
            if not isinstance(other, dict):
                continue
            name, better = other.get("name"), other.get("better")
            if not isinstance(name, str) or not name.strip():
                continue
            # テンプレートが記録しない表の指標 (miou など) は, 表の値でなく名前で
            # (その他は書いた名前のまま. 表の値は書けない名前ではないが,
            # 同じ値なら同じ指標として読む)
            listed = name != "other" and name in ml_quest.METRIC_NAMES and any(
                item["value"] == name for item in ml_quest.METRICS
            )
            others.append({
                "part": part_title(index, part_name(upgraded, index))
                if chained else None,
                "name": ml_quest.METRIC_NAMES[name] if listed
                else name.strip(),
                "listed": listed,
                "better": better if better in ("lower", "higher") else None,
                # 「」は箇条の文で付けるので外す
                "stand_in": choice_label(
                    ml_quest.METRICS, training.get("metric"), scoped,
                    short=True
                )[1:-1],
            })
    except SHAPE_ERRORS:
        return []

    return others


def linked_info(
    entry: dict[str, Any], problems_dir: Path
) -> Optional[dict[str, Any]]:
    """
    推論パッケージにつないだ問題の, 結果の画面に出す名前と課題を読む関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所

    Returns
    ----------
    info: Optional[dict[str, Any]]
        problem_info の値. つないでいないか読めなければ None
    """
    problem = linked_problem(entry)
    if problem is None:
        return None

    try:
        info = problem_info(
            problem, stored_id(entry.get("problem"), problems_dir)
        )
    except (HTTPException, *SHAPE_ERRORS):
        return None

    return info


def linked_scope(entry: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    推論パッケージにつないだ問題の設定から, 結論の型 (ML-Quest の conclusion_scope)
    を決める関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    scope: Optional[dict[str, Any]]
        結論の型. つないでいないか読めなければ None
    """
    problem = linked_problem(entry)
    if problem is None:
        return None
    try:
        scope: Optional[dict[str, Any]] = conclusion_scope(problem)
    except (HTTPException, *SHAPE_ERRORS):
        return None

    return scope


def linked_guard(
    entry: dict[str, Any]
) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """
    推論パッケージにつないだ問題の設定から, たどり直しで数える守る指標を読む関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    found: tuple[Optional[dict[str, Any]], Optional[str]]
        ML-Quest の受け渡しの推論の守る指標 (name, unit, better, line,
        measure, counted. つないでいないか, 守る指標を答えていないか,
        有無を見られなければ None) と, 有無を見られなかったときの通知
        の文 (無ければ None)

    Raises
    ----------
    HTTPException
        守る指標を答えた問題の設定が推論に渡せない場合は 400
    """
    # たどり直しのたびに読み直す (推論の既定と同じく, 問題の設定の今の値).
    # 守る指標の有無を見られなければ, 守る指標の無い場合と同じに通す
    # (守る指標の無いたどり直しを, 問題の設定の崩れで止めないため)
    text = entry.get("problem")
    if not isinstance(text, str):
        return None, None
    try:
        path = problem_file(text)
        problem = bundle_problem(read_problem(path), entry)
    except HTTPException as error:
        return None, (
            "つないだ問題を読めないので、ガードレール指標は数えていません "
            f"({inner(error.detail)})。"
        )
    created = entry.get("problem_created")
    if created and str(problem.get("created_at")) != created:
        return None, (
            "つないだ問題のファイルが別の問題で上書きされているので、"
            "ガードレール指標は数えていません。"
        )
    try:
        name = ml_quest.active_value(problem, "issue.guard.name")
    except SHAPE_ERRORS:
        return None, (
            "つないだ問題の形が崩れているので、ガードレール指標は数えて"
            "いません。"
        )
    if not isinstance(name, str) or not name.strip():
        return None, None

    # 守る指標があれば, 推論に渡せない問題の設定は理由を添えて断る
    try:
        stages = ml_quest.handoff(problem)
    except SHAPE_ERRORS as error:
        raise HTTPException(
            400, f"つないだ問題のガードレール指標「{name.strip()}」を数える"
            f"には、問題を推論に渡せる形に直してください ({inner(error)})。"
            "ガードレール指標を数えずにバックテストするなら、推論パッケージの画面でつなぎを外して"
            "ください。"
        ) from error
    found = (stages.get("inference") or {}).get("guard")
    guard = found if isinstance(found, dict) else None

    return guard, None


def stored_id(text: Optional[str], problems_dir: Path) -> Optional[str]:
    """
    問題の設定の場所が保存場所の <識別子>/problem.yaml なら, 識別子を返す関数

    ML-Studio のプロジェクトは保存場所の問題の設定の識別子なので,
    保存場所の外のファイルは同じ名前のディレクトリでも識別子にしない. <識別子>
    がリンクなら, リンクの先のファイルも識別子にする

    Parameters
    ----------
    text: Optional[str]
        problem.yaml の場所 (無ければ None)
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所

    Returns
    ----------
    found: Optional[str]
        識別子 (保存場所の外か読めない場所なら None)
    """
    # 保存場所の <識別子>/problem.yaml を実際のパスにしたものとの比べ
    # (つないだ場所は実際のパスで残るので, <識別子> がリンクでも識別子
    # にするため)
    found: Optional[str] = None
    if not text:
        return found
    try:
        place = real_place(Path(text).expanduser())
        root = problems_dir.expanduser()
        if place.name == "problem.yaml" and (
            place.parent.parent == real_place(root)
        ):
            found = place.parent.name
            return found
        children = sorted(root.iterdir())
    except (OSError, RuntimeError, ValueError):
        return found

    # 1 つの読めない子 (循環したリンクなど) で探索を止めない
    for child in children:
        try:
            if real_place(child / "problem.yaml") == place:
                found = child.name
                return found
        except (OSError, RuntimeError, ValueError):
            continue

    return found


def is_stored_as(
    text: Optional[str], problem_id: str, problems_dir: Path
) -> bool:
    """
    問題の設定の場所の識別子 (stored_id) が, 渡した識別子かを返す関数

    stored_id は, 保存場所の外の場所では全ての問題の場所と比べる. 登録の
    数だけ呼ぶときに遅いので, 違う問題を先に外す

    Parameters
    ----------
    text: Optional[str]
        problem.yaml の場所 (無ければ None)
    problem_id: str
        識別子
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所

    Returns
    ----------
    found: bool
        stored_id の値が problem_id と同じか
    """
    if not text:
        return False
    # 識別子が同じなら, <識別子>/problem.yaml と同じ実際のパスになる
    try:
        place = real_place(Path(text).expanduser())
        target = real_place(
            problems_dir.expanduser() / problem_id / "problem.yaml"
        )
    except (OSError, RuntimeError, ValueError):
        return False
    # (同じファイルを指すリンクが 2 つあるときは, 名前の順で先の識別子)
    found = place == target and stored_id(text, problems_dir) == problem_id

    return found


def project_file(
    project: Optional[str], problems_dir: Path
) -> Optional[Path]:
    """
    ML-Studio で選んだプロジェクト (問題の設定の識別子) の problem.yaml を
    返す関数

    Parameters
    ----------
    project: Optional[str]
        問題の設定の識別子 (選んでいなければ None)
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所

    Returns
    ----------
    path: Optional[Path]
        保存場所の <識別子>/problem.yaml (識別子の形でなければ None)
    """
    # 区切りを含む名前と . で始まる名前の除外 (保存場所の外を指さないため)
    path: Optional[Path] = None
    if not project or project != Path(project).name or (
        project.startswith(".") or "\\" in project
    ):
        return path
    path = problems_dir / project / "problem.yaml"

    return path
