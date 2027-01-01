"""
ML-Studio の段階の並びに出す, 推論の段階の進みの API

ML-Studio で選んだ問題について, 推論パッケージとパッケージを持つ実験と
問題とのずれを 1 つの問題の単位でまとめ, 状態 (skip, blocked, stale, partial,
done, none) と次の 1 手 (next) にコピーする. 読むだけで何も書かない. 推論の段階はジョブを
持たないので running は返さない
"""

import logging
import re
from collections.abc import Callable, Iterator
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, Optional

import ml_quest
import yaml
from fastapi import APIRouter, HTTPException, Request

from ml_provide import policy_results
from ml_provide.answers import answer_runs, makes_bundles
from ml_provide.api import (
    BundleRegister,
    bundle_view,
    get_store,
    read_meta,
    register_bundle,
)
from ml_provide.briefs import aligned_brief, safe_brief
from ml_provide.cache import describe
from ml_provide.experiments import (
    BUNDLE_DIR,
    BUNDLE_FILE,
    POLICY_DIR,
    POLICY_FILE,
    collect_rows,
    known_projects,
    origin_ids,
    row_time,
    row_verdict,
    run_of,
    usable_rows,
    values_of,
)
from ml_provide.formula_values import same_training
from ml_provide.one_request import once, one_request, real_place
from ml_provide.part_names import part_title
from ml_provide.part_trainings import part_training, remaining_summary
from ml_provide.policies import read_policies
from ml_provide.problem_files import (
    from_project,
    handoff_once,
    is_stored_as,
    read_problem,
)
from ml_provide.problems import problem_state
from ml_provide.result_verdicts import result_verdict, with_bundle_decision
from ml_provide.store import Store

router = APIRouter()

LOGGER = logging.getLogger(__name__)

# 問題の識別子 (ML-Pathfinder と同じ 12 桁の 16 進)
ID_PATTERN = re.compile(r"[0-9a-f]{12}")

# 保存場所の直下の問題の設定のファイル名
PROBLEM_FILE = "problem.yaml"

# 結果のファイルに書かれているかを, YAML として読まずに調べられる識別子の形
# (空白を含むと行の折り返しで, 引用符を含むと重ね書きで切れるため)
PLAIN_ID = re.compile(r"[0-9A-Za-z_-]+")

# 読めない結果として飛ばすエラー (結果の一覧と同じ)
RESULT_ERRORS = (OSError, ValueError, yaml.YAMLError)

# 推論パッケージの画面の推論の欄の種類ごとの, 主なボタンを押す前にすること
# (欄を埋めるまで押せないため, 次の 1 手の理由に書く). 鍵はパッケージの画面の
# 欄の分け方と同じ. 並べるは最初に見える「ユーザーを書く」の欄も書く. 欄の
# 名前が「推論するデータ」でないパッケージは欄の名前を並べず, 上の欄を
# 埋めるとだけ書く (長い名前を理由の 1 行に入れないため)
PREDICT_INPUTS = {
    "search": "クエリの写真を選んでから",
    "rank": "並べるユーザーを書くか、ユーザーの表のファイルを選んでから",
    "noise": "作る件数を決めてから",
    "language": "モデルに渡す文を書いてから",
    "fields": "推論する前に上の欄を埋めてから",
    "data": "推論するデータを選んでから",
}

# 推論パッケージを持つ実験の判定が全て赤のときの, 実験の一覧から登録する,
# 次にすることの理由
ALL_BAD_DETAIL = (
    "学習した実験はどれも比べる相手を明らかに下回りました。"
    "「実験の一覧から登録」で判定を確認してから選びます。"
)

# 開いたときに実験の推論パッケージを登録する次にすることの理由の接頭辞
# (後に推論の欄を埋めてからボタンを押すことの文を続ける)
AUTO_DETAIL = (
    "開くと、学習した最も新しい実験の推論パッケージを登録します "
    "(比べる相手を明らかに下回った実験は除きます)。"
)

# 登録の後に学習し直した新しい実験があるときの短い文 (段に分けた問題では
# 頭に段の名前を付ける)
FRESH_SUMMARY = "まだ推論パッケージを登録していない新しい実験があります。"

# 段に分けた問題で, 新しい実験を登録した後の段をつなぐ推論の次にすることの
# 理由 (AUTO_DETAIL の後に続ける)
CHAIN_ACTION = "推論するデータを選んでから、「段をつないで推論する」を押します。"

# 推論パッケージの一覧で, 実験の一覧から登録するダイアログを開く行き先
# (段階の経路の頭からの相対パス. 一覧は URL の add で開く)
ADD_EXPERIMENTS_PATH = "/?add=experiments"

# 段をつなぐ画面への次の 1 手
CHAIN_LABEL = "段をつないで推論する"
CHAIN_DETAIL = "段の順に推論し、最後の段の出力から最終の答えを出します。"

# 式で組み立てた課題で, 推論パッケージを作る学習のコードが無いとき (まだ書き出して
# いないか, 前に書き出したもの) の短い文と, 学習が作った推論パッケージをまだ登録して
# いないときの短い文
UNMADE_SUMMARY = (
    "推論パッケージを作る学習のコードが、まだありません (問題の設定の段階で学習"
    "のプロジェクトを書き出すか、書き出し直してから、学習してください)。"
)
LEFT_OUT_SUMMARY = (
    "学習は終わりましたが、推論パッケージを作れませんでした (推論の段階で理由を"
    "見て、問題の設定の段階で直し、書き出し直してから学習してください)。"
)
UNREGISTERED_SUMMARY = (
    "学習が作った推論パッケージを、まだ登録していません "
    "(「実験の一覧から登録」で登録してください)。"
)

# 推論パッケージはあり, まだ推論の結果が無いときの短い文 (未着手)
NOT_YET_SUMMARY = "推論パッケージはありますが、まだ推論していません。"

# 方策パッケージだけがあり, まだ結果が無いときの短い文 (未着手)
POLICY_NOT_YET = "方策パッケージはありますが、まだ結果がありません。"

# 前の推論パッケージには結果があり, 最後に登録した推論パッケージでは
# まだ推論していないときの短い文 (古い)
NEW_NOT_YET = "新しく登録した推論パッケージでは、まだ推論していません。"

# 前の方策パッケージには結果があり, 最後に登録した方策パッケージには
# まだ結果が無いときの短い文 (古い)
NEW_POLICY_NOT_YET = "新しく登録した方策パッケージには、まだ結果がありません。"

# 結果の保存場所を読めず, 推論の結果があるかを決められないときの短い文
UNREADABLE_SUMMARY = (
    "推論の結果の保存先を読めません (権限を確認してください)。"
)

# 全ての段に推論パッケージがあり, まだ段をつないで推論していないときの
# 短い文 (未着手)
CHAIN_NOT_YET = (
    "全ての段に推論パッケージがありますが、まだ段をつないで推論して"
    "いません。"
)

# 段の既定の推論パッケージの組で, まだ段をつないで推論していないときの短い文
CHAIN_UNUSED = "新しい推論パッケージで、まだ段をつないで推論していません。"

# 段をつなぐ画面を使えない問題の, 済みの短い文に足す文
JOIN_OUTSIDE = "段の間のつなぎは、自分のコードで用意してください。"

# 最も新しい推論の結果が当てにならないときの, 結果の画面への次の 1 手
SHAKY_LABEL = "当てにならない結果を確認する"
SHAKY_DETAIL = (
    "最も新しい推論の結果は当てにならない。"
    "結果の画面で理由と次にすることを確認します。"
)
SHAKY_SUMMARY = " (最も新しい推論の結果は当てにならない)。"

# 最も新しい推論の結果が当てになるかが分からないとき (黄か灰) の, 結論の
# 画面への次の 1 手. 結論の画面は結果の画面が持つ
CONCLUSION_LABEL = "結論を見る"
CONCLUSION_DETAIL = "最も新しい推論の結果の結論と根拠を見ます。"

# 推論の欄の名前が「推論するデータ」でない推論パッケージの説明の鍵 (学習済みの
# モデルは kind が ready)
OWN_FIELDS = ("group", "anomaly", "uplift", "price", "demand")


def progress_problem(request: Request, problem_id: str) -> dict[str, Any]:
    """
    問題の保存場所の直下の識別子から, 問題の設定を読む関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        識別子 (ML-Pathfinder と同じ 12 桁の 16 進)

    Returns
    ----------
    problem: dict[str, Any]
        問題の設定

    Raises
    ----------
    HTTPException
        無いか形の違う識別子, 保存場所の外を指すものと普通のファイルでない
        problem.yaml は 404, 壊れたファイルと調べられない場所は固定の文の
        422
    """
    # 形の違う識別子と, ファイルでないか保存場所の外を指すものは無い物と同じ
    missing = HTTPException(404, f"問題 {problem_id} が見つかりません。")
    if not ID_PATTERN.fullmatch(problem_id):
        raise missing
    root: Path = request.app.state.problems_dir
    try:
        place = root / problem_id
        path = place / PROBLEM_FILE
        # 厳密に解くので, 循環したリンクは OSError (3.12 以前は
        # RuntimeError) になる
        resolved = place.resolve(strict=True)
        if resolved.parent != root.resolve() or path.is_symlink() or (
            not path.is_file()
        ):
            raise missing
    except (FileNotFoundError, NotADirectoryError) as error:
        raise missing from error
    except OSError as error:
        LOGGER.warning("問題の場所を調べられません", exc_info=error)
        raise HTTPException(
            422, "問題の場所を調べられません (権限を確認してください)。"
        ) from error
    except ValueError as error:
        raise missing from error

    # 例外の文はログだけ (画面には出さない)
    try:
        problem = read_problem(path)
    except HTTPException as error:
        LOGGER.warning("問題を読めません: %s", error.detail)
        raise HTTPException(
            422, "問題の設定を読めません (ファイルが壊れているか、バージョンが"
            "合いません)。"
        ) from error

    return problem


def next_step(
    label: str, detail: str, path: Optional[str] = None
) -> dict[str, Any]:
    """
    次の 1 手の形を作る関数

    Parameters
    ----------
    label: str
        押すボタンの文
    detail: str
        理由の 1 行
    path: Optional[str]
        段階のパスの頭からの相対の行き先 (段階の頭なら None)

    Returns
    ----------
    step: dict[str, Any]
        label, detail, path
    """
    step = {"label": label, "detail": detail, "path": path}

    return step


def progress_state(
    state: str, summary: str, back: Optional[str] = None,
    step: Optional[dict[str, Any]] = None
) -> dict[str, Any]:
    """
    進みの応答の形を作る関数

    Parameters
    ----------
    state: str
        状態
    summary: str
        短い文
    back: Optional[str]
        戻る段階の鍵
    step: Optional[dict[str, Any]]
        次の 1 手 (無ければ None)

    Returns
    ----------
    progress: dict[str, Any]
        state, summary, back, next
    """
    progress = {
        "state": state, "back": back, "summary": summary, "next": step
    }

    return progress


def recorded_projects(
    request: Request, problem_id: Optional[str]
) -> list[dict[str, Any]]:
    """
    問題の設定が記録した学習のプロジェクトを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: Optional[str]
        問題の識別子 (None なら全ての問題の設定を読む)

    Returns
    ----------
    projects: list[dict[str, Any]]
        known_projects の並び (1 回の要求の中では 1 回だけ調べる)
    """
    problems_dir: Path = request.app.state.problems_dir
    projects = once(
        ("recorded_projects", str(problems_dir), problem_id),
        lambda: known_projects(problems_dir, problem_id)
    )

    return projects


def experiment_rows(
    request: Request, problem_id: str, whole: bool = False
) -> list[dict[str, Any]]:
    """
    問題の学習のプロジェクトの, 推論パッケージを持つ実験の行を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    whole: bool = False
        全ての問題の設定を読み, 行の problem と problems に, 同じ
        プロジェクトを記録した別の問題も入れるか (登録する名前に使うとき.
        問題の数だけ時間がかかるので, 進みでは入れない)

    Returns
    ----------
    rows: list[dict[str, Any]]
        行 (新しい順. 推論パッケージを作れなかった値の行は除く). 結果の
        良し悪しの判定は入れず, 使う行だけ row_verdict で読む (実験の数だけ
        評価のファイルを読まないため)
    """
    # 実験の一覧の絞りと同じ規則 (登録の有無は問わない)
    problems_dir: Path = request.app.state.problems_dir
    known = recorded_projects(request, None if whole else problem_id)
    listing = once(
        ("experiment_rows", str(problems_dir), problem_id, whole),
        lambda: collect_rows(
            problems_dir, {}, BUNDLE_DIR, BUNDLE_FILE, "bundle_id",
            problem_id, known, judge=False
        )
    )
    # 段ごとのプロジェクトを上限で打ち切るときは, 残る実験がプロジェクトの
    # 並びで変わるので, 実験の一覧と同じ並びで集め直す
    if listing["truncated"] and len(known) > 1 and not whole:
        rows = experiment_rows(request, problem_id, whole=True)
        return rows
    rows = usable_rows(listing["experiments"])

    return rows


def experiment_kinds(
    request: Request, problem_id: str
) -> tuple[list[dict[str, Any]], bool]:
    """
    問題の学習のプロジェクトに, 推論パッケージを持つ実験があるかをパッケージの
    種類ごとに返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子

    Returns
    ----------
    found: tuple[list[dict[str, Any]], bool]
        推論パッケージを持つ実験の行 (experiment_rows) と, 方策パッケージを
        持つ実験があるか (記録が無い, 場所が無いプロジェクトは数えない)
    """
    rows = experiment_rows(request, problem_id)
    policies = bool(collect_rows(
        request.app.state.problems_dir, {}, POLICY_DIR, POLICY_FILE,
        "policy_id", problem_id, recorded_projects(request, problem_id)
    )["experiments"])

    return rows, policies


def is_left_out(request: Request, problem_id: str) -> bool:
    """
    最も新しい学習が, 理由を残して推論パッケージを作れなかったかを返す関数

    推論パッケージのある実験が 1 つも無いときに使う. 学習していないのか, 学習し
    ても作れなかったのかで, 次にすることが違う

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子

    Returns
    ----------
    left_out: bool
        最も新しい実験に, 推論パッケージを作れなかった理由があるか. 選び方は画面
        の案内 (composed.ts の composedStep) と同じ
    """
    problems_dir: Path = request.app.state.problems_dir
    rows = collect_rows(
        problems_dir, {}, BUNDLE_DIR, BUNDLE_FILE, "bundle_id", problem_id,
        recorded_projects(request, problem_id), judge=False
    )["experiments"]
    left_out = any(
        row.get("reason") for row in rows
        if all(row[key] == rows[0][key] for key in ("experiment", "project"))
    )

    return left_out


def problem_bundles(
    request: Request, problem_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """
    その問題の推論パッケージを, パッケージの一覧の絞りと同じ規則で引く関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子

    Returns
    ----------
    found: tuple[list[dict[str, Any]], list[dict[str, Any]],
                 list[dict[str, Any]]]
        つないだ推論パッケージ (problem_id が識別子と同じ登録), 出どころだけで
        合うパッケージ (出どころが問題の学習のプロジェクトの出力先の下), 方策
        パッケージの並び (どれも登録の順. 重ねて入れない)
    """
    # 壊れた登録を退避せず空として読む読み方 (GET で何も書かないため)
    store = get_store(request)
    problems_dir: Path = request.app.state.problems_dir
    # 出どころはその問題のプロジェクトとだけ比べる (ほかの問題の設定は読まない)
    projects = recorded_projects(request, problem_id)
    linked: list[dict[str, Any]] = []
    origin: list[dict[str, Any]] = []
    for entry in store.read(quarantine=False):
        if is_stored_as(entry.get("problem"), problem_id, problems_dir):
            linked.append(entry)
        elif problem_id in origin_ids(entry, projects):
            origin.append(entry)

    # 方策パッケージは問題をつながないので, 出どころだけで引く
    policies = [
        entry for entry in read_policies(store, quarantine=False)
        if problem_id in origin_ids(entry, projects)
    ]

    return linked, origin, policies


def mentions(text: str, ids: set[str]) -> bool:
    """
    結果のファイルに, 識別子のどれかが書かれているかもしれないかを返す関数

    Parameters
    ----------
    text: str
        結果のファイル (YAML) の文字
    ids: set[str]
        推論パッケージ, 方策パッケージ, 問題のどれかの識別子

    Returns
    ----------
    found: bool
        書かれているかもしれなければ True (YAML として読んで確かめる).
        False なら, どの値も識別子と同じにならない
    """
    # 逆斜線が無ければ, YAML のどの書き方でも識別子は続けて書かれる
    found = "\\" in text or any(
        name in text or not PLAIN_ID.fullmatch(name) for name in ids
    )

    return found


def results_with(
    store: Store, ids: set[str]
) -> Iterator[tuple[str, dict[str, Any]]]:
    """
    識別子のどれかが書かれている推論の結果を, 新しい順に読む関数

    問題ごとに全ての結果を YAML として読むと, 問題が増えるほど遅くなるので,
    関わらない結果は文字を見るだけにする

    Parameters
    ----------
    store: Store
        保存場所
    ids: set[str]
        推論パッケージか問題の識別子

    Returns
    ----------
    iterator: Iterator[tuple[str, dict[str, Any]]]
        結果の識別子と result.yaml の中身 (読めない結果と, 途中で消えた
        結果は飛ばす). 識別子がどの項目の値かは, 受け取る側で確かめる
    """
    # 1 件の進みで, 識別子を替えて何度も見て回るので, 1 回の要求の中では,
    # 書かれていないと分かった識別子を探し直さない (文字は残さない. 結果が
    # 多いとメモリを使うため)
    root = str(store.results_dir)
    absent: dict[str, set[str]] = once(("absent_ids", root), dict)
    for result_id in once(("result_ids", root), store.result_ids):
        if result_id in absent and ids <= absent[result_id]:
            continue
        place = store.results_dir / result_id
        try:
            text = (place / "result.yaml").read_text(encoding="utf-8")
            if not mentions(text, ids):
                absent.setdefault(result_id, set()).update(ids)
                continue
            meta = once(
                ("result_meta", root, result_id), partial(read_meta, place)
            )
        except RESULT_ERRORS:
            continue
        yield result_id, meta


def has_result(
    request: Request, bundle_ids: set[str], policy_ids: set[str]
) -> bool:
    """
    推論パッケージのどれかに推論の結果があるかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_ids: set[str]
        推論パッケージの識別子
    policy_ids: set[str]
        方策パッケージの識別子

    Returns
    ----------
    found: bool
        推論の結果の bundle_id か方策の結果の policy_id が識別子のどれかと
        同じ結果が 1 つでもあれば True (読めない結果は飛ばす)
    """
    store = get_store(request)
    if bundle_ids and any(
        meta.get("bundle_id") in bundle_ids
        for _, meta in results_with(store, bundle_ids)
    ):
        return True
    root = policy_results.results_root(store)
    if policy_ids and root.is_dir():
        for place in root.iterdir():
            marker = place / policy_results.META_FILE
            if place.name.startswith(".") or not marker.is_file():
                continue
            try:
                if not mentions(
                    marker.read_text(encoding="utf-8"), policy_ids
                ):
                    continue
                meta = policy_results.read_meta(place)
            except RESULT_ERRORS:
                continue
            if meta.get("policy_id") in policy_ids:
                return True

    return False


def latest_result(
    request: Request, ids: set[str],
    matches: Callable[[dict[str, Any]], bool]
) -> Optional[tuple[str, bool]]:
    """
    最も新しい推論の結果の識別子と, 要約が「当てになりません」かを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    ids: set[str]
        数える結果に必ず書かれている識別子 (どれか 1 つ)
    matches: Callable[[dict[str, Any]], bool]
        結果の result.yaml の中身を受け取り, 数える結果なら True を返す関数

    Returns
    ----------
    latest: Optional[tuple[str, bool]]
        matches に合う結果のうち最も新しい結果の識別子と, その要約 (結果の
        画面と同じく元の実験の判定にそろえた brief) が unreliable か.
        結果が無いか, 要約を作れない結果なら None (読めない結果は飛ばす)
    """
    store = get_store(request)
    for result_id, meta in results_with(store, ids):
        if not matches(meta):
            continue
        brief = aligned_brief(
            safe_brief(meta), result_verdict(meta, store),
            with_bundle_decision(meta, store),
        )
        if brief is None:
            return None
        return result_id, brief["verdict"] == "unreliable"

    return None


def result_step(
    request: Request, summary: str, ids: set[str],
    matches: Callable[[dict[str, Any]], bool]
) -> tuple[str, Optional[dict[str, Any]]]:
    """
    最も新しい推論の結果の画面 (結論の画面) への次の 1 手を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    summary: str
        今までの短い文 (「。」で閉じる)
    ids: set[str]
        数える結果に必ず書かれている識別子 (latest_result と同じ)
    matches: Callable[[dict[str, Any]], bool]
        数える結果を決める関数 (latest_result と同じ)

    Returns
    ----------
    found: tuple[str, Optional[dict[str, Any]]]
        短い文 (当てにならない結果なら, そのことを足した文) と, 次の
        1 手. 結果が無い, 要約を作れない, 結果の保存先を読めない, の
        どれかなら, 短い文はそのままで次の 1 手は None
    """
    # 読めない保存先は進みを 422 にせず, 次の 1 手だけ出さない
    try:
        latest = latest_result(request, ids, matches)
    except OSError as error:
        LOGGER.warning("結果の保存先を読めません", exc_info=error)
        latest = None
    if latest is None:
        return summary, None
    result_id, shaky = latest
    if shaky:
        found = (
            summary.removesuffix("。") + SHAKY_SUMMARY,
            next_step(SHAKY_LABEL, SHAKY_DETAIL, f"/results/{result_id}"),
        )
    else:
        found = (
            summary,
            next_step(
                CONCLUSION_LABEL, CONCLUSION_DETAIL, f"/results/{result_id}"
            ),
        )

    return found


def predict_action(entry: dict[str, Any]) -> tuple[str, str]:
    """
    推論パッケージの画面の主なボタンの文と, 押す前にすることの文を返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    label: str
        探す推論パッケージは「探す」, 並べるパッケージは「並べる」, 言語モデルは
        「返事を書かせる」か「続きを書かせる」, 他と説明を読めないパッケージは
        「推論する」
    detail: str
        欄を埋めてからボタンを押すことの文 (PREDICT_INPUTS)
    """
    # 一覧と同じ説明の読み方 (消えた推論パッケージや壊れたパッケージは推論する)
    try:
        description, _ = describe(str(entry["path"]))
    except Exception:
        description = {}
    if description.get("search") is not None:
        label, key = "探す", "search"
    elif description.get("rank") is not None:
        label, key = "並べる", "rank"
    elif description.get("language"):
        chat = description["language"].get("chat")
        label, key = f"{'返事' if chat else '続き'}を書かせる", "language"
    elif description.get("kind") == "noise":
        label, key = "推論する", "noise"
    elif description.get("kind") == "ready" or any(
        description.get(name) is not None for name in OWN_FIELDS
    ):
        label, key = "推論する", "fields"
    else:
        label, key = "推論する", "data"
    detail = f"{PREDICT_INPUTS[key]}、「{label}」を押します。"

    return label, detail


def policy_step(entry: dict[str, Any]) -> dict[str, Any]:
    """
    方策パッケージの画面で決めるよう案内する次の 1 手を返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        方策パッケージの登録

    Returns
    ----------
    step: dict[str, Any]
        次の 1 手
    """
    # 押すと結果が残るボタンの文
    step = next_step(
        "まとめて決める",
        "観測のファイルを選んでから、「まとめて決める」を押すと結果が残ります。",
        f"/policies/{entry['id']}"
    )

    return step


def done_step(
    request: Request, linked: list[dict[str, Any]],
    origin: list[dict[str, Any]], policies: list[dict[str, Any]]
) -> tuple[Optional[bool], Optional[dict[str, Any]]]:
    """
    推論の結果があるかと, 推論するよう案内する次の 1 手を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    linked: list[dict[str, Any]]
        つないだ推論パッケージ
    origin: list[dict[str, Any]]
        出どころだけで合う推論パッケージ
    policies: list[dict[str, Any]]
        方策パッケージ

    Returns
    ----------
    found: tuple[Optional[bool], Optional[dict[str, Any]]]
        その問題の推論パッケージのどれかに推論の結果があるか (結果の保存場所を
        読めず有無を決められなければ None) と, 開くパッケージの画面への
        次の 1 手. 次の 1 手は, 結果が 1 つも無いか, 最後に登録したパッケージにまだ
        結果が無いか, 有無を決められないときに返し, 最後に登録したパッケージに
        結果があれば None (同じ学習から値ごとに作ったパッケージは, どれか
        1 つに結果があればよい). 推論パッケージがあれば方策パッケージは比べない
    """
    # 学習し直して登録したパッケージで, まだ推論していなければ推論へ案内し,
    # 古いパッケージの結論へは案内しない
    bundles = linked + origin
    try:
        found: Optional[bool] = has_result(
            request,
            {str(entry.get("id")) for entry in bundles},
            {str(entry.get("id")) for entry in policies},
        )
        target_done = found
        if found and bundles:
            target_done = has_result(
                request, same_training(bundles, (linked or origin)[-1]), set()
            )
        elif found:
            target_id = str(policies[-1].get("id"))
            target_done = has_result(request, set(), {target_id})
    except OSError as error:
        LOGGER.warning("結果の保存先を読めません", exc_info=error)
        found, target_done = None, None
    if target_done:
        return found, None

    # つないだ推論パッケージ (推論の既定が問題の値), 出どころで合うパッケージ,
    # 方策パッケージの順に, 同じ組では後に登録したパッケージ
    if bundles:
        target = (linked or origin)[-1]
        label, detail = predict_action(target)
        step = next_step(label, detail, f"/bundles/{target['id']}")
    else:
        step = policy_step(policies[-1])

    return found, step


def has_issue(request: Request, entry: dict[str, Any]) -> bool:
    """
    つないだ推論パッケージに, 今の問題とのずれがあるかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    entry: dict[str, Any]
        つないだ推論パッケージの登録

    Returns
    ----------
    issue: bool
        食い違い (issues) か, 読めない理由 (つないだ後に別の問題で
        上書きされたなど. error) があれば True. 出どころだけで合う推論
        パッケージと問題を使わない種類のパッケージは比べる物が無いので False
    """
    state = problem_state(
        entry, get_store(request).home, request.app.state.problems_dir
    )
    linked = state["linked"]
    issue = bool(state["error"]) or bool(linked and linked["issues"])

    return issue


def answer_progress(
    request: Request, problem_id: str, reason: str
) -> dict[str, Any]:
    """
    求めた値が答えの問題の, 推論の段階の進みを決める関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    reason: str
        求めた値が答えだと伝える ML-Quest の文

    Returns
    ----------
    progress: dict[str, Any]
        state, summary, back, next
    """
    # 答えを出すのは学習なので, 実験が無ければ学習が先. 一番新しい実験の答えを
    # そのまま使えないときは, 済みにせず理由を出す
    runs = answer_runs(request.app.state.problems_dir, problem_id)
    if not runs:
        progress = progress_state(
            "blocked", "学習の結果がありません (学習・評価の段階で学習して"
            "ください)。", "train"
        )
        return progress
    # 数を変えて試した実験は今の問題の答えでないので, 問題の数の実験を先に見る
    run = next((item for item in runs if not item["variant"]), runs[0])
    unusable = run["unusable"]
    if run["changed"]:
        progress = progress_state("stale", unusable, "train")
        return progress
    if unusable is not None:
        progress = progress_state("partial", unusable)
        return progress
    progress = progress_state("done", reason)

    return progress


def progress_of(request: Request, problem_id: str) -> dict[str, Any]:
    """
    問題と推論パッケージと実験の様子から, 推論の段階の進みを決める関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子

    Returns
    ----------
    progress: dict[str, Any]
        state, summary, back, next

    Raises
    ----------
    HTTPException
        バージョンを読めない問題の設定と, 受け渡しの値を作れない問題の設定は
        422
    """
    # 要らない問題の先取り (自分で役割から組み立てない). 段に分けた問題は
    # 段を選ばず, 全ての段をつなぐ推論の進み
    problem = progress_problem(request, problem_id)
    if ml_quest.is_chained(ml_quest.upgrade_problem(problem)):
        progress = chain_progress(request, problem_id, problem)
        return progress
    try:
        needs = ml_quest.stage_needs(problem)
    except ValueError as error:
        LOGGER.warning("段階の要否を決められません", exc_info=error)
        raise HTTPException(
            422, "問題の設定のバージョンを読めません。"
        ) from error
    # 求めた値が答えの問題. 新しい入力での値も計算する問題では, 答えをそのまま
    # 使えない理由が無ければ, 推論パッケージの進みを見る
    infer = needs["infer"]
    if infer.get("answers"):
        progress = answer_progress(
            request, problem_id, str(infer.get("reason", ""))
        )
        if not infer["needed"] or progress["state"] not in ("done", "blocked"):
            return progress
    if infer["needed"] is False:
        progress = progress_state("skip", infer.get(
            "reason", "この問題では推論パッケージは必要ありません。"
        ))
        return progress

    # 受け渡しの値 (確認に error が残る問題では ValueError). 作れれば確認も
    # 通っているので, 時間のかかる確認を重ねない. TypeError と KeyError
    # などは握らず 500
    upgraded = ml_quest.upgrade_problem(problem)
    unfinished = ml_quest.get_value(upgraded, "ml.use") is not True
    refused: Optional[ValueError] = None
    if not unfinished:
        try:
            handoff_once(problem)
        except ValueError as error:
            refused = error

    # 書きかけの問題 (機械学習を使うか答えていないか, 確認に error が
    # 残る) の判定
    if unfinished or (refused is not None and any(
        item["level"] == "error" for item in ml_quest.check(upgraded)
    )):
        progress = progress_state(
            "blocked", "問題の設定が仕上がっていません (問題の設定の段階で"
            "仕上げてください)。", "problem"
        )
        return progress

    # 受け渡しの値を作れない問題 (データの分け方のエラーなど) の 422
    if refused is not None:
        LOGGER.warning("受け渡しの値を作れません", exc_info=refused)
        raise HTTPException(
            422, "問題の設定から受け渡しの値を作れません。"
        ) from refused

    # その問題の推論パッケージが無いとき
    linked, origin, policies = problem_bundles(request, problem_id)
    count = len(linked) + len(origin) + len(policies)
    if count == 0:
        bundle_rows, with_policies = experiment_kinds(request, problem_id)
        with_bundles = bool(bundle_rows)
        composed = ml_quest.is_composed(upgraded)
        if not (with_bundles or with_policies):
            # 学習しても作れなかった値は, 式を直さずに学習し直しても作れない
            if composed and is_left_out(request, problem_id):
                progress = progress_state(
                    "blocked", LEFT_OUT_SUMMARY, "problem"
                )
                return progress
            # 式で組み立てた課題の推論パッケージは, 学習のコードが学習の終わりに
            # 作る. 作らないコードのまま学習し直しても増えないので, 先に書き出す
            if composed and not makes_bundles(
                request.app.state.problems_dir, problem_id, problem
            ):
                progress = progress_state("blocked", UNMADE_SUMMARY, "problem")
                return progress
            progress = progress_state(
                "blocked", "学習の結果 (推論パッケージか方策パッケージがある実験) が"
                "ありません (学習・評価の段階で学習してください)。", "train"
            )
            return progress
        # 実験の一覧のダイアログは一覧の URL の add で開く
        summary = ""
        if with_bundles:
            summary = UNREGISTERED_SUMMARY if composed else (
                "推論パッケージをまだ作っていません "
                "(学習の結果から作るか、推論パッケージを登録してください)。"
            )
            # 赤の実験しか無ければ, 判定を確かめてから選ぶことを伝え, 実験
            # の一覧のダイアログを開く一覧を指す (登録するかはユーザーが
            # 決めるので誘いは消さない. 段階の頭 (null) を指すと, ML-Studio
            # のバーが推論の段階のどの画面でも「この画面で」と出すため).
            # 赤でない実験があれば, 開いたときに最も新しいものを登録して
            # その画面へ移る (行き先は登録するまで決まらないので段階の頭)
            chosen = auto_candidate(bundle_rows)
            if chosen is None:
                step = next_step(
                    "実験の一覧から登録", ALL_BAD_DETAIL, ADD_EXPERIMENTS_PATH
                )
            else:
                label, action = predict_action({"path": chosen["path"]})
                step = next_step(label, f"{AUTO_DETAIL}{action}")
        else:
            # 方策の実験の一覧は方策パッケージの画面のボタンで開く
            summary = (
                "方策パッケージをまだ登録していません (方策パッケージの「実験の一覧"
                "から登録」で登録してください)。"
            )
            step = next_step(
                "実験の一覧から登録",
                "「方策パッケージ」の「実験の一覧から登録」で選びます。",
                "/policies"
            )
        progress = progress_state("none", summary, step=step)
        return progress

    # つないだ推論パッケージのずれ (行き先は後に登録したずれたパッケージの画面)
    gapped = [entry for entry in linked if has_issue(request, entry)]
    if gapped:
        step = next_step(
            "ずれた推論パッケージを確認する", "問題の設定と食い違う推論パッケージがあります。",
            f"/bundles/{gapped[-1]['id']}"
        )
        progress = progress_state(
            "stale", f"問題とずれた推論パッケージが {len(gapped)} 件あります (推論パッケージの"
            "画面で確認してください)。", "problem", step
        )
        return progress
    # 学習し直した新しい実験 (開くと自動で登録する)
    rows = experiment_rows(request, problem_id)
    fresh = fresh_row(request, problem_id, rows, linked + origin)
    if fresh is not None:
        label, action = predict_action({"path": fresh["path"]})
        progress = progress_state(
            "stale", FRESH_SUMMARY, "train",
            next_step(label, f"{AUTO_DETAIL}{action}")
        )
        return progress
    # 推論の結果が 1 つも無いうちは, 推論パッケージがあっても済みにせず,
    # 推論するよう案内する. 結果の保存場所を読めないときも, 済みとは
    # 言えないので同じ
    found, target = done_step(request, linked, origin, policies)
    if found is None:
        progress = progress_state("none", UNREADABLE_SUMMARY, step=target)
        return progress
    if not found:
        summary = NOT_YET_SUMMARY if linked or origin else POLICY_NOT_YET
        progress = progress_state("none", summary, step=target)
        return progress
    # 前のパッケージに結果があっても, 最後に登録したパッケージでまだ推論して
    # いなければ済みにせず古いにする (前の結果は学習し直す前のモデルの結論.
    # 戻る段階は, 新しいパッケージを作った学習・評価)
    if target is not None:
        summary = NEW_NOT_YET if linked or origin else NEW_POLICY_NOT_YET
        progress = progress_state("stale", summary, "train", target)
        return progress
    # 結果があれば最も新しい推論の結果の画面 (結論の画面) へ案内する. 当てに
    # ならないときは文を替える
    ids = {str(entry.get("id")) for entry in linked + origin}
    summary, target = result_step(
        request, packages_text(len(ids), len(policies)), ids,
        lambda meta: meta.get("bundle_id") in ids
    )
    progress = progress_state("done", summary, step=target)

    return progress


def chain_progress(
    request: Request, problem_id: str, problem: dict[str, Any]
) -> dict[str, Any]:
    """
    段に分けた問題の, 推論の段階の進みを決める関数

    推論は段を選ばず全ての段をつなぐので, 全ての段の学習が済み, 全ての段に
    推論パッケージがあるかと, 段をつないだ結果があるかで決める. 学習が
    要る段のどれも学習していなければ blocked (戻る段階は学習・評価). 一部
    の段だけ学習していれば none, 学習の結果が古い段だけが残れば stale
    (戻る段階は学習・評価). 段の推論パッケージは, 段をつなぐ画面の既定と
    同じく, 段の学習のプロジェクトの出力先から作ったもの. 全ての段に推論
    パッケージがあっても, 段をつないだ結果が無ければ none. 前の推論
    パッケージで段をつないだ結果しか無ければ stale (戻る段階は学習・評価).
    段の既定の推論パッケージの組で段をつないだ結果があれば done で, 次の
    1 手は最も新しい結果の画面 (段に分けない問題と同じ)

    合うテンプレートの無い段は, 学習のコードもユーザーが用意するので, 学習と推論
    パッケージを待たない. 全ての段がそうなら skip. 合うテンプレートの無い段がある
    か, 段の間で表の列でないものを渡す問題は, 段をつなぐ画面を使えないので,
    段ごとの推論で決める
    (outside_progress)

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    problem: dict[str, Any]
        問題の設定 (段が 2 つ以上)

    Returns
    ----------
    progress: dict[str, Any]
        state, summary, back, next
    """
    # 合うテンプレートの無い段だけなら, この段階は要らない
    from ml_provide.chains import part_choices

    upgraded = ml_quest.upgrade_problem(problem)
    needs = [ml_quest.stage_needs(upgraded, index)["infer"]
             for index in range(len(upgraded["ml"]["parts"]))]
    reason = next((str(need["reason"]) for need in needs
                   if "reason" in need), None)
    if reason is not None and not any(need["needed"] for need in needs):
        progress = progress_state("skip", reason)
        return progress

    # 書きかけ (確認に error が残る) は段をつなげない
    unfinished = ml_quest.get_value(upgraded, "ml.use") is not True or any(
        item["level"] == "error" for item in ml_quest.check(upgraded)
    )
    if unfinished:
        progress = progress_state(
            "blocked", "問題の設定が仕上がっていません (問題の設定の段階で"
            "仕上げてください)。", "problem"
        )
        return progress
    try:
        chain = ml_quest.chain_of(upgraded)
    except ValueError as error:
        LOGGER.warning("段のつなぎを作れません", exc_info=error)
        raise HTTPException(
            422, "問題の設定から段のつなぎを作れません。"
        ) from error
    assert chain is not None

    # 学習が済んでいない段と, 学習の結果が古い段 (段の順). 残るうちは
    # 推論でなく, その段の学習への案内 (短い文). 前提が不足 (戻る段階は
    # 学習・評価) は, 学習が要る段のどれも学習していないときだけ. 一部の
    # 段を学習した後は未着手, 学習の結果が古い段だけなら古い (戻る段階は
    # 学習・評価) にし, 進んでいる途中で赤を出さない
    entries = get_store(request).read(quarantine=False)
    # (段は「2 段目「傘」」の形で呼ぶ. ML-Studio の段の欄と同じ)
    titles = {
        str(link["id"]): part_title(index, str(link["id"]))
        for index, link in enumerate(chain["parts"])
    }
    joined_here = not ml_quest.passes_any(upgraded)
    chain = {**chain, "parts": [
        link for link, need in zip(chain["parts"], needs, strict=True)
        if need["needed"]
    ]}
    untrained, stale = part_trainings(upgraded, chain, entries)
    if untrained or stale:
        first = next(
            str(link["id"]) for link in chain["parts"]
            if str(link["id"]) in untrained + stale
        )
        summary = remaining_summary(
            [titles[name] for name in untrained],
            [titles[name] for name in stale], titles[first], joined_here
        )
        needing = [str(link["id"]) for link in chain["parts"]]
        if untrained == needing:
            progress = progress_state("blocked", summary, "train")
        elif untrained:
            progress = progress_state("none", summary)
        else:
            progress = progress_state("stale", summary, "train")
        return progress
    if not joined_here:
        progress = outside_progress(
            request, problem_id, upgraded, chain, titles, entries
        )
        return progress

    # 推論パッケージの無い段 (段の順)
    missing = [
        str(link["id"]) for link in chain["parts"]
        if part_choices(entries, link["project"])[1] is None
    ]
    if missing:
        names = "、".join(titles[name] for name in missing)
        progress = progress_state(
            "none", f"{names}の推論パッケージがまだありません (段の学習の"
            "結果から作ってください)。",
            step=missing_step(
                request, problem_id, upgraded, chain, entries, missing,
                titles
            )
        )
        return progress

    # 学習し直した新しい実験のある段 (段の順. 開くと自動で登録する)
    fresh = fresh_parts(request, problem_id, upgraded, chain, entries)
    if fresh:
        names = "、".join(titles[name] for name in fresh)
        progress = progress_state(
            "stale", f"{names}に、{FRESH_SUMMARY}", "train",
            next_step(CHAIN_LABEL, f"{AUTO_DETAIL}{CHAIN_ACTION}")
        )
        return progress

    # 段の既定の推論パッケージの組でまだ推論していなければ, 前の結果が
    # あっても済みにせず古いにし, 段をつなぐ画面を案内する (古いモデルの
    # 結論へ案内しない)
    joined = next_step(CHAIN_LABEL, CHAIN_DETAIL, f"/chains/{problem_id}")
    defaults = {
        str(link["id"]): part_choices(entries, link["project"])[1]
        for link in chain["parts"]
    }
    since = max(
        (stamp for entry in entries
         if str(entry.get("id")) in defaults.values()
         and (stamp := added_time(entry)) is not None),
        default=None
    )
    try:
        used = defaults_used(request, problem_id, defaults, since)
    except OSError as error:
        LOGGER.warning("結果の保存先を読めません", exc_info=error)
        progress = progress_state("none", UNREADABLE_SUMMARY, step=joined)
        return progress
    # 段をつないだ結果が 1 つも無いうちは, 段の推論パッケージがそろっても
    # 済みにしない
    if used is None:
        progress = progress_state("none", CHAIN_NOT_YET, step=joined)
        return progress
    if used is False:
        progress = progress_state("stale", CHAIN_UNUSED, "train", joined)
        return progress

    # 段をつないだ結果があれば, 最も新しい結果の画面 (結論の画面) へ
    # 案内する (段の推論パッケージを単独で使った結果は最終の答えでない
    # ので数えない). 無いか要約を作れなければ, 段をつなぐ画面を案内する
    summary, found = result_step(
        request, "全ての段に推論パッケージがあります。", {problem_id},
        lambda meta: chain_problem_id(meta) == problem_id
    )
    progress = progress_state("done", summary, step=found or joined)

    return progress


def packages_text(bundles: int, policies: int) -> str:
    """
    登録したパッケージの数を, 種類ごとに言う文を返す関数

    Parameters
    ----------
    bundles: int
        推論パッケージの数
    policies: int
        方策パッケージの数

    Returns
    ----------
    text: str
        1 つも無い種類は言わない文 (「推論パッケージが 2 件あります。」)
    """
    counts = [
        f"{name}が {count} 件" for name, count in
        (("推論パッケージ", bundles), ("方策パッケージ", policies)) if count
    ]
    text = f"{'、'.join(counts)}あります。"

    return text


def outside_progress(
    request: Request, problem_id: str, upgraded: dict[str, Any],
    chain: dict[str, Any], titles: dict[str, str],
    entries: list[dict[str, Any]]
) -> dict[str, Any]:
    """
    合うテンプレートの無い段があるか, 段の間で表の列でないものを渡す問題の, 学習が
    済んだ後の推論の進みを決める関数

    段をつなぐのはユーザーのコードなので, 段をつなぐ画面へは案内せず, 推論
    パッケージも自動では登録しない. 推論パッケージの無い段があれば none,
    学習し直した新しい実験があるか, 新しく登録した推論パッケージでまだ推論
    していなければ stale. どれも無ければ, 最後の段の推論パッケージの結果で
    決める. 方策を学ぶ段は, 推論パッケージの代わりに方策パッケージで同じように
    決める (登録していない新しい実験は見ない)

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    upgraded: dict[str, Any]
        最新のバージョンに上げた問題の設定 (段が 2 つ以上)
    chain: dict[str, Any]
        段のつなぎ (ML-Quest の chain_of から, 推論パッケージの要る段だけを
        残したもの)
    titles: dict[str, str]
        段の名前ごとの呼び名 (「2 段目「傘」」の形)
    entries: list[dict[str, Any]]
        登録した推論パッケージ (登録の順)

    Returns
    ----------
    progress: dict[str, Any]
        state, summary, back, next
    """
    from ml_provide.chains import from_part, part_choices

    # パッケージの無い段 (段の順). 登録するものはユーザーが選ぶ. 方策を学ぶ
    # 段は, 推論パッケージでなく方策パッケージを作る
    acts = {
        str(link["id"]) for link in chain["parts"]
        if ml_quest.handoff(upgraded, str(link["id"]))["policy"] is not None
    }
    policies = read_policies(get_store(request), quarantine=False)
    acting = {
        str(link["id"]): next(
            (entry for entry in reversed(policies)
             if from_part(entry, link["project"])), None
        )
        for link in chain["parts"] if str(link["id"]) in acts
    }
    defaults = {
        str(link["id"]): part_choices(entries, link["project"])[1]
        for link in chain["parts"] if str(link["id"]) not in acts
    }
    missing = [titles[name] for name, chosen in defaults.items()
               if chosen is None]
    if missing:
        names = "、".join(missing)
        progress = progress_state(
            "none", f"{names}の推論パッケージがまだありません (段の学習の"
            "結果から作ってください)。",
            step=next_step(
                "実験の一覧から登録",
                f"{names}の学習の結果から推論パッケージを作ります。",
                ADD_EXPERIMENTS_PATH
            )
        )
        return progress
    unset = [titles[name] for name, entry in acting.items() if entry is None]
    if unset:
        names = "、".join(unset)
        progress = progress_state(
            "none", f"{names}の方策パッケージがまだありません (方策パッケージの"
            "「実験の一覧から登録」で登録してください)。",
            step=next_step(
                "実験の一覧から登録",
                "「方策パッケージ」の「実験の一覧から登録」で選びます。",
                "/policies"
            )
        )
        return progress

    # 学習し直した新しい実験のある段 (段の順)
    fresh = fresh_parts(request, problem_id, upgraded, chain, entries)
    if fresh:
        names = "、".join(titles[name] for name in fresh)
        progress = progress_state(
            "stale", f"{names}に、{FRESH_SUMMARY}", "train",
            next_step(
                "実験の一覧から登録",
                f"{names}の新しい実験の推論パッケージを登録します。",
                ADD_EXPERIMENTS_PATH
            )
        )
        return progress

    # 前の推論パッケージの結果しか無い段は, 段の順に古いと伝える. 結果が
    # 1 つも無い段は, 自分のコードだけで使うこともあるので, 最後の段で
    # だけ推論へ案内する
    last = str(chain["parts"][-1]["id"])
    for link in chain["parts"]:
        name = str(link["id"])
        chosen = acting.get(name) or next(
            entry for entry in entries
            if str(entry.get("id")) == defaults.get(name)
        )
        if name in acting:
            step = policy_step(chosen)
            unused, newer = POLICY_NOT_YET, NEW_POLICY_NOT_YET
        else:
            label, detail = predict_action(chosen)
            step = next_step(label, detail, f"/bundles/{chosen['id']}")
            unused, newer = NOT_YET_SUMMARY, NEW_NOT_YET
        try:
            used = default_used(
                request, chosen, policies if name in acting else entries,
                link["project"], name in acting
            )
        except OSError as error:
            LOGGER.warning("結果の保存先を読めません", exc_info=error)
            progress = progress_state("none", UNREADABLE_SUMMARY, step=step)
            return progress
        if used is False:
            progress = progress_state(
                "stale", f"{titles[name]}の{newer}", "train", step
            )
            return progress
        if used is None and name == last:
            progress = progress_state(
                "none", f"{titles[name]}の{unused}", step=step
            )
            return progress

    # 最終の答えに最も近い, 最後の段の結果の画面へ案内する. つなぎの文は
    # 最後に足す (当てにならない結果の文を先に読めるように). 方策の結果には
    # 結論の画面が無いので, 最後の段が方策なら次の 1 手は出さない (段に
    # 分けない問題と同じ)
    final = {str(defaults[last])} if last in defaults else set()
    summary, found = result_step(
        request, packages_text(len(defaults), len(acting)), final,
        lambda meta: last in defaults
        and meta.get("bundle_id") == defaults[last]
    )
    progress = progress_state("done", summary + JOIN_OUTSIDE, step=found)

    return progress


def default_used(
    request: Request, chosen: dict[str, Any], entries: list[dict[str, Any]],
    project: str, acts: bool = False
) -> Optional[bool]:
    """
    段の既定の推論パッケージに, 推論の結果があるかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    chosen: dict[str, Any]
        段の既定の推論パッケージの登録
    entries: list[dict[str, Any]]
        登録した推論パッケージ (登録の順)
    project: str
        段の学習のプロジェクトの場所
    acts: bool = False
        方策を学ぶ段か (chosen と entries は方策パッケージの登録)

    Returns
    ----------
    used: Optional[bool]
        既定の推論パッケージに結果があれば True. その段のほかの推論
        パッケージにだけ結果があれば False. どれにも無ければ None

    Raises
    ----------
    OSError
        結果の保存場所を読めない場合
    """
    # 段の選び方は段をつなぐ画面と同じ (段の学習のプロジェクトの出力先)
    from ml_provide.chains import from_part

    mine = {str(chosen.get("id"))}
    others = {str(entry.get("id")) for entry in entries
              if not entry.get("error") and from_part(entry, project)}
    used: Optional[bool] = None
    for ids, found in ((mine, True), (others, False)):
        if has_result(request, set() if acts else ids, ids if acts else set()):
            used = found
            break

    return used


def defaults_used(
    request: Request, problem_id: str, defaults: dict[str, Optional[str]],
    since: Optional[datetime] = None
) -> Optional[bool]:
    """
    段の既定の推論パッケージの組で, 段をつないで推論した結果があるかを
    返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    defaults: dict[str, Optional[str]]
        段の名前から既定の推論パッケージの識別子 (既定が無い段は None)
    since: Optional[datetime] = None
        既定の推論パッケージを最後に登録した時刻 (分からなければ None)

    Returns
    ----------
    used: Optional[bool]
        段をつないだ結果のどれかが, 既定のある全ての段で既定の推論
        パッケージを使っているか, since より後に推論したものなら True
        (既定を登録した後に選び直して推論したのはユーザーが選んだため).
        どれも当たらなければ False.
        その問題の段をつないだ結果が無ければ None. 段ごとの推論パッケージを
        記録していない結果は, 比べられないので既定で推論したものとする
        (読めない結果は飛ばす)
    """
    store = get_store(request)
    used: Optional[bool] = None
    for result_id, meta in results_with(store, {problem_id}):
        if chain_problem_id(meta) != problem_id:
            continue
        made = result_time(result_id)
        if since is not None and made is not None and (
            made >= since.replace(microsecond=0)
        ):
            return True
        parts = meta["chain"].get("parts")
        if not isinstance(parts, list):
            return True
        chosen = {
            str(part.get("id")): str(part.get("bundle_id"))
            for part in parts if isinstance(part, dict)
        }
        if all(
            bundle_id is None or chosen.get(name) == bundle_id
            for name, bundle_id in defaults.items()
        ):
            return True
        used = False

    return used


def result_time(result_id: str) -> Optional[datetime]:
    """
    結果の識別子の頭の時刻 (秒の単位) を返す関数

    Parameters
    ----------
    result_id: str
        結果の識別子 (頭は「年月日-時分秒」)

    Returns
    ----------
    stamp: Optional[datetime]
        手元の時刻 (タイムゾーン付き. 読めなければ None)
    """
    try:
        stamp = datetime.strptime(result_id[:15], "%Y%m%d-%H%M%S")
    except ValueError:
        return None

    return stamp.astimezone()


def missing_step(
    request: Request, problem_id: str, upgraded: dict[str, Any],
    chain: dict[str, Any], entries: list[dict[str, Any]],
    missing: list[str], titles: dict[str, str]
) -> dict[str, Any]:
    """
    段に分けた問題で, 推論パッケージの無い段があるときの次にすることを返す
    関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    upgraded: dict[str, Any]
        最新のバージョンに上げた問題の設定 (段が 2 つ以上)
    chain: dict[str, Any]
        段のつなぎ (ML-Quest の chain_of)
    entries: list[dict[str, Any]]
        登録した推論パッケージ (登録の順)
    missing: list[str]
        推論パッケージの無い段の名前 (段の順)
    titles: dict[str, str]
        段の名前ごとの呼び名 (「2 段目「傘」」の形)

    Returns
    ----------
    step: dict[str, Any]
        次にすること (next_step の形)
    """
    # 段の推論パッケージを持つ実験 (段の学習のプロジェクトの出力先の下)
    rows = experiment_rows(request, problem_id)
    projects = {str(link["id"]): link["project"] for link in chain["parts"]}
    part_rows = {
        name: [row for row in rows
               if from_project({"path": row["path"]}, projects[name])]
        for name in missing
    }
    # 自動で登録できるもの (判定が赤でない実験のある推論パッケージの無い段と,
    # 推論パッケージのある段の新しい実験) が 1 つでも残る間は, 段階の頭を
    # 開くと自動で登録して段をつなぐ画面へ移る (行き先は登録するまで決まら
    # ないので段階の頭). 自動の登録は行き先が null のときだけ動くので, 赤
    # だけの段があっても, 先に自動の登録を済ませる
    automatic = any(
        auto_candidate(found) is not None for found in part_rows.values()
    ) or bool(fresh_parts(request, problem_id, upgraded, chain, entries))
    if automatic:
        step = next_step(CHAIN_LABEL, f"{AUTO_DETAIL}{CHAIN_ACTION}")
        return step
    # 自動で登録できるものが無くなったら, 実験の一覧のダイアログを開く
    # 推論パッケージの一覧を指す. 段をつなぐ画面にはこのボタンが無く,
    # 段階の頭 (null) を指すと, ML-Studio のバーが段をつなぐ画面で
    # 「この画面で」と出すため
    reds = [name for name in missing if part_rows[name]]
    if reds:
        detail = (
            f"{'、'.join(titles[name] for name in reds)}の学習した実験は"
            "どれも比べる相手を明らかに下回りました。推論パッケージの一覧の"
            "「実験の一覧から登録」で判定を確認してから選びます。"
        )
    else:
        detail = (
            f"{'、'.join(titles[name] for name in missing)}の学習の結果から"
            "推論パッケージを作ります。"
        )
    step = next_step("実験の一覧から登録", detail, ADD_EXPERIMENTS_PATH)

    return step


def fresh_parts(
    request: Request, problem_id: str, upgraded: dict[str, Any],
    chain: dict[str, Any], entries: list[dict[str, Any]]
) -> list[str]:
    """
    段に分けた問題で, 推論パッケージを登録した後に学習し直した新しい実験の
    ある段を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    upgraded: dict[str, Any]
        最新のバージョンに上げた問題の設定 (段が 2 つ以上)
    chain: dict[str, Any]
        段のつなぎ (ML-Quest の chain_of)
    entries: list[dict[str, Any]]
        登録した推論パッケージ (登録の順)

    Returns
    ----------
    names: list[str]
        新しい実験のある段の名前 (段の順)
    """
    rows = experiment_rows(request, problem_id)
    names = [
        str(link["id"]) for link in chain["parts"]
        if part_fresh(request, problem_id, rows, entries, link["project"])
    ]

    return names


def part_fresh(
    request: Request, problem_id: str, rows: list[dict[str, Any]],
    entries: list[dict[str, Any]], project: Optional[str]
) -> Optional[dict[str, Any]]:
    """
    段の学習のプロジェクトの新しい実験の行を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    rows: list[dict[str, Any]]
        問題の推論パッケージを持つ実験の行 (新しい順)
    entries: list[dict[str, Any]]
        登録した推論パッケージ (登録の順)
    project: Optional[str]
        段の学習のプロジェクトの場所

    Returns
    ----------
    row: Optional[dict[str, Any]]
        新しい実験の行 (fresh_row. 段の推論パッケージがまだ無い段と,
        新しい実験の無い段は None)
    """
    # 段の選び方は段をつなぐ画面と同じ (段の学習のプロジェクトの出力先)
    from ml_provide.chains import from_part

    if not project:
        return None
    mine = [
        entry for entry in entries
        if not entry.get("error") and from_part(entry, project)
    ]
    candidates = [
        row for row in rows if from_project({"path": row["path"]}, project)
    ]
    row = fresh_row(request, problem_id, candidates, mine)

    return row


def chain_problem_id(meta: dict[str, Any]) -> Optional[str]:
    """
    段をつないだ結果の, 問題の識別子を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        結果の result.yaml の中身

    Returns
    ----------
    problem_id: Optional[str]
        chain の problem_id (段をつないだ結果でないか, 記録が無ければ None)
    """
    chain = meta.get("chain")
    problem_id = chain.get("problem_id") if isinstance(chain, dict) else None

    return problem_id if isinstance(problem_id, str) else None


def part_trainings(
    upgraded: dict[str, Any], chain: dict[str, Any],
    entries: list[dict[str, Any]]
) -> tuple[list[str], list[str]]:
    """
    段に分けた問題で, 学習が済んでいない段と学習の結果が古い段を返す関数

    段の学習のプロジェクトに完了した実験も推論パッケージを持つ実験も無く,
    そこから作った推論パッケージの登録も無ければ, 学習が済んでいない.
    完了した最も新しい実験より後に, データセットかモデルの定義が変わって
    いれば, 学習の結果が古い

    Parameters
    ----------
    upgraded: dict[str, Any]
        最新のバージョンに上げた問題の設定 (段が 2 つ以上)
    chain: dict[str, Any]
        段のつなぎ (ML-Quest の chain_of)
    entries: list[dict[str, Any]]
        登録した推論パッケージ (登録の順)

    Returns
    ----------
    found: tuple[list[str], list[str]]
        学習がまだ済んでいない段と, 学習の結果が古い段の名前 (どちらも
        段の順)
    """
    # 学習は済んでも推論パッケージがまだ無い段は, 後の判定 (none) に回す
    from ml_provide.chains import part_choices

    untrained: list[str] = []
    stale: list[str] = []
    for link in chain["parts"]:
        name = str(link["id"])
        needs = ml_quest.stage_needs(upgraded, name)
        trained, old = part_training(link["project"], needs)
        if old:
            stale.append(name)
        elif not trained and (
            part_choices(entries, link["project"])[1] is None
        ):
            untrained.append(name)
    found = (untrained, stale)

    return found


@router.get("/progress")
def get_progress(request: Request, problem: str) -> dict[str, Any]:
    """
    ML-Studio の段階の並びに出す, 推論の段階の進みを問題の単位で返す関数

    読むだけでファイルは動かさない. 動いている処理は無いので running は
    返さない

    Parameters
    ----------
    request: Request
        リクエスト
    problem: str
        問題の識別子 (保存場所の直下のディレクトリの名前)

    Returns
    ----------
    progress: dict[str, Any]
        state (skip, blocked, stale, done, none), summary (短い文), back
        (blocked では train か problem. stale では problem か train. train
        は新しい実験か, 段に分けた問題で学習の結果が古い段. 他は None),
        next (label, detail, path を持つ次の 1 手. 無ければ None),
        problem_name (問題の設定の名前. 空か読めなければ None. 推論パッケー
        ジの一覧の「表示する物」の文に, 識別子の代わりに出す)

    Raises
    ----------
    HTTPException
        問題が無いか識別子の形が違えば 404, 壊れた問題のファイルと読めない
        場所は 422
    """
    # 読めない場所の 422 (例外の文は出さない) と, 形のエラーの 500
    # (ML-Studio のホームが問題の数だけ呼ぶので, 同じファイルと場所を 1 回の
    # 要求の中で調べ直さない)
    with one_request():
        try:
            progress = progress_of(request, problem)
        except (OSError, RuntimeError) as error:
            LOGGER.warning("記録の場所を調べられません", exc_info=error)
            raise HTTPException(
                422, "記録の場所を調べられません (権限と、循環したリンクが無い"
                "ことを確認してください)。"
            ) from error
        name = problem_title(request, problem)

    return {**progress, "problem_name": name}


def problem_title(request: Request, problem_id: str) -> Optional[str]:
    """
    問題の設定の名前を返す関数 (読めなければ None. 名前のために進捗の全体
    をエラーにしないため)

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子

    Returns
    ----------
    name: Optional[str]
        問題の設定の name (前後の空白を除く). 空か読めなければ None
    """
    try:
        name = progress_problem(request, problem_id).get("name")
    except HTTPException:
        return None
    text = name.strip() if isinstance(name, str) else ""

    return text or None


def auto_candidate(
    rows: list[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    開いたときに登録する実験の行を選ぶ関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        推論パッケージを持つ実験の行 (新しい順)

    Returns
    ----------
    row: Optional[dict[str, Any]]
        判定が赤でない行のうち最も新しいもの (全て赤なら None. 赤の実験
        を登録するかはユーザーが判定を見て決めるため)
    """
    # 学習・評価の段階は選んだ実験を残さないので, 最も新しいものを使う
    # (判定は選ぶまでの行だけ読む)
    row = next(
        (item for item in rows if row_verdict(item)["level"] != "bad"), None
    )

    return row


def auto_tried(request: Request) -> set[tuple[str, str]]:
    """
    自動で登録した問題と実験の組を返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    tried: set[tuple[str, str]]
        問題の識別子と実験の推論パッケージの場所の組 (起動している間だけ
        記録する. 外した後に新しい実験と数え直して登録し直さないため)
    """
    state = request.app.state
    tried: Optional[set[tuple[str, str]]] = getattr(state, "auto_tried", None)
    if tried is None:
        tried = set()
        state.auto_tried = tried

    return tried


def made_from_row(entry: dict[str, Any], row: dict[str, Any]) -> bool:
    """
    推論パッケージの登録が, 実験の行から作ったものかを返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録 (path, copied_from, made_from を見る)
    row: dict[str, Any]
        実験の行 (path は実験の中の推論パッケージの実際の場所)

    Returns
    ----------
    found: bool
        登録の場所かコピーした元が行の推論パッケージと同じか, 作った重み
        の実験が行の実験の中なら True (読めない場所は飛ばす)
    """
    bundle, run = Path(row["path"]), run_of(row)
    for key in ("path", "copied_from", "made_from"):
        text = entry.get(key)
        if not isinstance(text, str):
            continue
        try:
            place = real_place(Path(text).expanduser())
        except (OSError, RuntimeError, ValueError):
            continue
        if place == bundle or place.is_relative_to(run):
            return True

    return False


def added_time(entry: dict[str, Any]) -> Optional[datetime]:
    """
    推論パッケージを登録した時刻を返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    stamp: Optional[datetime]
        added_at の時刻 (タイムゾーン付き. 無いか読めなければ None)
    """
    text = entry.get("added_at")
    if not isinstance(text, str):
        return None
    try:
        stamp = datetime.fromisoformat(text)
    except ValueError:
        return None

    return stamp if stamp.tzinfo is not None else None


def fresh_row(
    request: Request, problem_id: str, rows: list[dict[str, Any]],
    entries: list[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    推論パッケージを登録した後に学習し直した, 新しい実験の行を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    rows: list[dict[str, Any]]
        学習のプロジェクトの推論パッケージを持つ実験の行 (新しい順)
    entries: list[dict[str, Any]]
        その問題 (段に分けた問題では段) の推論パッケージの登録

    Returns
    ----------
    row: Optional[dict[str, Any]]
        判定が赤でない最も新しい実験 (auto_candidate) が, どの登録からも
        作られておらず, どの登録よりも後にでき, 前に自動で登録していない
        ならその行. 登録が無ければ None (最初の 1 回の自動の登録で扱う)
    """
    # どの実験よりも後に登録していれば, 新しい実験は無い (下の時刻の比べと
    # 同じ. 判定のファイルを読まずに済ませる)
    stamps = [stamp for stamp in map(added_time, entries)
              if stamp is not None]
    if not entries or not rows or (
        stamps and max(stamps) >= max(map(row_time, rows))
    ):
        return None
    # 新しい実験の後に古い実験を選んで登録したときは, ユーザーの選択を覆さない
    chosen = auto_candidate(rows)
    if chosen is None:
        return None
    if (problem_id, chosen["path"]) in auto_tried(request):
        return None
    if any(made_from_row(entry, chosen) for entry in entries):
        return None
    made = row_time(chosen)
    if any(stamp >= made for stamp in stamps):
        return None

    return chosen


def auto_register(request: Request, problem_id: str) -> dict[str, Any]:
    """
    推論パッケージの無い問題に, 学習した実験の推論パッケージを登録する関数

    登録の後に学習し直した新しい実験があれば, その実験の推論パッケージを
    登録する. 段に分けた問題は, 推論パッケージの無い段と新しい実験のある
    段ごとに, その段の学習のプロジェクトの実験から登録する

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子

    Returns
    ----------
    outcome: dict[str, Any]
        created (登録したか), bundle (登録した推論パッケージ. 同時に
        呼ばれた別の要求が先に登録した場合はその推論パッケージ. 段に
        分けた問題では最後に登録したもの. 他は None), problem_name
        (問題の名前), reason (登録しなかった理由. 何もしなくてよいときは
        None), chained (段をつなぐ画面を使う問題か)
    """
    problem = progress_problem(request, problem_id)
    upgraded = ml_quest.upgrade_problem(problem)
    outside = ml_quest.is_chained(upgraded) and ml_quest.passes_any(upgraded)
    chained = ml_quest.is_chained(upgraded) and not outside
    outcome: dict[str, Any] = {
        "created": False, "bundle": None, "problem_name": None,
        "reason": None, "chained": chained
    }
    # 段の間を自分のコードでつなぐ問題は, 登録する実験もユーザーが選ぶ
    if outside:
        return outcome
    # 新しい実験の無い推論パッケージが既にある, 前提が不足, などは何も
    # しない (二重に登録しないため. 他の実験は「実験の一覧から登録」で足す)
    progress = progress_of(request, problem_id)
    fresh = progress["state"] == "stale" and progress["back"] == "train"
    if progress["state"] != "none" and not fresh:
        return outcome
    # 推論パッケージがあって結果の無い none (行き先がパッケージの画面か段を
    # つなぐ画面) は何もしない. ユーザーが選んで登録したパッケージがあるのに,
    # 別の実験のパッケージを重ねて登録しないため. 段の学習が残る none と
    # stale (次にすることが無い) も何もしない. 学習した段だけを登録して段を
    # つなぐ画面へ移っても, 残る段が無いので推論できないため
    step = progress.get("next", {})
    if step is None or (not fresh and step.get("path") is not None):
        return outcome
    if chained:
        outcome.update(chain_register(request, problem_id, problem))
        return outcome
    rows = experiment_rows(request, problem_id, whole=True)
    if not rows:
        return outcome
    if fresh:
        linked, origin, _ = problem_bundles(request, problem_id)
        chosen = fresh_row(request, problem_id, rows, linked + origin)
        if chosen is not None:
            register_row(request, problem_id, rows, chosen, outcome)
        return outcome
    chosen = auto_candidate(rows)
    if chosen is None:
        # 進捗が全て赤の行き先を指す前 (キャッシュが古い間) に呼ばれたときだけ
        # 届く. 画面はこの理由を出し, 進捗を読み直すと行き先の文に替わる
        outcome["reason"] = ALL_BAD_DETAIL
        return outcome
    register_row(request, problem_id, rows, chosen, outcome)

    return outcome


def chain_register(
    request: Request, problem_id: str, problem: dict[str, Any]
) -> dict[str, Any]:
    """
    段に分けた問題の, 推論パッケージの無い段と新しい実験のある段ごとに,
    学習した実験の推論パッケージを登録する関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    problem: dict[str, Any]
        問題の設定 (段が 2 つ以上)

    Returns
    ----------
    outcome: dict[str, Any]
        auto_register と同じ形 (chained は除く)
    """
    # 段の選び方は実験の一覧と同じ (段の学習のプロジェクトの出力先の下)
    from ml_provide.chains import part_choices

    outcome: dict[str, Any] = {
        "created": False, "bundle": None, "problem_name": None,
        "reason": None
    }
    upgraded = ml_quest.upgrade_problem(problem)
    rows = experiment_rows(request, problem_id, whole=True)
    entries = get_store(request).read(quarantine=False)
    for index in range(len(upgraded["ml"]["parts"])):
        # 推論パッケージがある段は, 新しい実験があるときだけ登録する
        project = ml_quest.project_of(
            ml_quest.part_problem(upgraded, index)
        )["path"]
        if part_choices(entries, project)[1] is not None:
            # 推論パッケージがある段は, 新しい実験があれば登録する
            fresh = part_fresh(request, problem_id, rows, entries, project)
            if fresh is not None:
                register_row(request, problem_id, rows, fresh, outcome)
            continue
        candidates = [row for row in rows
                      if from_project({"path": row["path"]}, project)]
        if not candidates:
            continue
        chosen = auto_candidate(candidates)
        if chosen is None:
            outcome["reason"] = ALL_BAD_DETAIL
            continue
        register_row(request, problem_id, rows, chosen, outcome)
    if outcome["created"]:
        outcome["reason"] = None

    return outcome


def register_row(
    request: Request, problem_id: str, rows: list[dict[str, Any]],
    chosen: dict[str, Any], outcome: dict[str, Any]
) -> None:
    """
    実験の行の推論パッケージを, 実験の一覧から登録するのと同じ名前で登録
    し, 問題につなぐ関数

    書いた式で学習した実験は, 使う値ごとの推論パッケージを全て登録する. 開く
    画面と次にすることが, 設定の先頭に書いた値になるように, 先頭の値を最後に
    登録する

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    rows: list[dict[str, Any]]
        登録できる行
    chosen: dict[str, Any]
        選んだ実験の行
    outcome: dict[str, Any]
        auto_register の結果 (bundle, problem_name, created を書く)

    Returns
    ----------
    None
    """
    for row in reversed(values_of(rows, chosen)):
        register_one(request, problem_id, row, outcome)


def register_one(
    request: Request, problem_id: str, chosen: dict[str, Any],
    outcome: dict[str, Any]
) -> None:
    """
    推論パッケージ 1 つを登録し, 問題につなぐ関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    chosen: dict[str, Any]
        登録する行
    outcome: dict[str, Any]
        auto_register の結果 (bundle, problem_name, created を書く)

    Returns
    ----------
    None
    """
    name = next(
        (item["name"] for item in chosen["problems"]
         if item["id"] == problem_id),
        chosen["problem"]
    )
    outcome["problem_name"] = name
    # 自動で登録した実験 (外した後に新しい実験と数え直さないため)
    auto_tried(request).add((problem_id, str(chosen["path"])))
    # 値ごとの推論パッケージは, 一覧で見分けられるように値の名前を先頭に
    head = f"{chosen['value']} / " if chosen.get("value") else ""
    body = BundleRegister(
        path=chosen["path"], name=f"{head}{chosen['problem']} "
        f"({chosen['experiment']})", problem=problem_id
    )
    try:
        outcome["bundle"] = register_bundle(request, body)
    except HTTPException as error:
        # 同時に開いた別の画面が先に登録した場合は, 登録済みとして返す
        if error.status_code != 400:
            raise
        resolved = str(Path(chosen["path"]).resolve())
        same = [
            entry for entry in get_store(request).read()
            if entry.get("path") == resolved
        ]
        if not same:
            raise
        outcome["bundle"] = bundle_view(same[0])
        return
    outcome["created"] = True


@router.post("/problems/{problem_id}/bundle")
def register_problem_bundle(
    request: Request, problem_id: str
) -> dict[str, Any]:
    """
    ML-Studio で選んだ問題に推論パッケージが無ければ, 学習した実験の推論
    パッケージを登録する関数

    判定が赤でない実験のうち最も新しいものを, 実験の一覧から登録するのと
    同じ名前で登録し, 問題につなぐ. 推論パッケージが既にあれば, 登録の後に
    学習し直した新しい実験があるときだけ同じく登録する

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子 (保存場所の直下のディレクトリの名前)

    Returns
    ----------
    outcome: dict[str, Any]
        created, bundle, problem_name, reason, chained (auto_register)

    Raises
    ----------
    HTTPException
        問題が無いか識別子の形が違えば 404, 壊れた問題のファイルと読めない
        場所は 422, 読めない推論パッケージは 400
    """
    try:
        outcome = auto_register(request, problem_id)
    except (OSError, RuntimeError) as error:
        LOGGER.warning("記録の場所を調べられません", exc_info=error)
        raise HTTPException(
            422, "記録の場所を調べられません (権限と、循環したリンクが無い"
            "ことを確認してください)。"
        ) from error

    return outcome
