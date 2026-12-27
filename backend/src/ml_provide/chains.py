"""
段に分けた問題の段をつなぎ, 段の順に推論する API
"""
import logging
import shutil
from functools import partial
from pathlib import Path
from typing import Any, Optional

import ml_inference
import ml_quest
import numpy as np
import pandas as pd
import yaml
from fastapi import APIRouter, HTTPException, Request
from ml_quest.apply import conclusion_scope
from pydantic import BaseModel, Field

from ml_provide.aheads import (
    ACTUAL,
    TARGET_TIME,
    ahead_rule,
    lag_columns,
    newest_basis,
    row_outcomes,
    triage_terms,
    with_lag,
)
from ml_provide.api import (
    PREDICT_LOCK,
    RESULT_LOCK,
    decide_into,
    find_result,
    get_store,
    read_meta,
    result_view,
    save_result,
    user_code_error,
    user_error,
    writing,
)
from ml_provide.bundle_kinds import column_bundle, readable_bundle
from ml_provide.cache import open_bundle, remember_warnings
from ml_provide.class_words import (
    answered,
    spoken,
    worded,
)
from ml_provide.experiments import origin_ids
from ml_provide.licenses import bundle_licenses
from ml_provide.link_values import (
    Link,
    LinkError,
    Passed,
    linked_values,
    uses_past,
)
from ml_provide.part_names import part_title
from ml_provide.problem_files import READ_ERRORS, SHAPE_ERRORS, problem_info
from ml_provide.progress import (
    ID_PATTERN,
    PROBLEM_FILE,
    problem_bundles,
    progress_problem,
)
from ml_provide.reasons import (
    read_input,
    screen_hint,
    unknown_columns,
    without_reading_hint,
)
from ml_provide.result_names import part_experiment, trained_of
from ml_provide.sentences import inner
from ml_provide.store import Store
from ml_provide.terms import terms_of
from ml_provide.unexpected import mark_user_code

router = APIRouter()
LOGGER = logging.getLogger(__name__)

# 途中の段の表を返す行の上限
CHAIN_ROWS = 200

# 最終の答えを返す行の上限 (多い分は新しい行から)
MAX_ANSWERS = 1000

# 途中の段の予測の表を置く場所 (結果のディレクトリから)
CHAIN_DIR = "chain"

# 推論のときに, 正解の列がどれも無くてよい手順 (ほかの手順は, 正解の列が複数
# なら 2 つ目からが無いと止まる)
OPTIONAL_STEPS = (
    "aggregate_rows", "fill_dates", "drop_missing", "drop_duplicates",
    "filter_rows"
)


class ChainPredict(BaseModel):
    # 段の名前から推論パッケージの id
    bundles: dict[str, str] = Field(default_factory=dict)
    source: Optional[str] = Field(default=None, max_length=4096)
    # 学習のときの読み方に重ねる設定 (画面の「読み方を決める」で決めたとき.
    # 無ければ段ごとの学習のときの読み方のまま)
    options: Optional[dict[str, Any]] = None


def chain_problem(
    request: Request, problem_id: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    保存場所の段に分けた問題を読み, 段のつなぎを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子

    Returns
    ----------
    found: tuple[dict[str, Any], dict[str, Any]]
        問題の設定 (バージョン 3 に移したもの) と, ML-Quest の chain_of

    Raises
    ----------
    HTTPException
        無い問題と保存場所の外の問題は 404, 壊れた問題, 段が 1 つの問題,
        段をつなげない問題 (機械学習を使わない, 直すところがある, 合う
        雛形の無い段がある, 段の間で表の列でないものを渡す) は 422
    """
    # 進捗と同じ確かめ方で読む
    problem = ml_quest.upgrade_problem(progress_problem(request, problem_id))
    if not ml_quest.is_chained(problem):
        raise HTTPException(422, "段に分けた問題ではありません。")
    if ml_quest.passes_any(problem):
        raise HTTPException(
            422, "この画面でつなげるのは、前の段で予測した表の列だけを、後ろの"
            "段に渡す問題です。この問題はこれに当てはまらないので、段と段は"
            "自分のコードでつないでください。"
        )
    try:
        chain = ml_quest.chain_of(problem)
    except SHAPE_ERRORS as error:
        raise HTTPException(
            422, f"段をつないで推論できません: {inner(error)}。"
        ) from error
    if chain is None:
        raise HTTPException(422, "段に分けた問題ではありません。")
    found = (problem, chain)

    return found


def from_part(entry: dict[str, Any], project: Optional[str]) -> bool:
    """
    推論パッケージの出どころが, 段の学習のプロジェクトの出力先の下にあるかを返す
    関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    project: Optional[str]
        段の学習のプロジェクトの場所 (記録が無ければ None)

    Returns
    ----------
    found: bool
        段の学習のプロジェクトから作った推論パッケージか
    """
    # 実験の一覧の絞りと同じ規則 (登録の場所, コピー元, 作った重みの実験)
    if not project:
        return False
    found = bool(origin_ids(entry, [{"path": project, "problem_ids": ["_"]}]))

    return found


def part_choices(
    entries: list[dict[str, Any]], project: Optional[str],
    siblings: Optional[list[Optional[str]]] = None
) -> tuple[list[dict[str, Any]], Optional[str]]:
    """
    段の推論パッケージの候補と既定の選択を返す関数

    同じ問題のほかの段の学習のプロジェクトから作った推論パッケージは, この段の
    候補にしない (1 段目に最終の段の推論パッケージを選べてしまわないため).
    どの段のプロジェクトのものでもない推論パッケージ (他の場所から登録した
    ものなど) は, ほかの推論パッケージとして後ろに並べる

    Parameters
    ----------
    entries: list[dict[str, Any]]
        登録した推論パッケージ (登録の順)
    project: Optional[str]
        段の学習のプロジェクトの場所
    siblings: Optional[list[Optional[str]]] = None
        同じ問題のほかの段の学習のプロジェクトの場所 (省くと除かない)

    Returns
    ----------
    choices: tuple[list[dict[str, Any]], Optional[str]]
        候補 (id, name, from_part. 段の学習のプロジェクトから作った推論パッケージが
        先) と, 既定の推論パッケージの id (段の学習のプロジェクトから作ったパッケージの
        うち最後に登録したもの. 無ければ None)
    """
    # 読めない登録 (理由付き) は候補にしない
    usable = [e for e in entries if not e.get("error")]
    rows: list[dict[str, Any]] = [
        {"id": str(e["id"]), "name": str(e.get("name") or e["id"]),
         "from_part": from_part(e, project)}
        for e in usable
    ]
    # 出どころの決まりは from_part と同じ (元の実験の判定のたどり方の
    # traced_places と同じ項目). この段のプロジェクトのものでもあれば残す
    others_of = [place for place in siblings or [] if place != project]
    mine = [row for row in rows if row["from_part"]]
    others = [
        row for row, entry in zip(rows, usable, strict=True)
        if not row["from_part"]
        and not any(from_part(entry, place) for place in others_of)
    ]
    choices = (mine + others, mine[-1]["id"] if mine else None)

    return choices


def result_scope(
    request: Request, problem_id: str
) -> tuple[set[str], dict[str, str]]:
    """
    問題の結果を絞り込むために, 問題の推論パッケージの識別子と, 推論
    パッケージごとの段の名前を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子 (12 桁の 16 進)

    Returns
    ----------
    scope: tuple[set[str], dict[str, str]]
        問題の推論パッケージの識別子 (推論パッケージの一覧の `problem_id`
        と `problem_ids` の絞り込みと同じ規則) と, 推論パッケージの識別子
        から段の名前への対応 (段をつなぐ設定の候補のうち, `from_part` が
        真の推論パッケージ. 2 つの段に該当するときは後の段. 段が 1 つの
        問題と, 読めない問題では空)
    """
    # 方策パッケージの結果は別の一覧なので数えない
    linked, origin, _ = problem_bundles(request, problem_id)
    ids = {str(entry.get("id")) for entry in linked + origin}

    # 段をつなぐ設定を読めない問題では, 段の名前だけを null にし, 結果の
    # 一覧は返す
    parts: dict[str, str] = {}
    try:
        problem = ml_quest.upgrade_problem(
            progress_problem(request, problem_id)
        )
        chain = (
            ml_quest.chain_of(problem) if ml_quest.is_chained(problem)
            else None
        )
    except HTTPException:
        chain = None
    except SHAPE_ERRORS as error:
        LOGGER.warning("段をつなぐ設定を作れません", exc_info=error)
        chain = None
    if chain is None:
        return ids, parts
    entries = get_store(request).read(quarantine=False)
    for link in chain["parts"]:
        choices, _ = part_choices(entries, link["project"])
        for choice in choices:
            if choice["from_part"]:
                parts[choice["id"]] = str(link["id"])
    scope = (ids, parts)

    return scope


@router.get("/chains")
def list_chains(request: Request) -> list[dict[str, Any]]:
    """
    保存場所の段に分けた問題の一覧を返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    chains: list[dict[str, Any]]
        id, name, parts (段の名前の並び), joinable (この段階で段を
        つなげるか. 合う雛形の無い段があるか, 段の間で表の列でないものを
        渡す問題は偽). 読めない問題と段が 1 つの問題は除く
    """
    # 識別子の形のディレクトリだけ (読めないものは飛ばす)
    chains: list[dict[str, Any]] = []
    root: Path = request.app.state.problems_dir
    try:
        children = sorted(root.iterdir()) if root.is_dir() else []
    except OSError as error:
        LOGGER.warning("問題の保存場所を読めません", exc_info=error)
        return chains
    for child in children:
        file = child / PROBLEM_FILE
        try:
            # 保存場所の外を指すものは, 開くときと同じく無いものに
            if not ID_PATTERN.fullmatch(child.name) or file.is_symlink() or (
                child.resolve().parent != root.resolve()
            ):
                continue
            problem = ml_quest.upgrade_problem(ml_quest.load_problem(file))
            if not ml_quest.is_chained(problem):
                continue
            names = [str(part.get("id")) for part in problem["ml"]["parts"]]
            joinable = not ml_quest.passes_any(problem)
        except (*READ_ERRORS, *SHAPE_ERRORS):
            continue
        chains.append({
            "id": child.name, "name": str(problem.get("name") or child.name),
            "parts": names, "joinable": joinable,
        })

    return chains


@router.get("/chains/{problem_id}")
def get_chain(request: Request, problem_id: str) -> dict[str, Any]:
    """
    段に分けた問題の段のつなぎと, 段ごとの推論パッケージの候補を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子

    Returns
    ----------
    view: dict[str, Any]
        id, name, final (最終の答えを決める段), decision (最終の答えの
        意思決定. 無ければ None), decision_text, parts (段ごとの id, index,
        final, outputs, inputs, project, choices, selected), source (推論
        するデータの既定. last_source)
    """
    # 段ごとの候補と既定の選択
    problem, chain = chain_problem(request, problem_id)
    entries = get_store(request).read(quarantine=False)
    parts = []
    projects = [link["project"] for link in chain["parts"]]
    for link in chain["parts"]:
        choices, selected = part_choices(entries, link["project"], projects)
        parts.append({**link, "choices": choices, "selected": selected})
    decision = chain["decision"]
    view = {
        "id": problem_id, "name": str(problem.get("name") or problem_id),
        "final": chain["final"], "decision": decision,
        "decision_text": (
            ml_quest.decision_text(decision) if decision
            else f"{ml_quest.DECISION_TYPE_NAMES['none']} (最後の段の予測を"
            "そのまま答えにする)"
        ),
        "parts": parts, "source": last_source(request, problem_id),
    }

    return view


def last_source(request: Request, problem_id: str) -> Optional[str]:
    """
    その問題で段をつないで推論した最も新しい結果の, 推論したファイルの
    場所を返す関数

    作り直したモデルで同じデータを推論し直して, 前の結果と見比べるため

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子

    Returns
    ----------
    source: Optional[str]
        結果の source_path (段をつないだ結果が無い, 場所が残っていない,
        ファイルが無くなった, 保存先を読めない, のどれかなら None)
    """
    # 読めない結果は飛ばし, 読めない保存先は既定を空にする
    store = get_store(request)
    try:
        for result_id in store.result_ids():
            try:
                meta = read_meta(store.results_dir / result_id)
            except (OSError, ValueError, yaml.YAMLError):
                continue
            chain = meta.get("chain")
            if not isinstance(chain, dict) or (
                chain.get("problem_id") != problem_id
            ):
                continue
            text = meta.get("source_path")
            found = isinstance(text, str) and Path(text).is_file()
            return str(text) if found else None
    except OSError as error:
        LOGGER.warning("結果の保存先を読めません", exc_info=error)

    return None


def step_names(spec: dict[str, Any]) -> set[str]:
    """
    レシピの手順をかける列の名前を返す関数

    Parameters
    ----------
    spec: dict[str, Any]
        手順

    Returns
    ----------
    names: set[str]
        当てはめた列か, 手順に書いた列 (書いていなければ空)
    """
    found = spec.get("state", {}).get("columns") or spec.get("columns")
    names = {str(name) for name in (
        [found] if isinstance(found, str) else found or []
    )}
    if isinstance(spec.get("column"), str):
        names.add(spec["column"])

    return names


def thinning_columns(spec: dict[str, Any], targets: list[str]) -> set[str]:
    """
    値によって, 後ろの手順が読む過去の行を減らす目的変数を返す関数

    全ての列を見る手順 (列を書いていないもの) は数えない. 残る行が変わる
    のは, 目的変数だけが違う行か, 目的変数が空の行のある表だけで, 数えると
    正解の無い表をほとんど断ってしまうため

    Parameters
    ----------
    spec: dict[str, Any]
        手順
    targets: list[str]
        目的変数の列 (データセットの説明の順)

    Returns
    ----------
    names: set[str]
        目的変数の列 (行を減らさない手順なら空)
    """
    # 目的変数が空の行も予測はするが, 1 つ目でない目的変数が空の行は, ほかの
    # 行にとっての過去の行に数えない (ML-EDA の Dataset.history_truths と同じ
    # 決まり)
    op = spec.get("op")
    blank = op == "drop_missing" or (
        op == "filter_rows" and spec.get("compare") == "notna"
    )
    names: set[str] = set()
    if blank:
        names = step_names(spec) & set(targets[1:])
    elif op in ("filter_rows", "drop_duplicates"):
        names = step_names(spec) & set(targets)

    return names


def step_columns(
    spec: dict[str, Any], targets: list[str], lagged: bool
) -> set[str]:
    """
    レシピの手順が推論のときに読む列を返す関数

    推論では正解の分からない行を予測するので, 目的変数だけを書き換える手順
    (番号, 対数, 標準化, 条件など) は目的変数が無ければ飛ばす (ML-EDA の
    Dataset.transform と同じ決まり)

    Parameters
    ----------
    spec: dict[str, Any]
        手順 (drop_columns 以外)
    targets: list[str]
        目的変数の列 (正解の列が複数なら全て. データセットの説明の順)
    lagged: bool
        後ろに過去の値の列を作る手順 (lag) があるか

    Returns
    ----------
    read: set[str]
        読む列 (目的変数は, 無いと推論できないか, 予測が変わるときだけ)
    """
    # 重複を除く手順は, 後ろの lag が読む行を学習のときとそろえるときだけ
    # かける. lag が無ければ, どの行も自分の値で予測する
    op = spec.get("op")
    if op == "drop_duplicates" and not lagged:
        return set()
    changed = step_names(spec)
    by = spec.get("by") or []
    keys = {str(name) for name in ([by] if isinstance(by, str) else by)}
    if isinstance(spec.get("time"), str):
        keys.add(spec["time"])

    # 過去の値の列は, 目的変数の値から作る. 重複を目的変数とほかの列で比べる
    # 手順は, 目的変数が無いと違う行を重複とみなし, 上にある行の予測を写す
    if op == "lag" or (op == "drop_duplicates" and changed - set(targets)):
        read = changed | keys
    else:
        skipped = targets if op in OPTIONAL_STEPS else targets[:1]
        read = (changed - set(skipped)) | keys

    return read


def needed_columns(bundle: ml_inference.Bundle) -> Optional[list[str]]:
    """
    推論パッケージの推論に要る入力の列を返す関数

    学習のデータの列から, 学習で削除した列と, 推論のときに読まない目的変数を
    除く

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    needed: Optional[list[str]]
        要る列 (表と時系列でないか, 学習のデータの列が分からなければ None)
    """
    # 学習のデータの元の列 (データセットの説明の source.columns)
    dataset = bundle.dataset
    if dataset is None or dataset.info.get("kind") not in (
        "table", "timeseries"
    ):
        return None
    known = (dataset.info.get("source") or {}).get("columns")
    if not isinstance(known, list):
        return None

    # 何期先までをまとめて当てるデータセットの目的変数は, ずらした後の列.
    # ずらす前の列も正解にしか使わない
    steps = dataset.recipe.get("steps", [])
    targets = target_names(bundle)
    if any(spec.get("op") == "lead" and spec.get("mode") == "range"
           for spec in steps):
        targets.append(str(dataset.recipe.get("target")))

    # 削除した列は, 他の手順が読まなければ使わない. 目的変数の値で行を減らして
    # から過去の値の列を作ると, 目的変数が無いときは減らせずに違う行の値を
    # 使うので, その目的変数も要る (休みの日を除いてから前の営業日の値を
    # 読む場合など)
    dropped: set[str] = set()
    read: set[str] = set()
    thinned: set[str] = set()
    for place, spec in enumerate(steps):
        if spec.get("op") == "drop_columns":
            dropped |= step_names(spec)
            continue
        lagged = any(item.get("op") == "lag" for item in steps[place + 1:])
        read |= step_columns(spec, targets, lagged)
        if spec.get("op") == "lag":
            read |= thinned
        thinned |= thinning_columns(spec, targets)
    needed = [
        str(name) for name in known
        if str(name) not in dropped - read
        and (str(name) not in targets or str(name) in read)
    ]

    return needed


def target_names(bundle: ml_inference.Bundle) -> list[str]:
    """
    推論パッケージの目的変数と, まとめて予測する列を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    names: list[str]
        目的変数の列 (正解の列が複数なら全て)
    """
    # データセットの説明の targets (無ければ target だけ)
    info = bundle.dataset.info if bundle.dataset is not None else {}
    targets = info.get("targets")
    names = [str(name) for name in targets] if isinstance(
        targets, list
    ) and targets else (
        [str(info["target"])] if info.get("target") is not None else []
    )

    return names


def output_column(bundle: ml_inference.Bundle, output: str) -> Optional[str]:
    """
    段の出力の列が, 推論パッケージの予測の表のどの列に出るかを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        前の段の推論パッケージ
    output: str
        段の出力の列

    Returns
    ----------
    column: Optional[str]
        予測の表の列 (正解の列が複数なら prediction:<列>, 1 つなら
        prediction. 推論パッケージが予測しない列なら None)
    """
    # 正解の列が複数の推論パッケージは列ごとの予測 (ML-Inference の決まり)
    names = target_names(bundle)
    if output not in names:
        return None
    column = f"prediction:{output}" if len(names) > 1 else "prediction"

    return column


def part_bundles(
    request: Request, chain: dict[str, Any], chosen: dict[str, str]
) -> list[tuple[dict[str, Any], ml_inference.Bundle]]:
    """
    段ごとに選んだ推論パッケージを読む関数

    Parameters
    ----------
    request: Request
        リクエスト
    chain: dict[str, Any]
        ML-Quest の chain_of
    chosen: dict[str, str]
        段の名前から推論パッケージの id

    Returns
    ----------
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]]
        段の順の (推論パッケージの登録, パッケージ)

    Raises
    ----------
    HTTPException
        選んでいない段, 登録に無い推論パッケージ, 読めないパッケージ, 列の予測でない最後
        の段の推論パッケージは 400
    """
    # 段の順に, 選んだ推論パッケージを読む
    store = get_store(request)
    bundles = []
    for position, link in enumerate(chain["parts"]):
        name = link["id"]
        title = part_title(position, name)
        bundle_id = chosen.get(name)
        if not bundle_id:
            raise HTTPException(
                400, f"{title}の推論パッケージを選んでください。"
            )
        entry = store.find(bundle_id)
        if entry is None:
            raise HTTPException(
                400,
                f"{title}の推論パッケージ {bundle_id} が見つかりません。"
            )
        try:
            bundle = worded(open_bundle(str(entry["path"])))
        except Exception as error:
            raise mark_user_code(HTTPException(
                400, f"{title}の推論パッケージを読めません: {inner(error)}。"
            )) from error
        if not column_bundle(bundle):
            raise HTTPException(
                400, f"{title}には、表の列を予測する推論パッケージを"
                "選んでください。"
            )
        bundles.append((entry, bundle))

    return bundles


def check_links(
    chain: dict[str, Any],
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]],
    frames: list[pd.DataFrame]
) -> None:
    """
    段ごとに入力の列がそろうかと, つなぎの出力を前の段が予測するかを
    確かめる関数

    Parameters
    ----------
    chain: dict[str, Any]
        ML-Quest の chain_of
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]]
        段の順の (推論パッケージの登録, パッケージ)
    frames: list[pd.DataFrame]
        段ごとの読み方で読んだユーザーのファイル

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        足りない列がある場合と, 前の段がつなぎの出力を予測しない場合は
        400 (段の名前と列の名前を添える)
    """
    # 前の段の推論パッケージが出力を予測するか
    index = {link["id"]: i for i, link in enumerate(chain["parts"])}
    for link, (_, bundle), frame in zip(
        chain["parts"], bundles, frames, strict=True
    ):
        for item in link["inputs"]:
            before = bundles[index[item["part"]]][1]
            if output_column(before, item["output"]) is None:
                raise HTTPException(
                    400, f"{part_title(index[item['part']], item['part'])}の"
                    f"推論パッケージは {item['output']} を予測しません。"
                    f"{part_title(index[link['id']], link['id'])}の入力にする"
                    "列です。"
                )

        # この段の入力 (ユーザーの列と, つなぎの列)
        needed = needed_columns(bundle)
        if needed is None:
            continue
        given = {str(c) for c in frame.columns} | {
            item["column"] for item in link["inputs"]
        }
        missing = [name for name in needed if name not in given]
        if missing:
            raise HTTPException(
                400, f"{part_title(index[link['id']], link['id'])}の入力の列 "
                f"{'、'.join(missing)} "
                "がありません。推論するファイルにも、前の段からのつなぎにも"
                "ありません。"
            )


def part_input(
    frame: pd.DataFrame, link: dict[str, Any],
    done: dict[str, tuple[ml_inference.Bundle, pd.DataFrame]],
    given: dict[str, tuple[ml_inference.Bundle, pd.DataFrame]],
    after: ml_inference.Bundle
) -> tuple[pd.DataFrame, pd.DataFrame, list[Optional[str]]]:
    """
    段に渡す表を作る関数 (つなぎの列を前の段の予測で置き換える)

    Parameters
    ----------
    frame: pd.DataFrame
        ユーザーのファイルの表
    link: dict[str, Any]
        段のつなぎ (chain_of の parts の 1 つ)
    done: dict[str, tuple[ml_inference.Bundle, pd.DataFrame]]
        推論した段の名前から, 推論パッケージと, 結果に出す予測の表
    given: dict[str, tuple[ml_inference.Bundle, pd.DataFrame]]
        done と同じ段の, 後ろの段に渡す予測の表 (予測しないことにした行にも
        答えがある)
    after: ml_inference.Bundle
        この段の推論パッケージ

    Returns
    ----------
    found: tuple[pd.DataFrame, pd.DataFrame, list[Optional[str]]]
        段に渡す表 (行の並びはユーザーのファイルと同じ) と, つなぎの列ごとの前の
        段の答え (結果の表に出すもの) と, 行ごとの, この段で予測しない理由
        (予測する行は None)

    Raises
    ----------
    HTTPException
        前の段の予測を, この段が学習した書き方と型にできない場合は 400
    """
    # ユーザーの列のうち, つなぎの列だけを前の段の予測に (行は同じ位置)
    table = frame.copy().reset_index(drop=True)
    linked: dict[str, Passed] = {}
    # (done は段の順に推論した段なので, この段はその次)
    order = list(done)
    for item in link["inputs"]:
        bundle, predicted = given[item["part"]]
        column = str(output_column(bundle, item["output"]))
        answers = predicted[column]
        try:
            values = linked_values(
                bundle, after, answers, Link(
                    part_title(order.index(item["part"]), item["part"]),
                    part_title(len(order), link["id"]),
                    str(item["output"]), str(item["column"])
                ), answers.notna() & done[item["part"]][1][column].isna()
            )
        except LinkError as error:
            raise HTTPException(400, str(error)) from error
        table[item["column"]] = values.values.to_numpy()
        linked[str(item["column"])] = values

    # (過去の値に入る行は, つなぎの列を全て埋めた表で調べる)
    unseen: list[Optional[str]] = [None] * len(table)
    for passed in linked.values():
        unseen = [one or other for one, other in zip(
            unseen, passed.reasons, strict=True
        )]
    for name, passed in linked.items():
        past = uses_past(after, table, name, passed)
        unseen = [one or other
                  for one, other in zip(unseen, past, strict=True)]
    shown = pd.DataFrame({
        name: passed.answers.to_numpy() for name, passed in linked.items()
    })

    return table, shown, unseen


def skipped_before(
    link: dict[str, Any],
    done: dict[str, tuple[ml_inference.Bundle, pd.DataFrame]], rows: int
) -> list[Optional[str]]:
    """
    前の段で予測できなかった行の理由を返す関数

    Parameters
    ----------
    link: dict[str, Any]
        段のつなぎ
    done: dict[str, tuple[ml_inference.Bundle, pd.DataFrame]]
        推論した段の名前から, 推論パッケージと予測の表
    rows: int
        行の数

    Returns
    ----------
    reasons: list[Optional[str]]
        行ごとに, 前の段で予測できなかった理由 (段の呼び方と, その段の理由.
        予測できた行は None)
    """
    # つなぎの元の段の順に, 最初に予測できなかった段
    reasons: list[Optional[str]] = [None] * rows
    # (段は「1 段目「天気」」の形で呼ぶ. done は段の順に推論した段)
    order = list(done)
    for name in dict.fromkeys(item["part"] for item in link["inputs"]):
        table = done[name][1]
        status = table["status"].to_numpy()
        before = table["reason"].to_numpy()
        for row in range(rows):
            if reasons[row] is not None or status[row] == "ok":
                continue
            text = (
                f"{part_title(order.index(name), name)}で予測できなかった"
                "行です。"
            )
            if isinstance(before[row], str) and before[row].strip():
                text += f"その段の理由: {before[row].strip()}"
            reasons[row] = text

    return reasons


def mark_skipped(
    frame: pd.DataFrame, reasons: list[Optional[str]], given: list[str]
) -> pd.DataFrame:
    """
    前の段の予測を渡せない行を, 予測しなかった行にして理由を書く関数

    Parameters
    ----------
    frame: pd.DataFrame
        段の予測の表
    reasons: list[Optional[str]]
        行ごとの, 予測しない理由 (予測する行は None)
    given: list[str]
        段に渡した表の列 (これ以外の列は推論が足した列)

    Returns
    ----------
    marked: pd.DataFrame
        書き換えた表
    """
    # 推論が足した列 (予測, 確信度, クラスごとの確率, 判断など) は空に,
    # 理由は渡した理由に (予測の時点 target_time は残す)
    marked = frame.copy()
    rows = np.array([reason is not None for reason in reasons])
    if not rows.any():
        return marked
    kept = {*given, "status", "reason", "target_time"}
    for column in marked.columns:
        if column in kept or str(column).endswith(" (入力)"):
            continue
        # (整数と真偽値の列は空を持てないので, 空を持てる型に)
        if pd.api.types.is_integer_dtype(marked[column]):
            marked[column] = marked[column].astype("float64")
        elif pd.api.types.is_bool_dtype(marked[column]):
            marked[column] = marked[column].astype(object)
        marked.loc[rows, column] = np.nan
    marked.loc[rows, "status"] = "skipped"
    marked.loc[rows, "reason"] = [
        reason for reason in reasons if reason is not None
    ]
    if "decision" in marked.columns:
        marked.loc[rows, "decision"] = "予測なし"

    return marked


def final_rules(
    problem: dict[str, Any], chain: dict[str, Any],
    bundle: ml_inference.Bundle
) -> dict[str, Any]:
    """
    最後の段の結論の決め方 (推論パッケージの既定値に問題の値を重ねたもの) を返す
    関数

    Parameters
    ----------
    problem: dict[str, Any]
        段に分けた問題の設定
    chain: dict[str, Any]
        ML-Quest の chain_of
    bundle: ml_inference.Bundle
        最後の段の推論パッケージ

    Returns
    ----------
    rules: dict[str, Any]
        結論の決め方
    """
    # 問題の受け渡しの結論の決め方を推論パッケージの既定値に重ねる
    stages = ml_quest.handoff(problem, part=chain["final"])
    rules = {
        **(bundle.info.get("conclusion") or {}),
        **(stages["inference"].get("conclusion") or {}),
    }

    return rules


def infer_part(
    bundle: ml_inference.Bundle, table: pd.DataFrame,
    rules: Optional[dict[str, Any]]
) -> dict[str, Any]:
    """
    1 つの段を推論する関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        段の推論パッケージ
    table: pd.DataFrame
        段に渡す表
    rules: Optional[dict[str, Any]]
        最後の段の結論の決め方 (途中の段は None)

    Returns
    ----------
    result: dict[str, Any]
        ML-Inference の infer の結果
    """
    # 途中の段と意思決定しない問題は空の辞書 (省くと推論パッケージの既定値.
    # 意思決定は保存した後に決める)
    result: dict[str, Any] = ml_inference.infer(
        bundle, table, rules=spoken(bundle, rules), decision={}
    )

    return result


@router.post("/chains/{problem_id}/predict", status_code=201)
def predict_chain(
    request: Request, problem_id: str, body: ChainPredict
) -> dict[str, Any]:
    """
    段の順に推論し, 最後の段の結果を保存する関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    body: ChainPredict
        段ごとの推論パッケージの id, 推論するファイルの場所, 重ねる設定

    Returns
    ----------
    view: dict[str, Any]
        保存した結果のまとめ (POST /api/bundles/{id}/predict と同じ形)

    Raises
    ----------
    HTTPException
        ファイルが無い場合, 段の推論パッケージを選んでいない場合, 列が足りない場合,
        推論できない場合は 400
    """
    # 問題と段ごとの推論パッケージと, ユーザーのファイル (1 段目のパッケージの読み方)
    problem, chain = chain_problem(request, problem_id)
    if not body.source:
        raise HTTPException(400, "推論するファイルを選んでください。")
    source = Path(body.source).expanduser().resolve()
    if not source.is_file():
        raise HTTPException(400, f"{source} がありません。")
    bundles = part_bundles(request, chain, body.bundles)
    frames = []
    for position, (link, (_, bundle)) in enumerate(
        zip(chain["parts"], bundles, strict=True)
    ):
        title = part_title(position, link["id"])
        # 段ごとに, その段の推論パッケージの学習のときの読み方で読む
        try:
            frames.append(read_input(bundle, source, body.options))
        except ValueError as error:
            reason = str(error)
            if readable_bundle(bundle):
                reason = screen_hint(reason)
            else:
                # 画面には読み方の欄があるが, この段の推論パッケージは欄の
                # 設定を使えないので, 欄への案内の代わりにそう伝える
                reason = without_reading_hint(
                    reason,
                    f"{title}の推論パッケージは、読み方の欄の"
                    "設定を使えません。学習のときと同じ形のファイルを"
                    "選んでください。"
                )
            raise HTTPException(
                400, f"{title}でファイルを読めません: {inner(reason)}。"
            ) from error
    if len({len(frame) for frame in frames}) > 1:
        raise HTTPException(
            400, "段ごとの読み方でファイルを読むと行の数が違います。"
            "各段の推論パッケージで、ファイルの読み込みの設定を確認してください。"
        )
    check_links(chain, bundles, frames)
    # 手元の値で出せる一番先の答えまで出すため, 全ての段のファイルに同じ
    # 先の行を足す (足した行の入力は推論の後に空に戻す)
    rows = len(frames[0])
    parts = [
        (bundle, [str(item["column"]) for item in link["inputs"]])
        for link, (_, bundle) in zip(chain["parts"], bundles, strict=True)
    ]
    lag, base = newest_basis(parts)
    if lag and base is not None:
        # (どれかの段が lag で読む元の列が最後の行で空なら, 足さない)
        columns = lag_columns(parts, lag)
        longer = [ml_inference.future_rows(base, frame, lag, columns=columns)
                  for frame in frames]
        if len({len(frame) for frame in longer}) == 1:
            frames = longer
    keys = ml_inference.time_keys(base) if base is not None else []
    try:
        rules = final_rules(problem, chain, bundles[-1][1])
    except SHAPE_ERRORS as error:
        raise HTTPException(
            400, f"最後の段の結論の決め方を読めません: {inner(error)}。"
        ) from error

    # 1 段目から順に推論 (前の段で予測できなかった行と, 学習していない種類を
    # 渡すことになる行は, 後ろの段でも予測しない). 学習していない種類の行は,
    # 結果の表では空にするが, 後ろの段には答えを渡す. 空にすると, 過去の値を
    # 使うほかの行の答えが変わる
    done: dict[str, tuple[ml_inference.Bundle, pd.DataFrame]] = {}
    given: dict[str, tuple[ml_inference.Bundle, pd.DataFrame]] = {}
    results: list[dict[str, Any]] = []
    with PREDICT_LOCK:
        for position, (link, (entry, bundle), frame) in enumerate(zip(
            chain["parts"], bundles, frames, strict=True
        )):
            table, linked, unseen = part_input(
                frame, link, done, given, bundle
            )
            wanted = rules if link["final"] else None
            try:
                bundle, result, unread = answered(
                    bundle, partial(infer_part, table=table, rules=wanted)
                )
            except Exception as error:
                failed = user_code_error(error)
                raise mark_user_code(HTTPException(
                    failed.status_code,
                    f"{part_title(position, link['id'])}で推論できません: "
                    f"{inner(failed.detail)}。"
                )) from error
            answer = result["frame"].assign(**{
                str(name): linked[name].to_numpy() for name in linked
                if name in result["frame"].columns
            })
            skipped = skipped_before(link, done, len(table))
            result["frame"], passing = (
                ml_inference.blank_future(
                    mark_skipped(
                        answer, reasons, [str(c) for c in table.columns]
                    ),
                    rows, [str(c) for c in frame.columns],
                    [*keys, *(item["column"] for item in link["inputs"])]
                ) for reasons in (
                    [one or other
                     for one, other in zip(skipped, unseen, strict=True)],
                    skipped_before(link, given, len(table)),
                )
            )
            remember_warnings(str(entry["path"]), bundle)
            bundles[position] = (entry, bundle)
            done[link["id"]] = (bundle, result["frame"])
            given[link["id"]] = (bundle, passing)
            results.append(result)
        warned = list(bundles[-1][1].cache.get("pretrained_warnings") or [])

    # 最後の段の結果に, 段ごとの記録と, どの段でも使わなかった列のうち
    # 学習のデータにも無かった列を残す
    final = results[-1]
    final["unused_columns"] = unknown_columns(
        unused_everywhere(results), [bundle for _, bundle in bundles]
    )
    final["unused_checked"] = True
    meta = chain_meta(
        problem_id, problem, chain, bundles, results, get_store(request)
    )
    rule = chain_rule(chain, bundles, results)
    rule = with_lag(rule, lag, base, len(frames[0]) - rows)
    view = save_result(
        request, str(bundles[-1][0]["id"]), bundles[-1][1], final,
        described=str(source), source=source, forecast=False,
        options=body.options,
        ranked={}, ranking=None, ids=None, warned=warned,
        extra={
            "chain": meta, "ahead": rule,
            "licenses": bundle_licenses(bundle for _, bundle in bundles),
            "problem_terms": final_terms(problem, chain),
            "problem_info": problem_info(problem, problem_id),
            # 結論の型は問題の全体で決める (段のコピーでなく)
            "conclusion_scope": conclusion_scope(problem),
        },
        unread=unread,
    )
    # 途中の段の表と, 前の段で予測できなかった行を除いた意思決定 (失敗した
    # 結果は, 半端なまま残さずに削除)
    # (書いている間は, 判定のコピーの書き直しから外す. 失敗して消す
    # 結果に書き直しを書き込まないため)
    place = find_result(request, view["id"])
    with writing(place):
        try:
            (place / CHAIN_DIR).mkdir(exist_ok=True)
            for index, result in enumerate(results[:-1]):
                result["frame"].to_csv(
                    place / CHAIN_DIR / f"{index}.csv", index=False,
                    encoding="utf-8"
                )
            if chain["decision"]:
                with RESULT_LOCK:
                    decide_into(
                        place, read_meta(place), bundles[-1][1],
                        spoken(bundles[-1][1], chain["decision"]),
                        get_store(request),
                    )
        except Exception as error:
            shutil.rmtree(place, ignore_errors=True)
            raise user_error(error) from error
    view = result_view(view["id"], place, store=get_store(request))

    return view


def chain_rule(
    chain: dict[str, Any],
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]],
    results: list[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    最初に何期先を当てる段から, 答え合わせのずらし方を返す関数

    時刻でずらすときは, その段の答えの時刻 (target_time) を最後の段の
    予測の表に書く (最後の段の表だけで, 出し直しのたびに数え直すため)

    Parameters
    ----------
    chain: dict[str, Any]
        ML-Quest の chain_of
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]]
        段の順の (推論パッケージの登録, パッケージ)
    results: list[dict[str, Any]]
        段ごとの infer の結果 (最後の段の frame に target_time を足す)

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        ずらし方 (何期先を当てる段が無いか, 合わせられなければ None)
    """
    # 最後の段より前で, 最初に何期先を当てる段 (後ろの段も何期先を当てる
    # なら, 答えは合わせた期数の先になり, 日付が決まらないので合わせない)
    aheads = [index for index, result in enumerate(results)
              if result.get("horizon")]
    if len(aheads) > 1:
        return None
    for link, (_, bundle), result in zip(
        chain["parts"][:-1], bundles[:-1], results[:-1], strict=False
    ):
        if not result.get("horizon"):
            continue
        rule = ahead_rule(bundle, str(link["id"]))
        if rule is None:
            return None
        final = results[-1]["frame"]
        if rule["time"] and TARGET_TIME not in final.columns:
            times = result["frame"].get(TARGET_TIME)
            if times is None or len(times) != len(final):
                return None
            final[TARGET_TIME] = times.to_numpy()
        return rule

    return None


def final_terms(
    problem: dict[str, Any], chain: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    段に分けた問題の, 最終の答えを決める段の言葉を返す関数

    Parameters
    ----------
    problem: dict[str, Any]
        段に分けた問題の設定
    chain: dict[str, Any]
        ML-Quest の chain_of

    Returns
    ----------
    terms: Optional[dict[str, Any]]
        action, unit, negative (答えていなければ, 読めなければ None.
        言葉が無くても推論は通す)
    """
    try:
        terms = terms_of(ml_quest.part_problem(problem, chain["final"]))
    except SHAPE_ERRORS:
        return None

    return terms


def unused_everywhere(results: list[dict[str, Any]]) -> Optional[list[str]]:
    """
    どの段でも推論に使わなかった列を返す関数

    Parameters
    ----------
    results: list[dict[str, Any]]
        段ごとの infer の結果

    Returns
    ----------
    unused: Optional[list[str]]
        全ての段で使わなかった列 (どれかの段で分からなければ None)
    """
    # 段ごとの使わなかった列の共通の部分 (最後の段の並び)
    lists: list[list[str]] = []
    for result in results:
        item = result.get("unused_columns")
        if not isinstance(item, list):
            return None
        lists.append([str(name) for name in item])
    unused = [name for name in lists[-1]
              if all(name in item for item in lists[:-1])]

    return unused


def chain_meta(
    problem_id: str, problem: dict[str, Any], chain: dict[str, Any],
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]],
    results: list[dict[str, Any]], store: Optional[Store] = None
) -> dict[str, Any]:
    """
    段をつないだ結果に残す記録を作る関数

    Parameters
    ----------
    problem_id: str
        問題の識別子
    problem: dict[str, Any]
        段に分けた問題の設定
    chain: dict[str, Any]
        ML-Quest の chain_of
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]]
        段の順の (推論パッケージの登録, パッケージ)
    results: list[dict[str, Any]]
        段ごとの infer の結果
    store: Optional[Store] = None
        登録の保存場所 (元の実験をたどる. 省くと推論パッケージの場所だけでたどる)

    Returns
    ----------
    meta: dict[str, Any]
        problem_id, problem (名前), final, parts (段ごとの id, index,
        bundle_id, bundle (名前), outputs, inputs, horizon, experiment
        (元の実験の出力先からの場所), columns (モデルが使う入力の列),
        copied_rows (重複とみなして, 重複する行の予測を入れた行の数. 無けれ
        ば None), trained (学習したときの目的変数, 読み方, 学習のデータ))
    """
    # 段ごとの推論パッケージと何期先 (元の実験, 使った列, 学習のときの記録は, 後でパッケージを消しても
    # 何で推論したかが分かるように残す)
    parts = []
    for link, (entry, bundle), result in zip(
        chain["parts"], bundles, results, strict=True
    ):
        horizon = result.get("horizon")
        parts.append({
            "id": link["id"], "index": link["index"],
            "bundle_id": str(entry["id"]),
            "bundle": str(entry.get("name") or entry["id"]),
            "outputs": list(link["outputs"]),
            "inputs": [dict(item) for item in link["inputs"]],
            "horizon": int(horizon) if horizon else None,
            "experiment": part_experiment(
                str(entry["id"]), str(entry.get("path") or ""), store
            ),
            "columns": needed_columns(bundle),
            "copied_rows": result.get("copied_rows"),
            "trained": trained_of(
                bundle.dataset.info if bundle.dataset is not None else None
            ),
        })
    meta = {
        "problem_id": problem_id,
        "problem": str(problem.get("name") or problem_id),
        "final": chain["final"], "parts": parts,
    }

    return meta


def read_table(path: Path) -> pd.DataFrame:
    """
    途中の段の予測の表を読む関数 (値は文字のまま)

    Parameters
    ----------
    path: Path
        予測の表の CSV

    Returns
    ----------
    frame: pd.DataFrame
        予測の表
    """
    # 型を当てずに文字で読む (画面に出すだけのため)
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str,
                        keep_default_na=False)

    return frame


def action_text(
    value: str, kind: Optional[str],
    terms: Optional[dict[str, Any]] = None
) -> Optional[str]:
    """
    意思決定の行動の列の値を, 最終の答えの文字にする関数

    Parameters
    ----------
    value: str
        予測の表の action の値 (文字で読んだもの)
    kind: Optional[str]
        意思決定の型 (quantity は足す量, triage は回すか, 他は選ぶか)
    terms: Optional[dict[str, Any]] = None
        問題の言葉 (verb, negative). 助詞を除いた行動の言い方とその否定があれば, 選ぶか
        回すかの答えをその言い方にする (量を足す型は変えない)

    Returns
    ----------
    text: Optional[str]
        「選ぶ」「選ばない」「回す」「回さない」「<量> 足す」「足さない」
        (問題の言葉があれば, 選ぶか回すかは行動の言い方と, その否定).
        空なら None
    """
    value = value.strip()
    if not value or value.lower() == "nan":
        return None
    if kind == "quantity":
        try:
            amount = float(value)
        except ValueError:
            return None
        if amount <= 0:
            return "足さない"
        shown = int(amount) if amount.is_integer() else amount
        return f"{shown} 足す"

    # 行動の言い方とその否定の両方があるときだけ, 問題の言葉にする (否定を
    # 作れなければ, 表の中で言葉がそろうよう全て今の言葉のまま)
    verb = (terms or {}).get("verb")
    negative = (terms or {}).get("negative")
    if verb and negative:
        text: str = verb if value == "True" else negative
        return text

    # 振り分ける型は結論の文 (n 件のうち m 件を回す) と同じ動詞
    if kind == "triage":
        return "回す" if value == "True" else "回さない"

    return "選ぶ" if value == "True" else "選ばない"


def actual_text(value: Any) -> Optional[str]:
    """
    答え合わせの実際の値を, 一覧に出す文字にする関数

    Parameters
    ----------
    value: Any
        予測の表の actual の値

    Returns
    ----------
    text: Optional[str]
        文字 (空か欠損なら None. 「nan」の文字を出さないため)
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    text = str(value).strip()
    if text.lower() in ("", "nan", "none", "<na>", "nat"):
        return None

    return text


def answers_of(
    place: Path, meta: dict[str, Any]
) -> list[dict[str, Any]]:
    """
    最後の段の予測の表から, 行ごとの最終の答えを作る関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    answers: list[dict[str, Any]]
        行ごとの row, time (何期先を当てる段の target_time. 無ければ
        None), answer (意思決定があれば行動, 無ければ判断か予測.
        予測しなかった行は None), prediction (意思決定があれば判断か
        予測, 無ければ None), status, reason, chance (振り分ける型の
        分類の行動が必要な確率. 他は None), actual と outcome (答え合わせ
        の実際の値と突き合わせ. 答え合わせができなければ None) (多ければ
        新しい行から MAX_ANSWERS 行)
    """
    # 何期先を当てる段の, 先頭の段の target_time
    final = read_table(place / "predictions.csv")
    times: Optional[pd.Series] = None
    for part in meta["chain"]["parts"][:-1]:
        path = place / CHAIN_DIR / f"{part['index']}.csv"
        if part.get("horizon") and path.is_file():
            table = read_table(path)
            if "target_time" in table.columns:
                times = table["target_time"]
                break
    if times is None and "target_time" in final.columns:
        times = final["target_time"]

    # 意思決定があれば行動を答えにし, 予測を並べる (結論の「n 件のうち
    # m 件を選ぶ」(振り分けは「回す」) と表の答えをそろえる. 決め直した
    # 後も今の表から作る)
    decision = meta.get("decision")
    kind = (
        str((decision.get("decision") or {}).get("type"))
        if isinstance(decision, dict) else None
    )
    decided = bool(decision) and "action" in final.columns
    terms = meta.get("problem_terms")

    # 振り分ける型の分類は, 予測のクラスの代わりに行動が必要な確率を
    # 並べる (確率が 0.5 より低くても行動するので, クラスと食い違って
    # 読めるため). 答え合わせができれば, 実際の値と突き合わせも並べる
    triage = triage_terms(meta) if decided else None
    chances = (
        pd.to_numeric(final[f"p:{triage['positive']}"], errors="coerce")
        if triage is not None and f"p:{triage['positive']}" in final.columns
        else None
    )
    marks = row_outcomes(final, meta)

    # 予測は結論の判断 (保留やしきい値で決めたクラス) があれば判断, 空なら予測
    answers = []
    for row in range(max(0, len(final) - MAX_ANSWERS), len(final)):
        status = str(final["status"].iloc[row])
        value = str(final["decision"].iloc[row]) if (
            "decision" in final.columns
        ) else ""
        if not value.strip():
            value = str(final["prediction"].iloc[row])
        predicted = str(value) if status == "ok" and str(value) else None
        answer = predicted
        if decided and predicted is not None:
            answer = action_text(
                str(final["action"].iloc[row]), kind, terms
            ) or "決めていない"
        answers.append({
            "row": row,
            "time": (str(times.iloc[row]) or None) if times is not None
            and row < len(times) else None,
            "answer": answer,
            "prediction": predicted if decided else None,
            "status": status,
            "reason": str(final["reason"].iloc[row]) or None,
            "chance": (
                float(chances.iloc[row]) if chances is not None
                and predicted is not None
                and not pd.isna(chances.iloc[row]) else None
            ),
            "actual": (
                actual_text(final[ACTUAL].iloc[row])
                if marks is not None and ACTUAL in final.columns else None
            ),
            "outcome": marks.iloc[row] if marks is not None else None,
        })

    return answers


@router.get("/results/{result_id}/chain")
def get_result_chain(request: Request, result_id: str) -> dict[str, Any]:
    """
    段をつないだ結果の最終の答えと, 途中の段の予測の表を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id

    Returns
    ----------
    view: dict[str, Any]
        answers (行ごとの最終の答え), parts (途中の段ごとの id, bundle,
        columns, rows (先頭の CHAIN_ROWS 行), total)

    Raises
    ----------
    HTTPException
        段をつないだ結果でなければ 400
    """
    # 結果の記録と表
    place = find_result(request, result_id)
    meta = read_meta(place)
    if not meta.get("chain"):
        raise HTTPException(400, "段をつないだ結果ではありません。")
    parts = []
    for part in meta["chain"]["parts"][:-1]:
        path = place / CHAIN_DIR / f"{part['index']}.csv"
        if not path.is_file():
            continue
        table = read_table(path)
        parts.append({
            "id": part["id"], "bundle": part["bundle"],
            "columns": [str(c) for c in table.columns],
            "rows": table.head(CHAIN_ROWS).to_dict(orient="records"),
            "total": len(table),
        })
    view = {"answers": answers_of(place, meta), "parts": parts}

    return view

