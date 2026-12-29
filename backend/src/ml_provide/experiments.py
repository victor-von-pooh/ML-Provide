import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import ml_inference
import ml_quest
import yaml
from fastapi import APIRouter, Request
from ml_inference.formula_bundles import LIST_FILE
from ml_quest.verdict import UNREADABLE, unknown
from ml_quest.verdict_files import read_verdict

from ml_provide.api import get_store
from ml_provide.one_request import real_place
from ml_provide.policies import SPEC_FILE, read_policies
from ml_provide.problem_files import OUTPUTS, load_problem
from ml_provide.result_verdicts import place_verdict
from ml_provide.value_units import learned_scale

router = APIRouter()

LOGGER = logging.getLogger(__name__)

# 問題の設定のファイルを読めないときの例外
READ_ERRORS = (OSError, ValueError, TypeError, AttributeError,
               yaml.YAMLError)


# 出力先から推論パッケージまでのディレクトリの数の上限 (<名前>/<日付>/<時刻>/
# inference が 4. 少し深い置き方も拾う)
RUN_DEPTH = 5

# 一覧に出す実験の数の上限 (大きなディレクトリで止まらないように)
MAX_EXPERIMENTS = 500

# 学習の実験の中の推論パッケージのディレクトリと, パッケージを見分けるファイルの名前
# (骨組みの学習のスクリプト. 推論パッケージと方策パッケージ)
BUNDLE_DIR = "inference"
BUNDLE_FILE = "inference.yaml"
POLICY_DIR = "policy"
POLICY_FILE = SPEC_FILE


def label(problem: dict[str, Any], fallback: str) -> str:
    """
    問題の設定の名前を返す関数 (無ければ識別子)

    Parameters
    ----------
    problem: dict[str, Any]
        読んだ問題の設定
    fallback: str
        名前が無いときの識別子

    Returns
    ----------
    name: str
        名前
    """
    name = problem.get("name")

    return name if isinstance(name, str) and name.strip() else fallback


def project_places(problem: dict[str, Any]) -> list[Optional[str]]:
    """
    問題の設定が記録した学習のプロジェクトの場所を返す関数

    段に分けた問題は段ごとに記録するので, 段の順に全ての段の場所を返す

    Parameters
    ----------
    problem: dict[str, Any]
        問題の設定 (バージョン 3 に移したもの)

    Returns
    ----------
    places: list[Optional[str]]
        学習のプロジェクトの場所 (記録が無い段は None)
    """
    # 段が 1 つなら今まで通り
    if not ml_quest.is_chained(problem):
        places = [ml_quest.project_of(problem)["path"]]
        return places
    places = [
        ml_quest.project_of(ml_quest.part_problem(problem, index))["path"]
        for index in range(len(problem["ml"]["parts"]))
    ]

    return places


def known_projects(
    problems_dir: Path, problem_id: Optional[str] = None
) -> list[dict[str, Any]]:
    """
    問題の設定の保存場所から, 書き出したプロジェクトの記録を集める関数

    Parameters
    ----------
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所 (problems)
    problem_id: Optional[str] = None
        問題の設定の識別子 (渡せば, その問題の設定だけを読む. 同じ
        プロジェクトを記録した別の問題の設定は problem_ids と problems に
        入らず, 並びはその問題の段の順になる)

    Returns
    ----------
    projects: list[dict[str, Any]]
        path (プロジェクトのディレクトリ), problem (問題の設定の名前),
        problem_path (problem.yaml), problem_ids (そのプロジェクトを記録
        した問題の設定の識別子. 保存場所のディレクトリの名前), problems
        (識別子ごとの名前. 名前が無ければ識別子) の並び (同じ
        プロジェクトは 1 つ)
    """
    # 読めない問題の設定と, 記録の無いものと, 無いディレクトリは飛ばす
    projects: list[dict[str, Any]] = []
    if not problems_dir.is_dir():
        return projects
    seen: dict[str, dict[str, Any]] = {}
    children = (
        sorted(problems_dir.iterdir()) if problem_id is None
        else [problems_dir / problem_id]
    )
    for child in children:
        file = child / "problem.yaml"
        try:
            if not file.is_file():
                continue
            problem = load_problem(file)
            places = project_places(ml_quest.upgrade_problem(problem))
        except (*READ_ERRORS, KeyError):
            continue
        for place in places:
            if not isinstance(place, str) or not Path(place).is_dir():
                continue
            # 同じプロジェクトを記録した別の問題の設定は, 識別子だけの追加
            # (ML-Studio で選んだどちらの問題の設定でも, その実験に絞れる
            # ように)
            if place in seen:
                if child.name in seen[place]["problem_ids"]:
                    continue
                seen[place]["problem_ids"].append(child.name)
                seen[place]["problems"].append(
                    {"id": child.name, "name": label(problem, child.name)}
                )
                continue
            seen[place] = {
                "path": place,
                "problem": label(problem, child.name),
                "problem_path": str(file.resolve()),
                "problem_ids": [child.name],
                "problems": [
                    {"id": child.name, "name": label(problem, child.name)}
                ]
            }
            projects.append(seen[place])

    return projects


def origin_ids(
    entry: dict[str, Any], projects: list[dict[str, Any]]
) -> list[str]:
    """
    推論パッケージの出どころ (登録の場所, コピー元, 作った重みの実験) が, 問題の
    設定に記録したプロジェクトの出力先の下なら, そのプロジェクトを記録
    した問題の設定の識別子を返す関数

    実験の一覧の絞りと同じ規則 (行の problem_ids) で, 推論パッケージの一覧を ML-Studio で
    選んだ問題で絞るため

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    projects: list[dict[str, Any]]
        known_projects の並び

    Returns
    ----------
    ids: list[str]
        問題の設定の識別子 (無ければ空)
    """
    # 実際のパスどうしの比べ (読めない場所は飛ばす)
    ids: list[str] = []
    places: list[Path] = []
    for key in ("path", "copied_from", "made_from"):
        text = entry.get(key)
        if not isinstance(text, str):
            continue
        try:
            places.append(real_place(Path(text).expanduser()))
        except (OSError, RuntimeError, ValueError):
            continue
    for project in projects:
        try:
            root = real_place(Path(project["path"]) / OUTPUTS)
        except (OSError, RuntimeError, ValueError):
            continue
        if any(place.is_relative_to(root) for place in places):
            ids.extend(i for i in project["problem_ids"] if i not in ids)

    return ids


def project_bundles(
    project: Path, limit: int, folder: str = BUNDLE_DIR,
    marker: str = BUNDLE_FILE
) -> list[Path]:
    """
    プロジェクトの実験の出力先から, 推論パッケージを持つ実験を探す関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ
    limit: int
        探す数の上限
    folder: str = BUNDLE_DIR
        実験の中の推論パッケージのディレクトリの名前
    marker: str = BUNDLE_FILE
        推論パッケージを見分けるファイルの名前

    Returns
    ----------
    bundles: list[Path]
        推論パッケージのディレクトリ (marker を持つ folder. 既定は inference.yaml を
        持つ inference). 書いた式で学習した実験は, 値ごとの推論パッケージを
        まとめたディレクトリ (formulas.json を持つ inference)
    """
    # 出力先の下を決まった深さまで, 名前の新しい順 (日付と時刻の
    # ディレクトリ) に. 上限で打ち切っても新しい実験が残るように. リンク
    # はたどらず, リンクの推論パッケージも拾わない
    bundles: list[Path] = []
    markers = (marker, LIST_FILE) if folder == BUNDLE_DIR else (marker,)
    root = project / OUTPUTS
    if not root.is_dir():
        return bundles
    for current, dirs, _ in os.walk(root):
        place = Path(current)
        depth = len(place.relative_to(root).parts)
        bundle = place / folder
        # 推論パッケージと判定した所だけ下りない (実験の名前が folder と同じでも
        # 下りられるように)
        skip = ""
        if folder in dirs and not bundle.is_symlink() and any(
            (bundle / name).is_file() for name in markers
        ):
            bundles.append(bundle)
            skip = folder
            if len(bundles) >= limit:
                break
        dirs[:] = sorted(
            (name for name in dirs
             if name != skip and depth + 1 < RUN_DEPTH),
            reverse=True
        )

    return bundles


def experiment_row(
    bundle: Path, project: dict[str, Any], registered: dict[str, str],
    marker: str = BUNDLE_FILE, key: str = "bundle_id"
) -> dict[str, Any]:
    """
    一覧の 1 行 (実験の推論パッケージ) を作る関数

    Parameters
    ----------
    bundle: Path
        推論パッケージのディレクトリ
    project: dict[str, Any]
        プロジェクトの記録 (known_projects の 1 つ)
    registered: dict[str, str]
        登録した推論パッケージの場所 (とコピー元の場所) から id
    marker: str = BUNDLE_FILE
        推論パッケージを見分けるファイルの名前 (更新の時刻を読む)
    key: str = "bundle_id"
        登録済みの id の項目の名前

    Returns
    ----------
    row: dict[str, Any]
        path, project, problem, problem_ids (プロジェクトを記録した問題
        の設定の識別子), problems (識別子ごとの名前), experiment (出力先からの実験の場所), modified
        (推論パッケージの更新の時刻), key (登録済みならその id)
    """
    # 実験の場所は出力先からの相対 (名前/日付/時刻)
    resolved = real_place(bundle)
    run = bundle.parent.relative_to(Path(project["path"]) / OUTPUTS)
    stamp = (bundle / marker).stat().st_mtime
    row = {
        "path": str(resolved),
        "project": project["path"],
        "problem": project["problem"],
        "problem_ids": list(project["problem_ids"]),
        "problems": [dict(item) for item in project["problems"]],
        "experiment": run.as_posix(),
        "modified": datetime.fromtimestamp(stamp).astimezone().isoformat(),
        key: registered.get(str(resolved)),
    }

    return row


def value_rows(
    bundle: Path, project: dict[str, Any], registered: dict[str, str]
) -> list[dict[str, Any]]:
    """
    書いた式で学習した実験の, 使う値ごとの行を作る関数

    Parameters
    ----------
    bundle: Path
        値ごとの推論パッケージをまとめたディレクトリ
    project: dict[str, Any]
        プロジェクトの記録
    registered: dict[str, str]
        登録した推論パッケージの場所から id

    Returns
    ----------
    rows: list[dict[str, Any]]
        experiment_row に value (値の名前) と reason (推論パッケージを作れ
        なかった理由) を足した行 (設定に書いた順). 作れなかった値の path は
        None
    """
    rows = []
    shared = experiment_row(bundle, project, {}, LIST_FILE)
    for item in ml_inference.read_formula_bundles(bundle):
        place = item["bundle"]
        rows.append({
            **shared, "path": place, "value": item["name"],
            "reason": item["reason"],
            "bundle_id": None if place is None else registered.get(place),
        })

    return rows


def usable_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    実験の一覧のうち, 登録できる行を返す関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        collect_rows の experiments

    Returns
    ----------
    usable: list[dict[str, Any]]
        推論パッケージのある行 (推論パッケージを作れなかった値の行を除く)
    """
    usable = [row for row in rows if row["path"] is not None]

    return usable


def run_of(row: dict[str, Any]) -> Path:
    """
    実験の一覧の行の, 実験のディレクトリを返す関数

    Parameters
    ----------
    row: dict[str, Any]
        登録できる行 (usable_rows の 1 つ)

    Returns
    ----------
    run: Path
        実験のディレクトリ (値ごとの推論パッケージは, 番号のディレクトリの
        1 つ上に inference がある)
    """
    bundle = Path(row["path"])
    run = bundle.parent.parent if row.get("value") else bundle.parent

    return run


def values_of(
    rows: list[dict[str, Any]], chosen: dict[str, Any]
) -> list[dict[str, Any]]:
    """
    選んだ行と同じ実験の, 登録できる行を返す関数

    Parameters
    ----------
    rows: list[dict[str, Any]]
        登録できる行
    chosen: dict[str, Any]
        選んだ行

    Returns
    ----------
    values: list[dict[str, Any]]
        書いた式で学習した実験は, 使う値ごとの行 (設定に書いた順). 他は
        選んだ行だけ
    """
    if not chosen.get("value"):
        return [chosen]
    values = [
        row for row in rows
        if row.get("value") and run_of(row) == run_of(chosen)
    ]

    return values


def run_verdict(run: Path) -> dict[str, Any]:
    """
    実験の結果の良し悪しの判定を返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    verdict: dict[str, Any]
        判定 (ml_quest.verdict.Verdict の辞書). 判定は補助の情報なので,
        どんなエラーでも一覧と進みは止めず, 警告のログだけに残して「評価を
        読めませんでした」の灰にする
    """
    try:
        verdict = read_verdict(run)
    except Exception as error:
        LOGGER.warning("判定を読めません", exc_info=error)
        verdict = unknown(UNREADABLE)
    found: dict[str, Any] = verdict.to_dict()

    return found


def row_verdict(row: dict[str, Any]) -> dict[str, Any]:
    """
    実験の一覧の行の判定を返す関数

    Parameters
    ----------
    row: dict[str, Any]
        collect_rows の行 (judge が偽なら, 初めて使うときに実験の場所 run
        から読んで, 行の verdict に入れる)

    Returns
    ----------
    verdict: dict[str, Any]
        判定 (run_verdict の値)
    """
    if "verdict" not in row:
        row["verdict"] = run_verdict(row["run"])
    verdict: dict[str, Any] = row["verdict"]

    return verdict


def collect_rows(
    problems_dir: Path, registered: dict[str, str], folder: str,
    marker: str, key: str, problem: Optional[str] = None,
    known: Optional[list[dict[str, Any]]] = None, judge: bool = True
) -> dict[str, Any]:
    """
    問題の設定に記録したプロジェクトの, 推論パッケージを持つ実験の一覧を作る関数

    Parameters
    ----------
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所
    registered: dict[str, str]
        登録した推論パッケージの場所から id
    folder: str
        実験の中の推論パッケージのディレクトリの名前
    marker: str
        推論パッケージを見分けるファイルの名前
    key: str
        登録済みの id の項目の名前
    problem: Optional[str] = None
        問題の設定の識別子 (渡せば, その問題の設定が記録したプロジェクト
        だけを見る)
    known: Optional[list[dict[str, Any]]] = None
        先に読んだ known_projects の並び (無ければここで全ての問題の設定を
        読む)
    judge: bool = True
        推論パッケージの行に判定 verdict を入れるか (一部の行の判定だけを
        使うときは偽にし, 使う行だけ row_verdict で読む. 判定の代わりに,
        実験の場所 run を入れる)

    Returns
    ----------
    listing: dict[str, Any]
        problems (探した問題の設定の保存場所), projects (見たプロジェクトの
        数), experiments (新しい順の行. 推論パッケージの行は結果の良し悪しの
        判定 verdict も. 書いた式で学習した実験は, 使う値ごとに 1 行),
        truncated (上限で打ち切ったか)
    """
    # プロジェクトごとの実験 (読めなくなったものは飛ばす)
    # 上限を数える前の絞り込み (後ろのプロジェクトを打ち切りで落とさない
    # ため)
    if known is None:
        known = known_projects(problems_dir)
    projects = [
        project for project in known
        if problem is None or problem in project["problem_ids"]
    ]
    rows: list[dict[str, Any]] = []
    truncated = False
    for project in projects:
        limit = MAX_EXPERIMENTS - len(rows)
        if limit <= 0:
            truncated = True
            break
        # 1 つ多く探して, 上限を超えたかを見分ける
        found = project_bundles(
            Path(project["path"]), limit + 1, folder, marker
        )
        if len(found) > limit:
            truncated = True
            found = found[:limit]
        for bundle in found:
            try:
                added = [experiment_row(
                    bundle, project, registered, marker, key
                )] if (bundle / marker).is_file() else value_rows(
                    bundle, project, registered
                )
            except (OSError, ValueError):
                continue
            # 推論パッケージの実験には結果の良し悪しの判定を添える (方策の
            # 骨組みは判定の数を書かない)
            if folder == BUNDLE_DIR:
                extra = (
                    {"verdict": run_verdict(bundle.parent)} if judge
                    else {"run": bundle.parent}
                )
                for row in added:
                    row.update(extra)
            rows.extend(added)
    rows.sort(key=row_time, reverse=True)
    listing = {"problems": str(problems_dir), "projects": len(projects),
               "experiments": rows, "truncated": truncated}

    return listing


@router.get("/experiments")
def list_experiments(
    request: Request, project: Optional[str] = None
) -> dict[str, Any]:
    """
    問題の設定に記録したプロジェクトの, 推論パッケージを持つ実験の一覧を返す
    関数

    Parameters
    ----------
    request: Request
        リクエスト (request.app は保存場所と問題の設定の保存場所を持つ)
    project: Optional[str] = None
        ML-Studio で選んだ問題の設定の識別子 (渡せば, その問題の設定が記録した
        プロジェクトの実験だけ)

    Returns
    ----------
    listing: dict[str, Any]
        problems (探した問題の設定の保存場所), projects (見たプロジェクトの
        数), experiments (新しい順の行. bundle_id と結果の良し悪しの判定
        verdict. 書いた式で学習した実験は, 使う値ごとに 1 行で, 値の名前
        value と, 推論パッケージを作れなかった理由 reason も), truncated
        (上限で打ち切ったか)
    """
    # 登録済みの推論パッケージは, 場所とコピー元の場所の両方で見分ける
    registered: dict[str, str] = {}
    for entry in get_store(request).read():
        for key in ("path", "copied_from"):
            if isinstance(entry.get(key), str):
                registered[entry[key]] = str(entry["id"])
    problems_dir: Path = request.app.state.problems_dir
    listing = collect_rows(
        problems_dir, registered, BUNDLE_DIR, BUNDLE_FILE, "bundle_id",
        project
    )

    return listing


@router.get("/experiments/verdict")
def experiment_verdict(path: str) -> dict[str, Any]:
    """
    選んだ場所の元の実験の結果の良し悪しの判定と, 学習の記録から分かる正解の
    標準化を返す関数 (場所で登録するときと, 学習の結果から作るときに使う)

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリか, 実験のディレクトリか重みのファイル

    Returns
    ----------
    found: dict[str, Any]
        experiment (たどった実験の場所か None), verdict (判定),
        array_scale (数値の配列の正解の標準化. learned_scale の値)
    """
    places = [Path(path.strip())] if path.strip() else []
    found = {**place_verdict(path), "array_scale": learned_scale(places)}

    return found


@router.get("/experiments/policies")
def list_policy_experiments(
    request: Request, project: Optional[str] = None
) -> dict[str, Any]:
    """
    問題の設定に記録したプロジェクトの, 方策パッケージ (policy.json を持つ
    policy) を持つ実験の一覧を返す関数

    Parameters
    ----------
    request: Request
        リクエスト (request.app は保存場所と問題の設定の保存場所を持つ)
    project: Optional[str] = None
        ML-Studio で選んだ問題の設定の識別子 (渡せば, その問題の設定が記録した
        プロジェクトの実験だけ)

    Returns
    ----------
    listing: dict[str, Any]
        problems (探した問題の設定の保存場所), projects (見たプロジェクトの
        数), experiments (新しい順の行. policy_id), truncated (上限で
        打ち切ったか)
    """
    # 登録済みの方策パッケージは場所で見分ける
    registered = {
        str(entry["path"]): str(entry["id"])
        for entry in read_policies(get_store(request))
        if isinstance(entry.get("path"), str)
    }
    problems_dir: Path = request.app.state.problems_dir
    listing = collect_rows(
        problems_dir, registered, POLICY_DIR, POLICY_FILE, "policy_id",
        project
    )

    return listing


def row_time(row: dict[str, Any]) -> datetime:
    """
    一覧の行を新しい順に並べるための時刻を返す関数

    Parameters
    ----------
    row: dict[str, Any]
        一覧の行

    Returns
    ----------
    stamp: datetime
        推論パッケージの更新の時刻 (タイムゾーン付き)
    """
    # 時差の違う行も時刻で比べる
    stamp = datetime.fromisoformat(str(row["modified"]))

    return stamp
