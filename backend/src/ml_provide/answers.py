"""
求めた値が答えの問題の, 実験の答えの表

配置や配分のように, 学習で求めた値そのものが答えの問題では推論パッケージを作らない.
問題が記録した学習のプロジェクトの実験から, 学習が残した答えの表を読んで画面に
出し, ダウンロードできるようにする (読むだけで何も書かない)
"""

import csv
import io
import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

import ml_quest
import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from ml_quest.verdict_files import EVALUATIONS_DIR, read_unmet

from ml_provide.experiments import RUN_DEPTH, known_projects, row_time
from ml_provide.problem_files import OUTPUTS

router = APIRouter()

LOGGER = logging.getLogger(__name__)

# 実験を見分けるファイル, 学習の見本の一覧, 求めた値の全ての値のファイル
RUN_FILE = "run.json"
SAMPLES_INDEX = Path("samples") / "index.json"
SOLUTION_FILE = "solution.json"

# 学習が終わりまで進んだ後の評価の表 (式ごとの値と, 求めた値)
TERMS_TABLE = Path(EVALUATIONS_DIR) / "terms.json"
SOLUTION_TABLE = Path(EVALUATIONS_DIR) / "solution.json"

# 答えの表にする見本の名前の頭 (求めた値と, 答えと一緒に使う値)
SAMPLE_HEADS = ("solution_", "use_")

# 読むファイルの大きさの上限, 画面に出す行の数, 調べる実験の数の上限
MAX_BYTES = 20 * 1024 * 1024
PREVIEW_ROWS = 20
MAX_RUNS = 100

# 答えをそのまま使えない理由の画面の文 (守る条件と数にならない値の文は
# ML-Quest の read_unmet)
RUNNING = "学習がまだ終わっていません。"
UNFINISHED = "学習が最後まで終わっていないので、答えがそろっていません。"
STOPPED = "学習を途中で止めた実験です。"


def read_json(path: Path) -> Optional[Any]:
    """
    実験の中の JSON のファイルを読む関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    content: Optional[Any]
        中身 (無いか, 普通のファイルでないか, 大きすぎるか, 読めなければ None)
    """
    try:
        if path.is_symlink() or not path.is_file() or (
            path.stat().st_size > MAX_BYTES
        ):
            return None
        content = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None

    return content


def run_dirs(project: Path) -> list[Path]:
    """
    プロジェクトの出力先の実験のディレクトリを返す関数

    Parameters
    ----------
    project: Path
        プロジェクトのディレクトリ

    Returns
    ----------
    runs: list[Path]
        run.json を持つディレクトリ (リンクはたどらない)
    """
    root = project / OUTPUTS
    runs: list[Path] = []
    if not root.is_dir():
        return runs
    for current, dirs, files in os.walk(root):
        place = Path(current)
        if RUN_FILE in files:
            runs.append(place)
            dirs[:] = []
        elif len(place.relative_to(root).parts) + 1 >= RUN_DEPTH:
            dirs[:] = [name for name in dirs
                       if (place / name / RUN_FILE).is_file()]
        # 名前の新しい順 (日付と時刻のディレクトリ) に下りる
        dirs.sort(reverse=True)
        if len(runs) >= MAX_RUNS:
            break

    return runs


def unusable(run: Path, status: Any) -> Optional[str]:
    """
    実験の答えを, そのまま使えない理由を返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    status: Any
        run.json の学習の状態

    Returns
    ----------
    reason: Optional[str]
        画面の文 (使えるなら None)
    """
    # read_unmet は表の無い実験にも None を返すので, 学習が終わって表がある
    # ことを先に確かめる
    if status == "running":
        return RUNNING
    if status not in ("completed", "stopped") or not (
        run / TERMS_TABLE
    ).is_file():
        return UNFINISHED
    reason: Optional[str] = read_unmet(run)
    if reason is None and status == "stopped":
        reason = STOPPED

    return reason


def csv_file(run: Path, item: dict[str, Any]) -> Optional[Path]:
    """
    見本の一覧の項目の CSV のファイルを返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    item: dict[str, Any]
        見本の一覧の項目

    Returns
    ----------
    path: Optional[Path]
        samples/ の中の CSV (外を指すか, 無いか, 大きすぎれば None)
    """
    name = item.get("file")
    if not isinstance(name, str) or not name.endswith(".csv"):
        return None
    root = (run / SAMPLES_INDEX).parent.resolve()
    try:
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or (
            path.stat().st_size > MAX_BYTES
        ):
            return None
    except (OSError, ValueError):
        return None

    return path


def sample_tables(run: Path) -> list[dict[str, Any]]:
    """
    行か列に名前を付けた値の表 (見本の CSV) を返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    tables: list[dict[str, Any]]
        key, title, columns, rows (全ての行), path
    """
    index = read_json(run / SAMPLES_INDEX)
    items = index.get("samples") if isinstance(index, dict) else None
    tables = []
    for item in items if isinstance(items, list) else []:
        name = item.get("name") if isinstance(item, dict) else None
        if not isinstance(name, str) or not name.startswith(SAMPLE_HEADS):
            continue
        path = csv_file(run, item)
        if path is None:
            continue
        try:
            with path.open(encoding="utf-8-sig", newline="") as stream:
                cells = list(csv.reader(stream))
        except (OSError, ValueError, csv.Error) as error:
            LOGGER.warning("答えの表を読めません", exc_info=error)
            continue
        if not cells:
            continue
        head = next(head for head in SAMPLE_HEADS if name.startswith(head))
        title = item.get("title") or name.removeprefix(head)
        tables.append({"key": name, "title": str(title), "columns": cells[0],
                       "rows": cells[1:], "path": path})

    return tables


def all_values(run: Path) -> Optional[dict[str, Any]]:
    """
    求めた値を 1 つに並べた表 (評価の solution) を返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    table: Optional[dict[str, Any]]
        key, title, columns, rows, total (全ての行の数), path (行を省いた表の,
        全ての値のファイル. 省いていなければ None). 表が無いか形が違えば None
    """
    content = read_json(run / SOLUTION_TABLE)
    if not isinstance(content, dict):
        return None
    columns, rows = content.get("columns"), content.get("rows")
    if not isinstance(columns, list) or not isinstance(rows, list) or not all(
        isinstance(row, dict) for row in rows
    ):
        return None
    total = content.get("total_rows")
    total = total if isinstance(total, int) else len(rows)
    whole = run / SOLUTION_FILE
    table = {
        "key": "solution", "title": "求めた値の一覧",
        "columns": [str(column) for column in columns],
        "rows": [[row.get(column) for column in columns] for row in rows],
        "total": total,
        "path": whole if total > len(rows) and whole.is_file() else None
    }

    return table


def answer_tables(run: Path) -> list[dict[str, Any]]:
    """
    実験の答えの表を返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    tables: list[dict[str, Any]]
        名前を付けた値の表と, 求めた値を並べた表
    """
    tables = sample_tables(run)
    for table in tables:
        table["total"] = len(table["rows"])
    whole = all_values(run)
    if whole is not None:
        tables.append(whole)

    return tables


def answer_runs(problems_dir: Path, problem_id: str) -> list[dict[str, Any]]:
    """
    問題が記録した学習のプロジェクトの実験を, 新しい順に返す関数

    Parameters
    ----------
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所
    problem_id: str
        問題の識別子

    Returns
    ----------
    runs: list[dict[str, Any]]
        place (実験のディレクトリ), experiment (出力先からの場所), modified,
        unusable (答えをそのまま使えない理由. 使えるなら None), finished (学習
        が終わったか)
    """
    runs = []
    for project in known_projects(problems_dir, problem_id):
        root = Path(project["path"])
        for place in run_dirs(root):
            content = read_json(place / RUN_FILE)
            status = content.get("status") if isinstance(content, dict) else (
                None
            )
            try:
                stamp = (place / RUN_FILE).stat().st_mtime
            except OSError:
                continue
            started = content.get("started_at") if isinstance(
                content, dict
            ) else None
            if not isinstance(started, str):
                started = datetime.fromtimestamp(stamp).astimezone().isoformat()
            runs.append({
                "place": place,
                "experiment": place.relative_to(root / OUTPUTS).as_posix(),
                "modified": started,
                "finished": status in ("completed", "stopped"),
                "unusable": unusable(place, status)
            })
    runs.sort(key=row_time, reverse=True)

    return runs


def solved_problem(problems_dir: Path, problem_id: str) -> Optional[bool]:
    """
    問題が, 求めた値そのものが答えの問題かを返す関数

    Parameters
    ----------
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所
    problem_id: str
        問題の識別子

    Returns
    ----------
    solved: Optional[bool]
        答えの表が答えなら True, 他の問題は False. 段に分けた問題と, 読めな
        い問題は None (答えの表を出さない)
    """
    # 一覧にある問題の設定だけを読む (送られた文字で保存場所の外を読まない)
    if problem_id in ("", ".", "..") or Path(problem_id).name != problem_id:
        return None
    try:
        problem = ml_quest.load_problem(
            problems_dir / problem_id / "problem.yaml"
        )
        if ml_quest.is_chained(ml_quest.upgrade_problem(problem)):
            return None
        solved = bool(
            ml_quest.stage_needs(problem)["infer"].get("answers")
        )
    except (OSError, ValueError, yaml.YAMLError) as error:
        LOGGER.warning("問題を読めません", exc_info=error)
        return None

    return solved


@router.get("/answers")
def list_answers(request: Request, problem: str) -> dict[str, Any]:
    """
    問題の実験ごとの答えの表を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: str
        問題の識別子

    Returns
    ----------
    answers: dict[str, Any]
        solved (求めた値そのものが答えの問題か) と runs (新しい順. experiment,
        modified, finished, unusable, tables. 表の行は先頭の PREVIEW_ROWS 行.
        段に分けた問題と読めない問題は空)
    """
    problems_dir = request.app.state.problems_dir
    solved = solved_problem(problems_dir, problem)
    runs = []
    for run in [] if solved is None else answer_runs(problems_dir, problem):
        tables = [{
            "key": table["key"], "title": table["title"],
            "columns": table["columns"], "total": table["total"],
            "rows": table["rows"][:PREVIEW_ROWS]
        } for table in answer_tables(run["place"])]
        runs.append({**{key: value for key, value in run.items()
                        if key != "place"}, "tables": tables})
    answers = {"solved": bool(solved), "runs": runs}

    return answers


@router.get("/answers/download")
def download_answer(
    request: Request, problem: str, experiment: str, table: str,
    modified: str = ""
) -> Response:
    """
    答えの表を 1 つダウンロードする関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem: str
        問題の識別子
    experiment: str
        出力先からの実験の場所 (一覧の値)
    table: str
        表の key (一覧の値)
    modified: str
        実験の日時 (一覧の値. 複数のプロジェクトで場所の名前が重なるときに
        見分ける. 空なら一番新しいもの)

    Returns
    ----------
    response: Response
        CSV. 画面の表が行を省いた表なら, 全ての値の solution.json

    Raises
    ----------
    HTTPException
        実験か表が無ければ 404
    """
    missing = HTTPException(404, "答えの表が見つかりません。")
    # 場所は一覧にある実験から選ぶ (送られた文字でパスを組み立てない)
    run = next((
        item for item in answer_runs(request.app.state.problems_dir, problem)
        if item["experiment"] == experiment
        and modified in ("", item["modified"])
    ), None)
    if run is None:
        raise missing
    found = next((
        item for item in answer_tables(run["place"]) if item["key"] == table
    ), None)
    if found is None:
        raise missing
    if found["key"] == "solution" and found["path"] is not None:
        content, name, media = (
            found["path"].read_bytes(), SOLUTION_FILE, "application/json"
        )
    else:
        stream = io.StringIO()
        writer = csv.writer(stream)
        writer.writerow(found["columns"])
        writer.writerows(found["rows"])
        # 表計算のソフトで日本語が崩れないように BOM を付ける
        content, name, media = (
            stream.getvalue().encode("utf-8-sig"), f"{found['key']}.csv",
            "text/csv"
        )
    # 日本語の名前は RFC 5987 の形で渡す
    response = Response(content, media_type=media, headers={
        "content-disposition": f"attachment; filename*=UTF-8''{quote(name)}"
    })

    return response
