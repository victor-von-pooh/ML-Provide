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
import re
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional
from urllib.parse import quote

import ml_quest
import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response
from ml_quest.compose import compose_config
from ml_quest.compose_role import read_composed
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

# 問題の設定の中身ごとに, 式の読み取りの結果を使い回す数の上限
MAX_PARTS = 64

# 答えをそのまま使えない理由の画面の文 (守る条件と数にならない値の文は
# ML-Quest の read_unmet)
RUNNING = "学習がまだ終わっていません。"
UNFINISHED = "学習が最後まで終わっていないので、答えがそろっていません。"
STOPPED = "学習を途中で止めた実験です。"
CHANGED = "この答えを出した後に、問題の式か数が変わっています。"

# 実験が残す設定と問題の設定のファイル, 答えが変わる設定の節
CONFIG_FILE = "config.yaml"
PROBLEM_FILE = "problem.yaml"
ANSWER_PARTS = ("places", "constants", "unknowns", "values", "loops", "terms")

# 式で組み立てた課題の学習のコードと, その中で推論パッケージを作る ML-Inference の
# 関数の呼び出し (学習の後に使う値の分と, 新しい文の続きを書く言語モデルの分)
TRAIN_FILE = "train.py"
VALUES_CALL = "make_formula_bundles("
WRITER_CALL = "add_language_bundle("

# 数を変えて学習した実験が, 問題から書き出した設定との差を残すファイル
DIFF_FILE = "diff.yaml"

# diff.yaml の, 答えが変わる数の入る項目と, 名前の後に添える語
NUMBER_KEYS = (
    (r"compose\.constants\.(.+)", ""),
    (r"compose\.values\.(.+)", " の式"),
    (r"compose\.places\.(.+?)\.low", " の下限"),
    (r"compose\.places\.(.+?)\.high", " の上限"),
    (r"compose\.places\.(.+)", " の範囲"),
    (r"compose\.loops\..+\.state\.(.+)\.start", " の始めの値 の式"),
    (r"compose\.loops\..+\.state\.(.+)\.next", " の次の値 の式"),
    (r"compose\.(?:terms|uses)\.(.+)\.formula", " の式"),
    (r"compose\.unknowns\.(.+)\.low", " の下限"),
    (r"compose\.unknowns\.(.+)\.high", " の上限")
)
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")

# 画面の 1 文に並べる, 変えた数の上限
MAX_CHANGES = 3

# 名前や説明だけで, 答えが変わらない求める値の項目
LABEL_KEYS = ("rows", "columns")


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


def answer_parts(config: dict[str, Any]) -> dict[str, Any]:
    """
    式の設定から, 答えが変わる所だけを取り出す関数

    Parameters
    ----------
    config: dict[str, Any]
        config の compose の節

    Returns
    ----------
    parts: dict[str, Any]
        求める値, 使う数, 計算, 式と重み (行と列の名前, 式の名前, 確認に使う値,
        学習の回数は除く)
    """
    parts = {key: config.get(key) or {} for key in ANSWER_PARTS}
    parts["unknowns"] = {
        name: {key: value for key, value in item.items()
               if key not in LABEL_KEYS}
        for name, item in parts["unknowns"].items()
    }
    parts["terms"] = sorted(
        (str(item.get("formula")), float(item.get("weight", 1)))
        for item in parts["terms"].values()
    )
    # YAML を通した値と比べられる形にそろえる
    compared: dict[str, Any] = json.loads(json.dumps(parts))

    return compared


@lru_cache(maxsize=MAX_PARTS)
def text_parts(text: str) -> Optional[str]:
    """
    問題の設定の中身から, 書き出される式の答えが変わる所を返す関数

    実験の写しは書き出し直すまで同じ中身なので, 中身ごとに結果を使い回す
    (呼び出し側が書き換えないように文字列で返す)

    Parameters
    ----------
    text: str
        問題の設定のファイルの中身

    Returns
    ----------
    parts: Optional[str]
        answer_parts の値の JSON (読めないか, 式に直す所があれば None)
    """
    try:
        problem = yaml.safe_load(text)
        if not isinstance(problem, dict) or not isinstance(
            problem.get("format_version"), int
        ):
            return None
        reading = read_composed(ml_quest.upgrade_problem(problem))
        if reading.faults:
            return None
        parts = json.dumps(answer_parts(compose_config(reading)))
    except (ValueError, TypeError, KeyError, AttributeError,
            RecursionError, yaml.YAMLError) as error:
        LOGGER.warning("問題の式を読めません", exc_info=error)
        return None

    return parts


def problem_parts(path: Path) -> Optional[dict[str, Any]]:
    """
    問題の設定から書き出される式の, 答えが変わる所を返す関数

    Parameters
    ----------
    path: Path
        問題の設定のファイル

    Returns
    ----------
    parts: Optional[dict[str, Any]]
        answer_parts の値 (ファイルが読めないか, 式に直す所があれば None)
    """
    try:
        if path.is_symlink() or not path.is_file() or (
            path.stat().st_size > MAX_BYTES
        ):
            return None
        text = path.read_text(encoding="utf-8")
    except (OSError, ValueError) as error:
        LOGGER.warning("問題の式を読めません", exc_info=error)
        return None
    found = text_parts(text)
    parts: Optional[dict[str, Any]] = None if found is None else json.loads(
        found
    )

    return parts


def changed_since(run: Path, current: Optional[dict[str, Any]]) -> bool:
    """
    実験の後で, 問題の式か数が変わったと言い切れるかを返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ
    current: Optional[dict[str, Any]]
        今の問題の式の, 答えが変わる所 (読めなければ None)

    Returns
    ----------
    changed: bool
        実験の設定が書き出したままで, 今の問題の式と違えば True. 設定が残って
        いないか, 手で書き換えたか, 上書きして学習した実験は比べられないので
        False
    """
    path = run / CONFIG_FILE
    exported = problem_parts(run / PROBLEM_FILE)
    if current is None or exported is None:
        return False
    try:
        if path.is_symlink() or not path.is_file() or (
            path.stat().st_size > MAX_BYTES
        ):
            return False
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        used = answer_parts(config["compose"])
    except (OSError, ValueError, TypeError, KeyError, AttributeError,
            RecursionError, yaml.YAMLError) as error:
        LOGGER.warning("実験の設定を読めません", exc_info=error)
        return False

    return used == exported and current != exported


def is_grid(before: Any, after: Any) -> bool:
    """
    変える前と後が, 同じ大きさの行と列の表かを返す関数

    Parameters
    ----------
    before: Any
        問題の値
    after: Any
        実験の値

    Returns
    ----------
    grid: bool
        どちらも数の並びの並びで, 行の数と列の数が同じなら True
    """
    if not (isinstance(before, list) and isinstance(after, list)):
        return False
    if not before or len(before) != len(after):
        return False
    grid = all(
        isinstance(old, list) and isinstance(new, list) and len(old) == len(new)
        and not any(isinstance(item, list) for item in old + new)
        for old, new in zip(before, after, strict=True)
    )

    return grid


def value_changes(before: Any, after: Any, place: str = "") -> list[str]:
    """
    変える前と後の値の違いを, 画面の言い方で返す関数

    Parameters
    ----------
    before: Any
        問題の値
    after: Any
        実験の値
    place: str = ""
        表の中の位置の言い方

    Returns
    ----------
    changes: list[str]
        「の 4 番目: 4 → 8」か「の 2 行 3 列: 4 → 8」の形の文
    """
    if not place and is_grid(before, after):
        changes = []
        pairs = zip(before, after, strict=True)
        for row, (old_row, new_row) in enumerate(pairs, 1):
            cells = zip(old_row, new_row, strict=True)
            for column, (old, new) in enumerate(cells, 1):
                changes += value_changes(
                    old, new, f" の {row} 行 {column} 列"
                )
        return changes
    if isinstance(before, list) and isinstance(after, list) and (
        len(before) == len(after)
    ):
        changes = []
        pairs = zip(before, after, strict=True)
        for number, (old, new) in enumerate(pairs, 1):
            changes += value_changes(old, new, f"{place} の {number} 番目")
        return changes
    if before == after:
        return []
    if isinstance(before, str) and isinstance(after, str):
        # 式は, 中の数だけが違えばその数を言う
        if NUMBER.sub("#", before) != NUMBER.sub("#", after):
            return [f"{place}: {before} → {after}"]
        pairs = zip(NUMBER.findall(before), NUMBER.findall(after),
                    strict=True)
        return [f"{place}の数: {old} → {new}"
                for old, new in pairs if old != new]

    return [f"{place}: {before} → {after}"]


def changed_numbers(run: Path) -> Optional[str]:
    """
    問題と違う数で解いた実験の, 何を変えたかを伝える文を返す関数

    Parameters
    ----------
    run: Path
        実験のディレクトリ

    Returns
    ----------
    sentence: Optional[str]
        画面の文 (数を変えた記録が無いか読めなければ None)
    """
    path = run / DIFF_FILE
    try:
        if path.is_symlink() or not path.is_file() or (
            path.stat().st_size > MAX_BYTES
        ):
            return None
        diff = yaml.safe_load(path.read_text(encoding="utf-8"))
        changes: list[str] = []
        for key, value in (diff or {}).items():
            for pattern, word in NUMBER_KEYS:
                found = re.fullmatch(pattern, str(key))
                if found is None:
                    continue
                before, after = value["default"], value["experiment"]
                name = found.group(1) + word
                # 式でなく数を直接書いた所は, 式と呼ばない
                if not isinstance(before, str):
                    name = name.removesuffix(" の式")
                if word == " の範囲" and isinstance(before, list):
                    # [下限, 上限] と書いた範囲
                    pairs = zip(("下限", "上限"), before, after, strict=True)
                    changes += [
                        f"{name} の{label}: {old} → {new}"
                        for label, old, new in pairs if old != new
                    ]
                else:
                    changes += [
                        name + change
                        for change in value_changes(before, after)
                    ]
                break
    except (OSError, ValueError, TypeError, KeyError, AttributeError,
            RecursionError, yaml.YAMLError) as error:
        LOGGER.warning("変えた数の記録を読めません", exc_info=error)
        return None
    if not changes:
        return None
    listed = "、".join(changes[:MAX_CHANGES])
    if len(changes) > MAX_CHANGES:
        listed += f"、ほか {len(changes) - MAX_CHANGES} 件"

    return f"問題と違う数で解いた答えです ({listed})。"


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
        が終わったか), changed (実験の後で問題の式か数が変わったか), variant
        (問題と違う数で解いたか)
    """
    current = problem_parts(problems_dir / problem_id / PROBLEM_FILE)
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
            finished = status in ("completed", "stopped")
            changed = finished and changed_since(place, current)
            reason = unusable(place, status)
            variant = changed_numbers(place)
            if variant is not None:
                reason = variant + (reason or "")
            runs.append({
                "place": place,
                "experiment": place.relative_to(root / OUTPUTS).as_posix(),
                "modified": started,
                "finished": finished,
                "changed": changed,
                "variant": variant is not None,
                # 前の問題の答えは, 守る条件の様子より先に伝える
                "unusable": CHANGED if changed else reason
            })
    runs.sort(key=row_time, reverse=True)

    return runs


def single_problem(
    problems_dir: Path, problem_id: str
) -> Optional[dict[str, Any]]:
    """
    段に分けていない問題の設定を読む関数

    Parameters
    ----------
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所
    problem_id: str
        問題の識別子

    Returns
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定. 段に分けた問題と, 読めない問題は None
    """
    # 一覧にある問題の設定だけを読む (送られた文字で保存場所の外を読まない)
    if problem_id in ("", ".", "..") or Path(problem_id).name != problem_id:
        return None
    try:
        problem: dict[str, Any] = ml_quest.load_problem(
            problems_dir / problem_id / PROBLEM_FILE
        )
        if ml_quest.is_chained(ml_quest.upgrade_problem(problem)):
            return None
    except (OSError, ValueError, yaml.YAMLError) as error:
        LOGGER.warning("問題を読めません", exc_info=error)
        return None

    return problem


def answer_kinds(
    problem: Optional[dict[str, Any]]
) -> Optional[tuple[bool, bool]]:
    """
    問題の答えが, 求めた値の表か, 推論パッケージで計算する値かを返す関数

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定 (single_problem が返したもの)

    Returns
    ----------
    kinds: Optional[tuple[bool, bool]]
        求めた値そのものが答えかと, 推論パッケージを使うか. 求めた値から, 新し
        い入力での値も計算する問題は両方が True. 段に分けた問題と, 読めない問
        題は None (答えの表を出さない)
    """
    if problem is None:
        return None
    try:
        needs = ml_quest.stage_needs(problem)["infer"]
    except ValueError as error:
        LOGGER.warning("段階の要否を決められません", exc_info=error)
        return None
    kinds = bool(needs.get("answers")), bool(needs["needed"])

    return kinds


def written_uses(problem: Optional[dict[str, Any]]) -> Optional[bool]:
    """
    式で組み立てる問題に, 学習の後に使う値を書いたかを返す関数

    式で組み立てた課題の推論パッケージは, 学習のコードが, 学習の後に使う値ごと
    に作る. 画面は, 学習の結果から作る欄を出さずに, 次にすることを伝える

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定 (single_problem が返したもの)

    Returns
    ----------
    uses: Optional[bool]
        書いてあれば True. 式で組み立てない問題, 段に分けた問題, 読めない問題
        は None
    """
    upgraded = None if problem is None else ml_quest.upgrade_problem(problem)
    if upgraded is None or not ml_quest.is_composed(upgraded):
        return None
    text = ml_quest.get_value(upgraded, "ml.parts.0.compose.uses")
    uses = isinstance(text, str) and bool(text.strip())

    return uses


def writes_texts(problem: Optional[dict[str, Any]]) -> bool:
    """
    学習した言語モデルに, 新しい文の続きを書かせる問題かを返す関数

    この推論パッケージは, 学習の後に使う値を書かなくてもできる

    Parameters
    ----------
    problem: Optional[dict[str, Any]]
        問題の設定 (single_problem が返したもの)

    Returns
    ----------
    writes: bool
        書かせるなら True (段に分けた問題と, 読めない問題は False)
    """
    if problem is None:
        return False
    try:
        needs = ml_quest.stage_needs(problem)["infer"]
    except ValueError as error:
        LOGGER.warning("段階の要否を決められません", exc_info=error)
        return False
    writes = bool(needs.get("written"))

    return writes


def makes_bundles(
    problems_dir: Path, problem_id: str, problem: Optional[dict[str, Any]]
) -> bool:
    """
    問題から書き出した学習のコードが, 推論パッケージを作るかを返す関数

    式で組み立てた課題では, 前に書き出した学習のコードのまま学習し直しても, 推論
    パッケージはできない. 書き出し直すか, 学習するかを見分ける

    Parameters
    ----------
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所
    problem_id: str
        問題の識別子
    problem: Optional[dict[str, Any]]
        問題の設定 (single_problem が返したもの)

    Returns
    ----------
    makes: bool
        この問題に要る推論パッケージを作る関数を, 全て呼んでいれば True (書き出し
        ていないか, コードを読めなければ False)
    """
    writes = writes_texts(problem)
    calls = [WRITER_CALL] if writes else []
    if written_uses(problem) or not writes:
        calls.append(VALUES_CALL)
    makes = False
    for project in known_projects(problems_dir, problem_id):
        try:
            code = (Path(project["path"]) / TRAIN_FILE).read_text(
                encoding="utf-8"
            )
        except (OSError, ValueError):
            continue
        makes = makes or all(call in code for call in calls)

    return makes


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
        solved (求めた値そのものが答えの問題か) と bundled (推論パッケージを使う
        問題か) と uses (式で組み立てる問題に, 学習の後に使う値を書いたか. 他の
        問題は None) と writes (学習した言語モデルに, 新しい文の続きを書かせる問
        題か) と makes (その問題の学習のコードが推論パッケージを作るか) と runs
        (新しい順. experiment, modified, finished, changed, variant, unusable,
        tables. 表の行は先頭の PREVIEW_ROWS 行. 段に分けた問題と読めない問題は
        空)
    """
    problems_dir = request.app.state.problems_dir
    single = single_problem(problems_dir, problem)
    kinds = answer_kinds(single)
    runs = []
    for run in [] if kinds is None else answer_runs(problems_dir, problem):
        tables = [{
            "key": table["key"], "title": table["title"],
            "columns": table["columns"], "total": table["total"],
            "rows": table["rows"][:PREVIEW_ROWS]
        } for table in answer_tables(run["place"])]
        runs.append({**{key: value for key, value in run.items()
                        if key != "place"}, "tables": tables})
    uses = written_uses(single)
    solved, bundled = kinds or (False, False)
    answers = {
        "solved": solved, "bundled": bundled, "uses": uses,
        "writes": writes_texts(single),
        "makes": uses is not None and makes_bundles(
            problems_dir, problem, single
        ),
        "runs": runs
    }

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
