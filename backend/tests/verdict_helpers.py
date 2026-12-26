"""
判定のテストが使う, 評価のファイルを書く補助の関数
(読み方のテストは ML-Quest の tests/test_verdict_files.py にある)
"""

import json
from pathlib import Path
from typing import Any


def write_evaluation(
    run_dir: Path, name: str, rows: list[dict[str, Any]],
    split: str = "test"
) -> Path:
    """
    ML-Found の約束の形の評価のファイルを書く関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ
    name: str
        評価の名前
    rows: list[dict[str, Any]]
        表の行
    split: str = "test"
        分割

    Returns
    ----------
    path: Path
        書いたファイル
    """
    path = run_dir / "evaluations" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    # ML-Found と同じく, 全ての行の列を並べ, 行に無い列は None で埋める
    columns = list(dict.fromkeys(key for row in rows for key in row))
    data = {
        "name": name, "split": split, "kind": "table", "x": None,
        "columns": columns,
        "rows": [{key: row.get(key) for key in columns} for row in rows],
        "description": None, "baseline": "いつも一番多い答え",
        "guard": False, "epoch": 2,
        "created_at": "2026-11-08T22:00:03+09:00"
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    return path


# 赤の分類の数 (12 行で 5 回, いつも no で 9 回)
BAD_ROW = {"rows": 12, "correct": 5, "trivial_correct": 9,
           "trivial_answer": "no"}
