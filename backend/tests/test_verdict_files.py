"""
評価のファイルから判定を読むテスト. 判定の計算と文のテストは ML-Quest の
tests/test_verdict.py にある
"""

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
from ml_quest.verdict import (
    BAD_SHAPE,
    NOT_RECORDED,
    UNREADABLE,
)

from ml_provide import verdict_files
from ml_provide.verdict_files import MAX_EVALUATION_BYTES, read_verdict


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
    data = {
        "name": name, "split": split, "kind": "table", "x": None,
        "columns": list(rows[0]) if rows else [], "rows": rows,
        "description": None, "baseline": "いつも一番多い答え",
        "guard": False, "epoch": 2,
        "created_at": "2026-11-08T22:00:03+09:00"
    }
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    return path


# 赤の分類の数 (12 行で 5 回, いつも no で 9 回)
BAD_ROW = {"rows": 12, "correct": 5, "trivial_correct": 9,
           "trivial_answer": "no"}


def test_read_verdict(tmp_path: Path) -> None:
    """
    実験のディレクトリの評価のファイルから判定を読むことと, テスト用を先に
    使うことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 評価の無い実験は記録していない
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    assert read_verdict(run_dir).reason == NOT_RECORDED

    # 検証用だけでも判定し, テスト用があればテスト用
    write_evaluation(run_dir, "trivial_valid", [BAD_ROW], "valid")
    verdict = read_verdict(run_dir)
    assert verdict.level == "bad" and verdict.split == "valid"
    assert verdict.text == (
        "検証用の 12 行で正解率 41.7% (5/12)。いつも「no」と答えるだけで "
        "75.0% 当たります。"
    )
    write_evaluation(
        run_dir, "trivial_test",
        [{"rows": 120, "correct": 102, "trivial_correct": 90}]
    )
    verdict = read_verdict(run_dir)
    assert verdict.level == "good" and verdict.split == "test"
    assert verdict.to_dict()["p_value"] == verdict.p_value


@pytest.mark.parametrize("content", [
    "{",
    "[1, 2]",
    '{"name": "trivial_valid", "rows": 1}',
    "[" * 100_000 + "]" * 100_000,
    '{"name": "trivial_valid", "columns": [], "rows": ['
    + "[" * 100_000 + "]" * 100_000 + "]}",
])
def test_bad_file_is_skipped(tmp_path: Path, content: str) -> None:
    """
    悪いファイル (壊れた JSON, 辞書でない, 形の違う, 深すぎる入れ子) だけを
    飛ばし, 残りのファイルで判定することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    content: str
        壊れた検証用のファイルの中身

    Returns
    ----------
    None
    """
    # 壊れた検証用と赤のテスト用は, テスト用で赤
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_test", [BAD_ROW])
    valid = run_dir / "evaluations" / "trivial_valid.json"
    valid.write_text(content, encoding="utf-8")
    assert read_verdict(run_dir).level == "bad"

    # 悪いファイルだけなら記録していないものと同じ
    (run_dir / "evaluations" / "trivial_test.json").unlink()
    assert read_verdict(run_dir).reason == NOT_RECORDED


def test_bad_test_falls_back_to_valid(tmp_path: Path) -> None:
    """
    テスト用のファイルが悪ければ, 検証用で判定することを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_valid", [BAD_ROW], "valid")
    test = run_dir / "evaluations" / "trivial_test.json"

    # 壊れたファイルと大きすぎるファイル
    test.write_text("{", encoding="utf-8")
    assert read_verdict(run_dir).split == "valid"
    test.write_bytes(b" " * (MAX_EVALUATION_BYTES + 1))
    assert read_verdict(run_dir).split == "valid"

    # 中の name がファイルの名前と違うファイル
    write_evaluation(run_dir, "trivial_test", [BAD_ROW])
    data = json.loads(test.read_text(encoding="utf-8"))
    test.write_text(
        json.dumps({**data, "name": "other"}), encoding="utf-8"
    )
    assert read_verdict(run_dir).split == "valid"

    # 列の無いファイル
    test.write_text(
        json.dumps({**data, "columns": None}), encoding="utf-8"
    )
    assert read_verdict(run_dir).split == "valid"


def test_columns_and_curve(tmp_path: Path) -> None:
    """
    行を列だけに絞ることと, 横軸の列のある曲線は形の違いとすることを
    確かめる関数 (ML-Dashboard の読み方と同じ)

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    test = write_evaluation(run_dir, "trivial_test", [BAD_ROW])
    data = json.loads(test.read_text(encoding="utf-8"))

    # 列に無い correct は数えない (分類でも回帰でもなく形の違い)
    columns = ["rows", "trivial_correct", "trivial_answer"]
    test.write_text(
        json.dumps({**data, "columns": columns}), encoding="utf-8"
    )
    assert read_verdict(run_dir).reason == BAD_SHAPE

    # 横軸の列のある曲線は表でないので形の違い, 横軸の無い曲線は表
    test.write_text(
        json.dumps({**data, "kind": "curve", "x": "rows"}), encoding="utf-8"
    )
    assert read_verdict(run_dir).reason == BAD_SHAPE
    test.write_text(
        json.dumps({**data, "kind": "curve", "x": "none"}), encoding="utf-8"
    )
    assert read_verdict(run_dir).level == "bad"


@pytest.mark.skipif(os.name == "nt", reason="リンクを作れない環境がある")
def test_read_verdict_links(tmp_path: Path) -> None:
    """
    リンクの評価のファイルと評価の保存場所をたどらないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 外の評価を指すファイルのリンクは飛ばす
    outside = write_evaluation(tmp_path / "outside", "trivial_test", [BAD_ROW])
    run_dir = tmp_path / "run"
    (run_dir / "evaluations").mkdir(parents=True)
    (run_dir / "evaluations" / "trivial_test.json").symlink_to(outside)
    assert read_verdict(run_dir).reason == NOT_RECORDED

    # 評価の保存場所がリンクなら記録していないものと同じ
    shutil.rmtree(run_dir / "evaluations")
    (run_dir / "evaluations").symlink_to(outside.parent)
    assert read_verdict(run_dir).reason == NOT_RECORDED


def test_unexpected_error_is_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    読む途中の思わないエラー (RecursionError など) を判定できないにする
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    None
    """
    run_dir = tmp_path / "run"
    write_evaluation(run_dir, "trivial_test", [BAD_ROW])

    def deep(*_: Any) -> None:
        raise RecursionError

    monkeypatch.setattr(verdict_files, "load_evaluations", deep)
    assert read_verdict(run_dir).reason == UNREADABLE
