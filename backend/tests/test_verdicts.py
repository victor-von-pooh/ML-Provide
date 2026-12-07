"""
判定のテスト. 計算と文のテスト (test_binomial_tails から
test_verdict_reported_rival) は ML-Dashboard の backend/tests/test_verdict.py
と同じ入力と期待にし, 2 つのコピーが食い違わないことを確かめる
"""

import json
import os
import shutil
from pathlib import Path
from typing import Any

import pytest

from ml_provide import verdicts
from ml_provide.verdicts import (
    BAD_SHAPE,
    MAX_EVALUATION_BYTES,
    MAX_ROWS,
    NO_DIFFERENCE,
    NO_ROWS,
    NOT_RECORDED,
    TOO_LARGE,
    UNREADABLE,
    Evaluation,
    binomial_tails,
    chance_line,
    chance_text,
    judge_classification,
    judge_regression,
    read_verdict,
    verdict_from_row,
    verdict_of,
)


def table(
    name: str, split: str, rows: list[dict[str, Any]]
) -> Evaluation:
    """
    判定に渡す評価を作る関数

    Parameters
    ----------
    name: str
        評価の名前
    split: str
        分割
    rows: list[dict[str, Any]]
        表の行

    Returns
    ----------
    evaluation: Evaluation
        表の評価
    """
    evaluation = Evaluation(
        name=name, split=split, kind="table",
        columns=list(rows[0]) if rows else [], rows=rows,
        total_rows=len(rows)
    )

    return evaluation


def test_binomial_tails() -> None:
    """
    二項分布の片側の確率を正確な値と比べる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 12 行で 5 回当たる (相手 0.75) の下回る側と, 8 回の両側
    upper, lower = binomial_tails(5, 12, 0.75)
    assert lower == pytest.approx(0.0142527818679, rel=1e-9)
    assert upper == pytest.approx(1 - binomial_tails(4, 12, 0.75)[1])
    assert binomial_tails(8, 12, 0.75)[1] == pytest.approx(
        0.3512213826179, rel=1e-9
    )

    # 端の当たりの数と確率 (0 と 1)
    assert binomial_tails(0, 10, 0.5) == pytest.approx((1.0, 0.5 ** 10))
    assert binomial_tails(10, 10, 0.5) == pytest.approx((0.5 ** 10, 1.0))
    assert binomial_tails(3, 10, 1.0) == (1.0, 0.0)
    assert binomial_tails(10, 10, 1.0) == (1.0, 1.0)
    assert binomial_tails(0, 10, 0.0) == (1.0, 1.0)
    assert binomial_tails(1, 10, 0.0)[0] == 0.0

    # 行が多くても桁が落ちない
    upper, lower = binomial_tails(5100, 10000, 0.5)
    assert 0.0 < upper < 0.03
    assert lower > 0.97


@pytest.mark.parametrize(("p", "text"), [
    (1.0, "1 回に 1 回ほど"),
    (0.6, "2 回に 1 回ほど"),
    (0.35, "3 回に 1 回ほど"),
    (0.0142, "50 回に 1 回ほど"),
    (0.009, "100 回に 1 回ほど"),
    (0.002, "1000 回に 1 回ほど"),
    (0.001, "1000 回に 1 回ほど"),
    (0.0009, "1000 回に 1 回もない"),
    (0.0, "1000 回に 1 回もない"),
])
def test_chance_text(p: float, text: str) -> None:
    """
    偶然で起きる見込みの言い方を確かめる関数

    Parameters
    ----------
    p: float
        片側の確率
    text: str
        期待する文

    Returns
    ----------
    None
    """
    assert chance_text(p) == text


def test_classification_levels() -> None:
    """
    分類の赤, 黄, 緑と文を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 赤: 12 行で 5 回, いつも no で 9 回
    bad = judge_classification(12, 5, 9, "valid", "no")
    assert bad.level == "bad"
    assert bad.title == "比べる相手を明らかに下回りました"
    assert bad.text == (
        "検証用の 12 行で正解率 41.7% (5/12)。いつも「no」と答えるだけで "
        "75.0% 当たります。"
    )
    assert bad.chance == "この差が偶然で起きる見込み: 50 回に 1 回ほど。"
    assert bad.split == "valid" and bad.rows == 12

    # 黄: 8 回 (下回るが偶然の範囲)
    unclear = judge_classification(12, 8, 9, "test", "no")
    assert unclear.level == "unclear"
    assert unclear.text == (
        "テスト用の 12 行で正解率 66.7% (8/12)。いつも「no」と答える場合は "
        "75.0% です。"
    )
    assert unclear.chance == "この差が偶然で起きる見込み: 3 回に 1 回ほど。"

    # 緑: 120 行で 102 回 (答えが分からなければ一般の言い方)
    good = judge_classification(120, 102, 90, "test")
    assert good.level == "good"
    assert good.text == (
        "テスト用の 120 行で正解率 85.0% (102/120)。いつも一番多い答えを"
        "返す場合 (75.0%) を上回りました。"
    )


def test_classification_edges() -> None:
    """
    分類の境目 (境の値, 行 0, 相手が全て当たる) を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 20 行, 相手 0.5: 15 回は P(X >= 15) = 0.0207 で緑, 14 回は 0.0577 で黄
    assert judge_classification(20, 15, 10, "test").level == "good"
    assert judge_classification(20, 14, 10, "test").level == "unclear"
    assert judge_classification(20, 5, 10, "test").level == "bad"
    assert judge_classification(20, 6, 10, "test").level == "unclear"

    # 行が 0
    empty = judge_classification(0, 0, 0, "test")
    assert empty.level == "unknown" and empty.reason == NO_ROWS
    assert empty.text is None and empty.chance is None

    # 相手が全て当たる (p0 = 1): 1 つでも外せば赤, 全て当てれば黄
    assert judge_classification(10, 9, 10, "test").level == "bad"
    assert judge_classification(10, 10, 10, "test").level == "unclear"

    # 相手が全て外す (p0 = 0): 1 つ当てれば緑, 0 なら黄
    assert judge_classification(10, 1, 0, "test").level == "good"
    assert judge_classification(10, 0, 0, "test").level == "unclear"


def test_regression_levels() -> None:
    """
    回帰の符号検定の判定と境目を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 差のある 20 行のうち 15 行で良ければ緑, 5 行なら赤, 10 行なら黄
    good = judge_regression(22, 15, 5, "test", "12.3")
    assert good.level == "good"
    assert good.text == (
        "テスト用の 22 行のうち、いつも平均 (12.3) を返す場合より誤差が"
        "小さい行が 15 行、大きい行が 5 行でした。"
    )
    assert judge_regression(20, 5, 15, "valid").level == "bad"
    assert judge_regression(20, 10, 10, "valid").level == "unclear"

    # 半分以上の確率は回数にせず, よく起きることの文
    even = judge_regression(20, 10, 10, "valid")
    assert even.chance == "この差は偶然でもよく起きます。"
    same = judge_classification(12, 9, 9, "test")
    assert same.chance == "この差は偶然でもよく起きます。"
    assert chance_line(0.4999) == "この差が偶然で起きる見込み: 2 回に 1 回ほど。"
    assert chance_line(0.5) == "この差は偶然でもよく起きます。"

    # 行が 0 と, 全ての行で差が無い
    assert judge_regression(0, 0, 0, "test").reason == NO_ROWS
    assert judge_regression(5, 0, 0, "test").reason == NO_DIFFERENCE



def test_too_many_rows() -> None:
    """
    行の数の上限 (ちょうど上限は判定し, 超えれば大きすぎる) を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # ちょうど上限の行は判定する
    at_limit = judge_classification(MAX_ROWS, MAX_ROWS // 2, MAX_ROWS // 2,
                                    "test")
    assert at_limit.level == "unclear"

    # 上限を超える行は分類も回帰も判定しない
    over = judge_classification(MAX_ROWS + 1, 0, 0, "test")
    assert over.level == "unknown" and over.reason == TOO_LARGE
    assert judge_regression(MAX_ROWS + 1, 1, 0, "test").reason == TOO_LARGE

    # 極端に大きい数 (lgamma が溢れる大きさ) も評価の行から判定しない
    huge = 10 ** 400
    rows = (
        {"rows": huge, "correct": 1, "trivial_correct": 1},
        {"rows": huge, "correct": huge, "trivial_correct": 1},
        {"rows": huge, "better_rows": huge, "worse_rows": 0},
    )
    for row in rows:
        assert verdict_from_row(row, "test").reason == TOO_LARGE

def test_verdict_from_rows() -> None:
    """
    評価の 1 行の形の確認と, 分類と回帰の見分けを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 分類と回帰 (数は整数の値の float も受け付ける)
    row = {"rows": 12.0, "correct": 5, "trivial_correct": 9,
           "trivial_answer": "no"}
    assert verdict_from_row(row, "test").level == "bad"
    row = {"rows": 20, "better_rows": 15, "worse_rows": 5,
           "trivial_answer": 12.3456}
    verdict = verdict_from_row(row, "test")
    assert verdict.level == "good" and "(12.35)" in (verdict.text or "")

    # 形の違う数 (無い, 負, 小数, 真偽値, 行より多い)
    for bad in (
        {"correct": 5, "trivial_correct": 9},
        {"rows": 12, "correct": -1, "trivial_correct": 9},
        {"rows": 12, "correct": 5.5, "trivial_correct": 9},
        {"rows": 12, "correct": True, "trivial_correct": 9},
        {"rows": 12, "correct": 13, "trivial_correct": 9},
        {"rows": 12, "correct": 5},
        {"rows": 12, "better_rows": 8, "worse_rows": 5},
        {"rows": 12},
    ):
        assert verdict_from_row(bad, "test").reason == BAD_SHAPE


def test_verdict_split_choice() -> None:
    """
    テスト用を先に, 無ければ検証用を使い, 学習用では判定しないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    test = table("trivial_test", "test",
                 [{"rows": 12, "correct": 8, "trivial_correct": 9}])
    valid = table("trivial_valid", "valid",
                  [{"rows": 12, "correct": 5, "trivial_correct": 9}])
    assert verdict_of([valid, test]).split == "test"
    assert verdict_of([valid]).split == "valid"

    # 名前と分割の合わない評価と, 学習用だけは判定しない
    train = table("trivial_train", "train",
                  [{"rows": 12, "correct": 12, "trivial_correct": 9}])
    wrong = table("trivial_test", "train",
                  [{"rows": 12, "correct": 12, "trivial_correct": 9}])
    assert verdict_of([train, wrong]).reason == NOT_RECORDED
    assert verdict_of([]).reason == NOT_RECORDED



def test_verdict_hardest_rival() -> None:
    """
    比べる相手が幾つかあれば, 最も手強い相手との判定を出し, 相手の名前と
    比べた相手の数を文に書くことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 0 の多い値: 平均より良く見えても, いつも 0 より悪い
    rows = [
        {"rows": 400, "better_rows": 300, "worse_rows": 100,
         "trivial_answer": 4.615},
        {"rows": 400, "better_rows": 120, "worse_rows": 260,
         "trivial_answer": 0.0, "trivial_name": "いつも 0 を返す場合"},
        {"rows": 400, "better_rows": 150, "worse_rows": 200,
         "trivial_answer": 0.5,
         "trivial_name": "いつも中央値 (0.5) を返す場合"},
    ]
    verdict = verdict_of([table("trivial_test", "test", rows)])
    assert verdict.level == "bad"
    assert "のうち、いつも 0 を返す場合より誤差が小さい行が 120 行" in (
        verdict.text or ""
    )
    assert "比べた 3 つの相手のうち、最も手強い相手と比べた結果です。" in (
        verdict.text or ""
    )

    # 分類で名前のある相手 (今のやり方) が手強い
    rows = [
        {"rows": 100, "correct": 90, "trivial_correct": 70,
         "trivial_answer": "no"},
        {"rows": 100, "correct": 90, "trivial_correct": 88,
         "trivial_name": "今のやり方 (前の日と同じ)"},
    ]
    verdict = verdict_of([table("trivial_test", "test", rows)])
    assert verdict.level == "unclear"
    assert "今のやり方 (前の日と同じ)は 88.0% です。" in (verdict.text or "")

    # 判定できない行は飛ばし, 1 つしか判定できなければ数を添えない
    rows = [{"rows": 12}, {"rows": 20, "better_rows": 15, "worse_rows": 5}]
    verdict = verdict_of([table("trivial_test", "test", rows)])
    assert verdict.level == "good"
    assert "比べた" not in (verdict.text or "")
    assert verdict_of(
        [table("trivial_test", "test", [{"rows": 12}])]
    ).reason == BAD_SHAPE


def test_verdict_reported_rival() -> None:
    """
    問題で答えた今のやり方の値 (別のデータで数えた値) の相手に負けた
    モデルを, いつも一番多い答えに勝っていても良いと判定しないことを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    # 分類: いつも一番多い答え (33.3%) には勝つが, 今のやり方 (97%) に負ける
    rows = [
        {"rows": 45, "correct": 29, "trivial_correct": 15,
         "trivial_answer": "sneaker"},
        {"rows": 45, "correct": 29, "trivial_rate": 0.97,
         "trivial_name": "今のやり方"},
    ]
    verdict = verdict_of([table("trivial_test", "test", rows)])
    assert verdict.level == "bad"
    assert verdict.text == (
        "テスト用の 45 行で正解率 64.4% (29/45)。今のやり方でも 97.0% "
        "当たります。今のやり方の値は別のデータで数えたので、目安です。"
        "比べた 2 つの相手のうち、最も手強い相手と比べた結果です。"
    )

    # 分類: 今のやり方の値を上回れば, 文に目安であることを添えて緑
    verdict = verdict_from_row(
        {"rows": 200, "correct": 190, "trivial_rate": 0.85,
         "trivial_name": "今のやり方"}, "test"
    )
    assert verdict.level == "good"
    assert verdict.text is not None
    assert verdict.text.endswith("目安です。")

    # 回帰: 誤差の大小だけで決め, 確率は求めない
    rows = [
        {"rows": 50, "better_rows": 40, "worse_rows": 10},
        {"rows": 50, "error": 12.0, "trivial_error": 8.0,
         "error_name": "平均絶対誤差", "trivial_name": "今のやり方"},
    ]
    verdict = verdict_of([table("trivial_test", "test", rows)])
    assert verdict.level == "bad"
    assert verdict.title == "比べる相手を下回りました"
    assert verdict.p_value is None
    assert verdict.text is not None
    assert verdict.text.startswith(
        "テスト用の 50 行で平均絶対誤差 12。今のやり方 (8) より小さく"
        "なっていません。"
    )
    rows[1]["error"] = 5.0
    assert verdict_of([table("trivial_test", "test", rows)]).level == "good"

    # 形の違う値 (割合が 1 を超える, 負の誤差) は判定しない
    for row in (
        {"rows": 10, "correct": 5, "trivial_rate": 1.5},
        {"rows": 10, "error": -1.0, "trivial_error": 2.0},
    ):
        assert verdict_from_row(row, "test").reason == BAD_SHAPE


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

    monkeypatch.setattr(verdicts, "load_evaluations", deep)
    assert read_verdict(run_dir).reason == UNREADABLE
