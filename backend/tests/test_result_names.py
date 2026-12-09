from pathlib import Path

from ml_provide.result_names import (
    changes_between,
    clean_title,
    hint_of,
    run_label,
    title_hints,
)


def chained(
    problem: str, created: str, columns: list[str], bundle: str = "b1",
    source: str = "/d/new.csv", **extra: object
) -> dict[str, object]:
    """
    段をつないだ結果の result.yaml の中身を作る関数

    Parameters
    ----------
    problem: str
        問題の識別子
    created: str
        推論した時刻
    columns: list[str]
        傘の段の使った列
    bundle: str = "b1"
        傘の段の推論パッケージの id
    source: str = "/d/new.csv"
        推論するデータの場所
    **extra: object
        足す項目

    Returns
    ----------
    meta: dict[str, object]
        result.yaml の中身
    """
    meta = {
        "created_at": created, "source": source,
        "chain": {"problem_id": problem, "parts": [
            {"id": "天気", "bundle_id": "w", "bundle": "天気",
             "columns": ["a", "b"]},
            {"id": "傘", "bundle_id": bundle, "bundle": f"傘 {bundle}",
             "columns": columns},
        ]},
        **extra,
    }

    return meta


def test_clean_title() -> None:
    """
    名前の空白を整えることを確かめる関数

    Returns
    ----------
    None
    """
    assert clean_title("  rain を\n足した  ") == "rain を 足した"
    assert clean_title("   ") == ""
    # 見えない文字 (ゼロ幅の空白, BOM, 書く向きの制御, 制御文字) は除き,
    # 改行とタブは空白にする
    assert clean_title("\ufeffrain\u200b を\u202e\t足した\x00") == (
        "rain を 足した"
    )
    assert clean_title("\u200b \u2066") == ""


def test_run_label() -> None:
    """
    元の実験の場所を出力先からの場所にすることを確かめる関数

    Returns
    ----------
    None
    """
    assert run_label(Path("/p/outputs/exp/2026-01-01/09-00-00")) == (
        "exp/2026-01-01/09-00-00"
    )
    assert run_label(Path("/somewhere/run")) == "run"


def test_changes_between() -> None:
    """
    違いを決まった順に並べ, 列の変わった段の推論パッケージを言わない
    ことを確かめる関数

    Returns
    ----------
    None
    """
    before = chained("p", "1", ["c"])
    after = chained(
        "p", "2", ["c", "rain"], bundle="b2", source="/e/new.csv",
        options={"header_row": 2}, decision={"decision": {"type": "triage"}},
    )
    assert changes_between(before, after) == [
        "「傘」の段に rain の列を足した",
        "推論するデータを別のフォルダの new.csv にした",
        "読み方を変えた",
        "最終の答えの決め方を変えた",
    ]
    # 列が同じで推論パッケージが違う段と, 別の名前のファイル
    other = chained("p", "2", ["c"], bundle="b2", source="/d/old.csv")
    assert changes_between(before, other) == [
        "「傘」の段の推論パッケージを 傘 b2 にした",
        "推論するデータを old.csv にした",
    ]
    # 3 つ以上の列と, 学習のときの読み方に戻したとき
    many = chained("p", "3", ["c", "x", "y", "z"])
    assert changes_between(before, many)[0] == (
        "「傘」の段に x ほか 2 つの列を足した"
    )
    assert changes_between(
        {**before, "options": {"header_row": 1}}, before
    ) == ["読み方を学習のときと同じにした"]
    # 列が分からない前の結果は列を比べない
    unknown = chained("p", "0", ["c"])
    unknown["chain"]["parts"][1].pop("columns")  # type: ignore[index]
    assert changes_between(unknown, before) == []


def test_hint_of() -> None:
    """
    名前の案を 2 つまでつなぎ, 60 文字に収めることを確かめる関数

    Returns
    ----------
    None
    """
    assert hint_of([]) is None
    assert hint_of(["a", "b", "c"]) == "a、b"
    assert hint_of(["a" * 40, "b" * 30]) == "a" * 40
    long = hint_of(["a" * 70])
    assert long is not None and len(long) == 60 and long.endswith("…")


def test_title_hints() -> None:
    """
    名前の案が同じ問題の直前の結果から作られることを確かめる関数

    Returns
    ----------
    None
    """
    entries = [
        ("r3", chained("p", "2026-01-03", ["c", "rain"])),
        ("q1", chained("q", "2026-01-02", ["c", "rain"])),
        ("r1", chained("p", "2026-01-01", ["c"])),
        ("r2", chained("p", "2026-01-02", ["c"], title="名前あり")),
        ("single", {"created_at": "2026-01-04"}),
    ]
    hints = title_hints(entries)  # type: ignore[arg-type]
    assert hints == {"r3": "「傘」の段に rain の列を足した"}
