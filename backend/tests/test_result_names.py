from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from ml_found import write_experiment_name
from test_api import client, create, write_project  # noqa: F401
from test_result_verdicts import predict

from ml_provide import result_names
from ml_provide.result_names import (
    changes_between,
    clean_title,
    data_text,
    has_parts,
    hint_of,
    run_label,
    same_target,
    target_text,
    title_hints,
    trained_of,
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
        "2 段目「傘」に rain の列を足した",
        "推論するデータを別のフォルダの new.csv にした",
        "読み方を変えた",
        "最終の答えの決め方を変えた",
    ]
    # 列が同じで推論パッケージが違う段と, 別の名前のファイル
    other = chained("p", "2", ["c"], bundle="b2", source="/d/old.csv")
    assert changes_between(before, other) == [
        "2 段目「傘」の推論パッケージを 傘 b2 にした",
        "推論するデータを old.csv にした",
    ]
    # 3 つ以上の列と, 学習のときの読み方に戻したとき
    many = chained("p", "3", ["c", "x", "y", "z"])
    assert changes_between(before, many)[0] == (
        "2 段目「傘」に x ほか 2 つの列を足した"
    )
    assert changes_between(
        {**before, "options": {"header_row": 1}}, before
    ) == ["読み方を学習のときと同じにした"]
    # 列が分からない前の結果は列を比べない
    unknown = chained("p", "0", ["c"])
    unknown["chain"]["parts"][1].pop("columns")  # type: ignore[index]
    assert changes_between(unknown, before) == []
    # 見逃しの損と空振りの損は値を書く
    costly = {**before, "decision": {"decision": {
        "type": "triage", "miss_cost": 5, "false_alarm_cost": 1.0,
    }}}
    cheap = {**before, "decision": {"decision": {
        "type": "triage", "miss_cost": 2, "false_alarm_cost": 1.0,
    }}}
    assert changes_between(costly, cheap) == ["見逃しの損を 5 から 2 にした"]


def test_unused_answer_is_not_a_change() -> None:
    """
    前のバージョンが使った列に数えて残した正解の列を, 同じ推論パッケージの
    新しい結果との違いに数えないことを確かめる関数

    Returns
    ----------
    None
    """
    before = chained("p", "1", ["c", "rain", "label"])
    after = chained("p", "2", ["c", "rain"])
    after["chain"]["parts"][1]["trained"] = {  # type: ignore[index]
        "target": ["label"]
    }
    assert changes_between(before, after) == []
    # 正解でない列と, 作り直した推論パッケージの列は今までどおり言う
    after["chain"]["parts"][1]["columns"] = ["c"]  # type: ignore[index]
    assert changes_between(before, after) == [
        "2 段目「傘」から rain の列を外した"
    ]
    after["chain"]["parts"][1]["bundle_id"] = "b2"  # type: ignore[index]
    assert changes_between(before, after) == [
        "2 段目「傘」から rain、label の列を外した"
    ]


def test_stage_changes() -> None:
    """
    足した段と外した段を, 段ごとの使った列の前に言うことを確かめる関数

    Returns
    ----------
    None
    """
    before = chained("p", "1", ["c"])
    # 段を足した結果. 足した段は他の項目で比べない
    added = chained("p", "2", ["c", "cloud"], bundle="b2")
    added["chain"]["parts"].insert(  # type: ignore[index]
        1, {"id": "雲", "bundle_id": "k", "bundle": "雲", "columns": ["a"]}
    )
    assert changes_between(before, added) == [
        "2 段目「雲」を足した", "3 段目「傘」に cloud の列を足した",
    ]
    assert title_hints(
        [("r1", before), ("r2", added)]
    ) == {"r2": "2 段目「雲」を足した、3 段目「傘」に cloud の列を足した"}
    # 段を外した結果
    assert changes_between(added, before) == [
        "2 段目「雲」を外した", "2 段目「傘」から cloud の列を外した",
    ]
    later = {**before, "created_at": "3"}
    assert title_hints(
        [("r2", added), ("r3", later)]
    ) == {"r3": "2 段目「雲」を外した、2 段目「傘」から cloud の列を外した"}
    # 段が同じ結果は段の違いを言わない
    same = chained("p", "2", ["c"])
    assert changes_between(before, same) == []
    assert title_hints([("r1", before), ("r2", same)]) == {"r2": None}
    # 足した段は今の結果の順, 外した段は前の結果の順で後ろに並べる
    swapped = chained("p", "2", ["c"])
    swapped["chain"]["parts"][0] = {  # type: ignore[index]
        "id": "気温", "bundle_id": "t", "bundle": "気温", "columns": ["a"],
    }
    assert changes_between(before, swapped) == [
        "1 段目「気温」を足した", "1 段目「天気」を外した",
    ]
    # 段をつないでいない結果とは, 段の違いを言わない
    single = {"created_at": "0", "source": "/d/new.csv"}
    assert changes_between(single, before) == []
    assert changes_between(before, single) == []
    assert changes_between(single, {**single, "created_at": "1"}) == []
    assert changes_between(
        {"chain": {"problem_id": "p"}}, before
    ) == []


def dataset_info(
    value: object, rows: int = 100, name: str = "tokyo.csv",
    **options: object
) -> dict[str, object]:
    """
    推論パッケージにコピーしたデータセットの説明を作る関数

    Parameters
    ----------
    value: object
        umbrella を 1 にする rain の下限
    rows: int = 100
        学習の行の数 (学習と検証に分ける)
    name: str = "tokyo.csv"
        元のファイルの名前
    **options: object
        足す読み方の設定

    Returns
    ----------
    info: dict[str, object]
        dataset.yaml の中身
    """
    info = {
        "target": "umbrella",
        "splits": {"train": {"rows": rows - 10}, "valid": {"rows": 10}},
        "source": {"name": name, "loader": "csv", "options": {
            "header_row": 3, **options,
            "derive": [{"name": "umbrella", "column": "rain",
                        "compare": ">=", "value": value}],
        }},
    }

    return info


def with_trained(
    meta: dict[str, object], info: dict[str, object]
) -> dict[str, object]:
    """
    傘の段に学習のときの記録を足す関数

    Parameters
    ----------
    meta: dict[str, object]
        result.yaml の中身
    info: dict[str, object]
        傘の段のデータセットの説明

    Returns
    ----------
    meta: dict[str, object]
        記録を足した中身 (元は書き換えない)
    """
    chain = dict(meta["chain"])  # type: ignore[call-overload]
    parts = [dict(part) for part in chain["parts"]]
    parts[1]["trained"] = trained_of(info)
    meta = {**meta, "chain": {**chain, "parts": parts}}

    return meta


def test_trained_changes() -> None:
    """
    学習のときの目的変数の作り方, 読み方, 学習のデータの違いを先に言い,
    その段の推論パッケージの違いを言わないことを確かめる関数

    Returns
    ----------
    None
    """
    info = dataset_info("1")
    trained = trained_of(info)
    assert trained == {
        "target": ["umbrella"],
        "reading": {"loader": "csv", "options": info["source"][  # type: ignore[index]
            "options"
        ]},
        "data": {"name": "tokyo.csv", "rows": 100},
    }
    assert target_text(trained) == "umbrella (rain が 1 以上)"
    assert data_text(trained) == "tokyo.csv (100 行)"
    # 読み方の無い説明 (表でない推論パッケージなど) は分からない
    assert trained_of({}) == {"target": None, "reading": None, "data": None}

    # 傘の決め方を 1 mm から 5 mm にした (推論パッケージも替わる)
    before = with_trained(chained("p", "1", ["c"]), info)
    after = with_trained(
        chained("p", "2", ["c"], bundle="b2"), dataset_info(5)
    )
    assert changes_between(before, after) == [
        "2 段目「傘」で、umbrella の作り方を、rain が 1 以上から 5 以上に変えた",
    ]
    assert same_target([before, after]) is False
    assert same_target([before, before]) is True
    # 記録の無い前の結果があれば分からない
    assert same_target([before, chained("p", "0", ["c"])]) is None

    # 年数と他の読み方を変えた (目的変数の作り方は同じ)
    longer = with_trained(
        chained("p", "3", ["c"], bundle="b3"),
        dataset_info("1", rows=300, data_start=4),
    )
    assert changes_between(before, longer) == [
        "2 段目「傘」で、データの読み方を変えた",
        "2 段目「傘」で、学習のデータを 100 行から 300 行にした",
    ]
    assert same_target([before, longer]) is True
    elsewhere = with_trained(
        chained("p", "4", ["c"], bundle="b4"),
        dataset_info("1", name="sapporo.csv"),
    )
    assert changes_between(before, elsewhere) == [
        "2 段目「傘」で、学習のデータを sapporo.csv (100 行) にした",
    ]
    # 目的変数の列が替わった
    renamed = trained_of({**dataset_info("1"), "target": "rainy"})
    other = with_trained(chained("p", "5", ["c"], bundle="b5"), {})
    other["chain"]["parts"][1]["trained"] = renamed  # type: ignore[index]
    assert changes_between(before, other)[0] == (
        "2 段目「傘」で、目的変数を umbrella から rainy にした"
    )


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
    assert hints == {"r3": "2 段目「傘」に rain の列を足した"}


def test_has_parts_empty() -> None:
    """
    段の並びが空の結果を, 段の並びが無い結果と同じに扱うことを確かめる関数
    """
    assert has_parts({"chain": {"parts": [{"id": "天気"}]}})
    assert not has_parts({"chain": {"parts": []}})
    assert not has_parts({"chain": {}})
    assert not has_parts({})


def test_experiment_name_hint(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    学習・評価の段階で実験に付けた名前が, その実験の推論パッケージで推論した
    結果の名前の案になり, 名前が無い, 読めない, たどれないときは案を
    出さないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    # 名前の無い実験の結果には案を出さない
    paths = write_project(tmp_path / "project")
    (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
    bundle = create(client, paths)
    first = predict(client, bundle["id"], paths["csv"])
    second = predict(client, bundle["id"], paths["csv"])
    one = client.get(f"/api/results/{first['id']}").json()
    assert one["title_hint"] is None and one["title_hint_source"] is None

    # 名前を付けると, 前に推論した結果も含めて, 結果の画面, 一覧, 比べの
    # 画面でその名前が案になる (推論パッケージを作った後に付けた名前も読む)
    write_experiment_name(paths["run"], "rain の列を足した")
    one = client.get(f"/api/results/{first['id']}").json()
    assert one["title_hint"] == "rain の列を足した"
    assert one["title_hint_source"] == "experiment"
    listed = client.get(f"/api/results?bundle={bundle['id']}").json()
    assert [item["title_hint"] for item in listed] == ["rain の列を足した"] * 2
    compare = client.get(
        f"/api/results/compare?ids={first['id']},{second['id']}"
    ).json()
    assert [view["title_hint_source"] for view in compare["results"]] == [
        "experiment", "experiment"
    ]

    # 名前を付け直すと新しい名前. 結果の名前の上限 (60 文字) に収める
    write_experiment_name(paths["run"], "あ" * 80)
    hint = client.get(f"/api/results/{first['id']}").json()["title_hint"]
    assert hint == "あ" * 59 + "…"

    # 結果に名前を付けたら案を出さない
    client.put(f"/api/results/{first['id']}/title", json={"title": "雨"})
    named = client.get(f"/api/results/{first['id']}").json()
    assert named["title"] == "雨" and named["title_hint"] is None

    # 読めない名前のファイルと, 名前を外した実験は案を出さない
    (paths["run"] / "name.yaml").write_text("title: [", encoding="utf-8")
    one = client.get(f"/api/results/{second['id']}").json()
    assert one["title_hint"] is None
    write_experiment_name(paths["run"], None)
    assert client.get(
        f"/api/results/{second['id']}"
    ).json()["title_hint"] is None

    # 元の実験をたどれない推論パッケージ (保存場所で作ったもの) の結果は
    # 案を出さない
    loose_paths = write_project(tmp_path / "loose")
    loose = predict(client, create(client, loose_paths)["id"],
                    loose_paths["csv"])
    write_experiment_name(loose_paths["run"], "使わない名前")
    found = client.get(f"/api/results/{loose['id']}").json()
    assert found["experiment_verdict"]["level"] == "unknown"
    assert found["title_hint"] is None


def test_experiment_name_read_once(
    tmp_path: Path, client: TestClient,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    結果の一覧で, 同じ実験の名前のファイルは実験ごとに 1 回だけ読むことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    client: TestClient
        クライアント
    monkeypatch: pytest.MonkeyPatch
        名前を読む関数の差し替え

    Returns
    ----------
    None
    """
    # 2 つの実験から 3 つずつ推論した結果
    bundles = []
    for name in ("one", "two"):
        paths = write_project(tmp_path / name)
        (paths["run"] / "run.json").write_text("{}", encoding="utf-8")
        write_experiment_name(paths["run"], f"{name} の実験")
        bundle = create(client, paths)
        for _ in range(3):
            predict(client, bundle["id"], paths["csv"])
        bundles.append(bundle)

    # 読んだ実験の場所を数える (名前は元の関数で読む)
    original = result_names.read_experiment_name
    calls: list[str] = []

    def counted(run_dir: Path) -> object:
        calls.append(str(run_dir))
        return original(run_dir)

    monkeypatch.setattr(result_names, "read_experiment_name", counted)
    listed = client.get("/api/results").json()
    assert sorted(item["title_hint"] for item in listed) == (
        ["one の実験"] * 3 + ["two の実験"] * 3
    )
    assert len(calls) == 2
    assert len(set(calls)) == 2
