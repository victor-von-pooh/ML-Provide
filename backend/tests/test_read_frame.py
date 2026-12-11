from pathlib import Path
from typing import Any

import ml_inference
import numpy as np
import pandas as pd
import pytest
import yaml
from fastapi.testclient import TestClient

from ml_provide.api import NewerResult, read_frame, read_meta
from ml_provide.app import create_app

# テストで使うトークン
TOKEN = "test-token"

# 数と文字の混ざる元の列の値 (数に見える文字と空の欄も)
MIXED = [1, "a", 2.5, "007", None, "12"]


def values(column: pd.Series) -> list[Any]:
    """
    列の値を, 欠けを None にした並びで返す関数

    Parameters
    ----------
    column: pd.Series
        表の列

    Returns
    ----------
    values: list[Any]
        値の並び (欠けは None)
    """
    # 欠けの種類 (NaN, None, NA) の違いを除いて比べるため
    found = [None if pd.isna(v) else v for v in column.astype(object)]

    return found


def write(place: Path, frame: pd.DataFrame, **meta: Any) -> dict[str, Any]:
    """
    ML-Inference の write_result で結果を書き, result.yaml の中身を返す
    関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    frame: pd.DataFrame
        予測の表
    **meta: Any
        result.yaml に残す項目

    Returns
    ----------
    meta: dict[str, Any]
        書いた result.yaml の中身
    """
    ml_inference.write_result({**meta, "frame": frame}, place)
    written: dict[str, Any] = yaml.safe_load(
        (place / "result.yaml").read_text(encoding="utf-8")
    )

    return written


def write_old(
    place: Path, csv: str, meta: dict[str, Any]
) -> dict[str, Any]:
    """
    列の型を持たない古い結果 (バージョン 1 と 2) をそのまま書く関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    csv: str
        predictions.csv の中身
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    meta: dict[str, Any]
        書いた result.yaml の中身
    """
    place.mkdir(parents=True)
    (place / "predictions.csv").write_text(csv, encoding="utf-8-sig")
    (place / "result.yaml").write_text(yaml.safe_dump(meta), encoding="utf-8")

    return meta


def test_number_categories(tmp_path: Path) -> None:
    """
    数の種類の値の列は, 欠けた行の有無に依らず文字で読むことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 欠けた行があると ML-Inference は種類の列の型を integer で残す
    columns = [{"name": "shop", "type": "category", "categories": 2}]
    frame = pd.DataFrame({
        "sample": [0, 1, 2], "status": ["ok", "skipped", "ok"],
        "reason": [None, "予測の値を表に戻せません", None],
        "shop": pd.array([1, None, 2], dtype="Int64"),
    })
    meta = write(tmp_path / "gap", frame, output_form="table",
                 table_columns=columns)
    assert meta["column_types"]["shop"] == "integer"
    assert values(read_frame(tmp_path / "gap", meta)["shop"]) == [
        "1", None, "2"
    ]

    # 欠けの無い同じ列も文字
    full = frame.assign(status="ok", reason=None,
                        shop=pd.array([1, 2, 2], dtype="Int64"))
    meta = write(tmp_path / "full", full, output_form="table",
                 table_columns=columns)
    assert values(read_frame(tmp_path / "full", meta)["shop"]) == [
        "1", "2", "2"
    ]


def test_missing_like_labels(tmp_path: Path) -> None:
    """
    分類の結果のラベルの NA, None, null を欠損にせず文字のまま読み,
    空の欄だけを欠損にすることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({
        "status": ["ok"] * 4 + ["skipped"],
        "reason": [None] * 4 + ["列 a を数にできません"],
        "label": ["NA", "None", "null", "良", None],
        "prediction": ["NA", "None", "null", "1", None],
        "decision": [None] * 4 + ["予測なし"],
    })
    meta = write(tmp_path / "labels", frame, task="classification",
                 classes=["1", "NA", "None", "null", "良"])
    read = read_frame(tmp_path / "labels", meta)
    assert values(read["label"]) == ["NA", "None", "null", "良", None]
    assert values(read["prediction"]) == ["NA", "None", "null", "1", None]
    assert list(read["reason"]) == ["", "", "", "", "列 a を数にできません"]
    assert list(read["decision"]) == ["", "", "", "", "予測なし"]


def test_regression_predictions(tmp_path: Path) -> None:
    """
    回帰の結果の予測は小数で, 予測しなかった行は欠損で読むことを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = pd.DataFrame({
        "status": ["ok", "skipped", "ok"],
        "reason": [None, "列 a を数にできません", None],
        "prediction": [1.5, np.nan, 2.0],
        "decision": [None, "予測なし", None],
    })
    meta = write(tmp_path / "values", frame, task="regression")
    read = read_frame(tmp_path / "values", meta)
    assert values(read["prediction"]) == [1.5, None, 2.0]
    assert read["prediction"].dtype == np.float64
    assert list(read["status"]) == ["ok", "skipped", "ok"]


def test_text_predictions(tmp_path: Path) -> None:
    """
    文の出力の予測と番号を文字のまま読み, tokens の列の無い古い結果も
    予測を文字のまま読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # tokens の有る結果 (予測した行の空の文と番号は空の文字)
    csv = "status,reason,prediction,tokens\nok,,5,4\nok,,NA,3 2\nok,,,\n"
    meta = {"format_version": 1, "output_form": "text",
            "task": "classification"}
    write_old(tmp_path / "text", csv, meta)
    read = read_frame(tmp_path / "text", meta)
    assert list(read["prediction"]) == ["5", "NA", ""]
    assert list(read["tokens"]) == ["4", "3 2", ""]

    # tokens の列の無い古い結果 (全ての行が番号 1 つでも数にしない)
    csv = "status,reason,prediction\nok,,5\nok,,07\nok,,\n"
    write_old(tmp_path / "old", csv, meta)
    read = read_frame(tmp_path / "old", meta)
    assert list(read["prediction"]) == ["5", "07", ""]


def test_old_ranking(tmp_path: Path) -> None:
    """
    列の型を持たないバージョン 1 のランキングの結果で, ユーザーと品物を文字,
    順位を欠損を持てる整数で読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    csv = (
        "user,status,reason,rank,item,score,decision\n"
        "001,ok,,1,010,0.9,\n001,ok,,2,020,0.5,\n"
        "002,skipped,知らないユーザー,,,,予測なし\n"
    )
    meta = write_old(tmp_path / "rank", csv,
                     {"format_version": 1, "output_form": "ranking"})
    read = read_frame(tmp_path / "rank", meta)
    assert list(read["user"]) == ["001", "001", "002"]
    assert values(read["item"]) == ["010", "020", None]
    assert str(read["rank"].dtype) == "Int64"
    assert values(read["rank"]) == [1, 2, None]
    assert list(read["reason"]) == ["", "", "知らないユーザー"]


def test_old_artifacts(tmp_path: Path) -> None:
    """
    列の型を持たないバージョン 2 の結果 (配列を artifacts/ に置く) で, 配列の
    相対パスと状態を読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    csv = (
        "status,reason,artifact,decision\n"
        "ok,,artifacts/000000.npy,\nskipped,読めません,,予測なし\n"
    )
    meta = write_old(tmp_path / "arrays", csv, {
        "format_version": 2, "output_form": "vector", "column_output": False,
        "artifacts": {"form": "vector", "directory": "artifacts"},
    })
    read = read_frame(tmp_path / "arrays", meta)
    assert list(read["artifact"]) == ["artifacts/000000.npy", ""]
    assert list(read["status"]) == ["ok", "skipped"]
    assert list(read["reason"]) == ["", "読めません"]
    assert list(read["decision"]) == ["", "予測なし"]


def test_same_as_read_result(tmp_path: Path) -> None:
    """
    画面の都合の列の他は, ML-Inference の read_result と同じ値と型で
    読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 数に見える文字, 欠けた整数, NA に見える文字, 小数, 文の出力の表
    plain = pd.DataFrame({
        "sample": [0, 1, 2], "status": ["ok", "skipped", "ok"],
        "reason": [None, "列 a を数にできません", None],
        "code": ["001", "007", None], "label": ["NA", "null", None],
        "count": pd.array([3, None, 2 ** 60], dtype="Int64"),
        "prediction": [1.5, np.nan, 2.0],
        "decision": [None, "予測なし", None],
    })
    text = pd.DataFrame({
        "status": ["ok", "ok", "skipped"], "reason": [None, None, "長い"],
        "prediction": ["5", "", None], "tokens": ["4", "", None],
    })
    cases = [
        (plain, {"task": "regression"}),
        (text, {"task": "classification", "output_form": "text"}),
    ]
    for number, (frame, extra) in enumerate(cases):
        place = tmp_path / str(number)
        meta = write(place, frame, **extra)
        if number == 0:
            assert meta["column_types"] == {"code": "text",
                                            "count": "integer"}
        read = read_frame(place, meta)
        expected = ml_inference.read_result(place)["frame"]
        assert list(read.columns) == list(expected.columns)
        for name in expected.columns:
            if name in ("status", "reason", "decision"):
                continue
            assert read[name].dtype == expected[name].dtype, name
            assert values(read[name]) == values(expected[name]), name


def test_reads_once(tmp_path: Path, monkeypatch: Any) -> None:
    """
    予測の表を 1 回だけ読むことを確かめる関数 (列の名前だけを読む見出しの
    読みは数えない)

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: Any
        pytest の差し替え

    Returns
    ----------
    None
    """
    # 読み直す列 (状態, 分類の予測, 種類の列, 残した型の列) のある結果
    columns = [
        {"name": "shop", "type": "category", "categories": 2},
        {"name": "units", "type": "number", "integer": True},
    ]
    frame = pd.DataFrame({
        "status": ["ok", "skipped"], "reason": [None, "読めません"],
        "shop": pd.array([1, None], dtype="Int64"),
        "units": pd.array([3, None], dtype="Int64"),
        "prediction": ["1", None], "decision": [None, "予測なし"],
    })
    meta = write(tmp_path / "once", frame, task="classification",
                 output_form="table", table_columns=columns)

    # pandas の CSV の読みのうち, 行まで読むものを数える
    reads: list[Any] = []
    original = pd.read_csv

    def counted(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("nrows") != 0:
            reads.append(Path(args[0] if args
                              else kwargs["filepath_or_buffer"]).name)
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", counted)
    read = read_frame(tmp_path / "once", meta)
    assert reads == ["predictions.csv"]
    assert values(read["shop"]) == ["1", None]
    assert str(read["units"].dtype) == "Int64"
    assert values(read["prediction"]) == ["1", None]


def test_text_like_read_result(tmp_path: Path) -> None:
    """
    出力の形の無い古い文の結果 (tokens あり) と, tokens という列を持つ表の
    出力の結果で, read_result と同じ値で読むことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 出力の形の無い古い文の結果 (予測 07 を数にせず, 空の文は空の文字)
    csv = "status,reason,prediction,tokens\nok,,07,4\nok,,,\n"
    meta = write_old(tmp_path / "text", csv, {"format_version": 1,
                                              "task": "regression"})
    read = read_frame(tmp_path / "text", meta)
    expected = ml_inference.read_result(tmp_path / "text")["frame"]
    assert list(read["prediction"]) == ["07", ""]
    assert list(read["tokens"]) == ["4", ""]
    for name in ("prediction", "tokens"):
        assert values(read[name]) == values(expected[name])

    # tokens という入力の列を持つ表の出力の結果
    columns = [{"name": "tokens", "type": "category", "categories": 2}]
    frame = pd.DataFrame({
        "status": ["ok", "ok"], "reason": [None, None],
        "tokens": ["1", "2"], "prediction": [0.5, 1.5],
    })
    meta = write(tmp_path / "table", frame, task="regression",
                 output_form="table", table_columns=columns)
    read = read_frame(tmp_path / "table", meta)
    expected = ml_inference.read_result(tmp_path / "table")["frame"]
    for name in expected.columns:
        if name in ("status", "reason", "decision"):
            continue
        assert values(read[name]) == values(expected[name]), name


def test_given_types(tmp_path: Path) -> None:
    """
    このアプリが read_result に渡す列の型で, 分類の予測, ランキングのユーザー,
    品物, 順位, 群分けの群の番号と文字の元の列, 表の出力の種類の列を読む
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 分類の数字のクラス (column_types の integer より文字が強い)
    frame = pd.DataFrame({
        "status": ["ok", "ok", "skipped"], "reason": [None, None, "無し"],
        "prediction": pd.array([1, 2, None], dtype="Int64"),
    })
    meta = write(tmp_path / "class", frame, task="classification",
                 classes=["1", "2"])
    assert meta["column_types"]["prediction"] == "integer"
    read = read_frame(tmp_path / "class", meta)
    assert str(read["prediction"].dtype) == "str"
    assert values(read["prediction"]) == ["1", "2", None]

    # ランキングのユーザーと品物は文字, 順位は欠損を持てる整数
    frame = pd.DataFrame({
        "user": [1, 1, 2], "status": ["ok", "ok", "skipped"],
        "reason": [None, None, "知らないユーザー"],
        "rank": pd.array([1, 2, None], dtype="Int64"),
        "item": pd.array([10, 20, None], dtype="Int64"),
        "score": [0.9, 0.5, np.nan],
    })
    meta = write(tmp_path / "rank", frame, output_form="ranking")
    read = read_frame(tmp_path / "rank", meta)
    assert str(read["user"].dtype) == "str"
    assert values(read["user"]) == ["1", "1", "2"]
    assert str(read["item"].dtype) == "str"
    assert values(read["item"]) == ["10", "20", None]
    assert str(read["rank"].dtype) == "Int64"
    assert values(read["rank"]) == [1, 2, None]

    # 群分けの群の番号は欠損を持てる整数, 文字の元の列は文字
    frame = pd.DataFrame({
        "code": ["001", "NA", "010"], "status": ["ok", "ok", "skipped"],
        "reason": [None, None, "読めません"],
        "group": pd.array([0, 1, None], dtype="Int64"),
        "distance": [0.5, 0.25, np.nan],
    })
    meta = write(tmp_path / "group", frame, output_form="cluster",
                 grouping={"texts": ["code"]})
    read = read_frame(tmp_path / "group", meta)
    assert str(read["group"].dtype) == "Int64"
    assert values(read["group"]) == [0, 1, None]
    assert str(read["code"].dtype) == "str"
    assert values(read["code"]) == ["001", "NA", "010"]

    # 表の出力の種類の列は文字, 整数の列は欠損を持てる整数
    columns = [
        {"name": "shop", "type": "category", "categories": 2},
        {"name": "units", "type": "number", "integer": True},
    ]
    frame = pd.DataFrame({
        "status": ["ok", "skipped"], "reason": [None, "読めません"],
        "shop": pd.array([1, None], dtype="Int64"),
        "units": pd.array([3, None], dtype="Int64"),
    })
    meta = write(tmp_path / "table", frame, output_form="table",
                 table_columns=columns)
    read = read_frame(tmp_path / "table", meta)
    assert str(read["shop"].dtype) == "str"
    assert values(read["shop"]) == ["1", None]
    assert str(read["units"].dtype) == "Int64"
    assert values(read["units"]) == [3, None]


def test_mixed_values(tmp_path: Path) -> None:
    """
    数と文字の混ざる元の列を, バージョン 4 の結果から値ごとの型のまま読み,
    結果の画面の予測の表と結論の出し直しでも元の値のまま出すことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 分類の結果の, 混ざる元の列 (数に見える文字 007 と 12 は文字のまま)
    frame = pd.DataFrame({
        "code": pd.Series(MIXED, dtype=object),
        "status": ["ok"] * 5 + ["skipped"],
        "reason": [None] * 5 + ["列 a を数にできません"],
        "prediction": ["x", "y", "x", "y", "x", None],
        "confidence": [0.9, 0.8, 0.7, 0.6, 0.95, None],
    })
    home = tmp_path / "home"
    place = home / "results" / "mixed-1"
    meta = write(place, frame, task="classification", classes=["x", "y"])
    assert meta["format_version"] == 4
    assert meta["column_types"]["code"] == "mixed"
    assert sorted(meta["text_rows"]["code"]) == [3, 5]
    read = read_frame(place, meta)
    assert values(read["code"]) == MIXED
    assert [type(v) for v in values(read["code"])] == [
        int, str, float, str, type(None), str
    ]

    # 結果の画面の予測の表は元の値のまま (数は数, 文字は文字)
    app = create_app(
        data_dir=home, token=TOKEN, allowed_hosts=["testserver"],
        procedures=[]
    )
    client = TestClient(app, headers={"x-provide-token": TOKEN})
    rows = client.get("/api/results/mixed-1/rows").json()["rows"]
    assert [row["code"] for row in rows] == MIXED

    # 結論を出し直して書き直しても, 混ざる列はバージョン 4 のまま元の値
    response = client.post(
        "/api/results/mixed-1/conclude", json={"rules": {}}
    )
    assert response.status_code == 200, response.text
    assert response.json()["format_version"] == 4
    rows = client.get("/api/results/mixed-1/rows").json()["rows"]
    assert [row["code"] for row in rows] == MIXED

    # 群分けの結果の混ざる列も, 文字の元の列 (texts) と分けて元の値
    grouped = pd.DataFrame({
        "code": pd.Series(MIXED, dtype=object),
        "name": ["001", "b", "c", "d", "e", "f"],
        "status": ["ok"] * 5 + ["skipped"],
        "reason": [None] * 5 + ["列 a を数にできません"],
        "group": pd.array([0, 1, 0, 1, 0, None], dtype="Int64"),
    })
    meta = write(tmp_path / "group", grouped, output_form="cluster",
                 grouping={"texts": ["name"]})
    read = read_frame(tmp_path / "group", meta)
    assert values(read["code"]) == MIXED
    assert values(read["name"]) == ["001", "b", "c", "d", "e", "f"]
    assert values(read["group"]) == [0, 1, 0, 1, 0, None]


def test_newer_result(tmp_path: Path) -> None:
    """
    バージョン 4 の結果は読み, それより新しいバージョンと整数でないバージョンの
    結果は, 読み違えずに理由付きで断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # バージョン 4 (混ざる列のある結果) は今のバージョンで読める
    frame = pd.DataFrame({
        "code": pd.Series(MIXED, dtype=object),
        "status": ["ok"] * 6, "reason": [None] * 6,
        "prediction": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
    })
    home = tmp_path / "home"
    place = home / "results" / "newer-1"
    meta = write(place, frame, task="regression")
    assert read_meta(place)["format_version"] == 4
    newer = ml_inference.RESULT_FORMAT_VERSION + 1

    # 新しいバージョンと整数でないバージョンは read_meta で止まる
    for version in (newer, "4", 4.0):
        (place / "result.yaml").write_text(
            yaml.safe_dump({**meta, "format_version": version}),
            encoding="utf-8"
        )
        with pytest.raises(NewerResult, match="読めません"):
            read_meta(place)

    # 画面の API は 400 で理由を返し, 結果の一覧では飛ばす
    (place / "result.yaml").write_text(
        yaml.safe_dump({**meta, "format_version": newer}),
        encoding="utf-8"
    )
    app = create_app(
        data_dir=home, token=TOKEN, allowed_hosts=["testserver"],
        procedures=[]
    )
    client = TestClient(app, headers={"x-provide-token": TOKEN})
    for path in ("/api/results/newer-1", "/api/results/newer-1/rows"):
        response = client.get(path)
        assert response.status_code == 400, path
        assert f"format_version {newer}" in response.json()["detail"]
    assert client.get("/api/results").json() == []
