from pathlib import Path
from types import SimpleNamespace
from typing import Any

import ml_inference
import numpy as np
import pandas as pd
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model
from test_api import client, create, linear_spec, write_project  # noqa: F401
from test_chains import PROBLEM_ID, chained  # noqa: F401

from ml_provide import chains, readings, reasons
from ml_provide.bundle_kinds import column_bundle, readable_bundle
from ml_provide.readings import file_answers
from ml_provide.reasons import unknown_columns

# 気象庁の CSV のように, 先頭に説明の行と補足の行がある表の読み方 (学習の
# ときに ML-EDA の「読み方を決める」で決めたもの)
SHAPE = {
    "header_row": 3,
    "data_start": 6,
    "columns": [0, 1, 3, 5],
    "names": ["date", "a", "b", "rain"],
    "headers": ["年月日", "値 a", "値 b", "降水量"],
    "derive": {"name": "label", "column": "rain", "compare": ">=",
               "value": 1, "positive": "要る", "negative": "要らない"},
}


def write_raw(path: Path, rows: int, extra: bool = False) -> Path:
    """
    気象庁の CSV の形 (説明の行, 地点の行, 項目名の行, 補足の行) の表を
    書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    rows: int
        データの行の数
    extra: bool
        項目を値 b の左に 1 つ足して, 値 b と右の列の位置をずらすか

    Returns
    ----------
    path: Path
        書いたファイル
    """
    # 値 a と値 b は品質情報の列と並ぶ (気象庁の CSV と同じく, 1 つの項目が
    # 2 列以上に分かれる)
    rng = np.random.default_rng(0)
    head = ["年月日", "値 a", "値 a", "値 b", "値 b", "降水量", "降水量"]
    note = ["", "", "品質情報", "", "品質情報", "", "品質情報"]
    if extra:
        head.insert(3, "日照時間")
        note.insert(3, "")
    lines = [
        "ダウンロードした時刻：2026/12/08 21:29:38",
        "",
        "," + ",".join(["東京"] * (len(head) - 1)),
        ",".join(head),
        "," * (len(head) - 1),
        ",".join(note),
    ]
    days = pd.date_range("2026-01-01", periods=rows, freq="D")
    for day in days:
        a, b = rng.normal(size=2)
        rain = max(0.0, a + 0.5 * b + 0.5)
        values = [day.strftime("%Y/%m/%d"), f"{a:.2f}", "8", f"{b:.2f}",
                  "8", f"{rain:.1f}", "8"]
        if extra:
            values.insert(3, "5.0")
        lines.append(",".join(values))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="cp932")

    return path


def raw_bundle(client: TestClient, root: Path) -> str:  # noqa: F811
    """
    気象庁の形の表を読み方を決めて読み, 書き出したデータセットから推論
    パッケージを作る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    root: Path
        学習のプロジェクトを置くディレクトリ

    Returns
    ----------
    bundle_id: str
        作った推論パッケージの id
    """
    # 学習のデータ (作る列 label が目的変数. 日付と降水量は使わない)
    raw = write_raw(root / "train.csv", 40)
    recipe = {
        "format_version": 1, "target": "label", "task": "classification",
        "steps": [{"op": "drop_columns", "columns": ["date", "rain"]},
                  {"op": "standardize", "columns": "auto"}],
        "split": {"method": "random", "valid": 0.2, "seed": 0},
    }
    dataset = root / "dataset"
    export_dataset(load_data(raw, **SHAPE), recipe, dataset)
    spec = root / "model.yaml"
    spec.write_text(yaml.safe_dump(linear_spec(2, 2)), encoding="utf-8")
    run = root / "run"
    run.mkdir()
    torch.save(build_model(linear_spec(2, 2), seed=0).state_dict(),
               run / "final_model.pt")
    response = client.post("/api/bundles/create", json={
        "name": "傘", "spec": str(spec), "dataset": str(dataset),
        "weights": str(run),
    })
    assert response.status_code == 201, response.text
    bundle_id = str(response.json()["id"])

    return bundle_id


def test_reading_follows_training(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    学習のときに決めた読み方 (列の名前の行, データの始まる行, 使う列,
    列の名前, 作る列) で, 推論のファイルもそのまま読むことを確かめる関数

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
    # 推論パッケージの説明に読み方が残る
    bundle_id = raw_bundle(client, tmp_path / "project")
    entry = client.get(f"/api/bundles/{bundle_id}").json()
    bundle = ml_inference.load_bundle(entry["path"])
    recorded = bundle.dataset.info["source"]["options"]
    assert {key: recorded[key] for key in SHAPE} == SHAPE

    # 最近の分の同じ形のファイルを, 整えずにそのまま推論できる
    recent = write_raw(tmp_path / "recent.csv", 5)
    frame = reasons.read_input(bundle, recent, None)
    assert list(frame.columns) == ["date", "a", "b", "rain", "label"]
    assert len(frame) == 5

    # 値は正しい位置の列から読み, 作る列は降水量から作る (品質情報の列を
    # 読まない)
    lines = recent.read_text(encoding="cp932").splitlines()[6:]
    cells = [line.split(",") for line in lines]
    assert frame["a"].tolist() == [float(row[1]) for row in cells]
    assert frame["b"].tolist() == [float(row[3]) for row in cells]
    assert frame["rain"].tolist() == [float(row[5]) for row in cells]
    expected = ["要る" if float(row[5]) >= 1 else "要らない" for row in cells]
    assert frame["label"].tolist() == expected
    response = client.post(
        f"/api/bundles/{bundle_id}/predict", json={"source": str(recent)}
    )
    assert response.status_code == 201, response.text
    result: dict[str, Any] = response.json()
    assert result["summary"]["rows"] == 5
    # 学習で削除した日付と降水量は, 推論に使わなかった列として出さない
    assert result["unused_columns"] == []
    # 学習のデータの列と照らし合わせたことを残し, 開き直しても返す
    assert result["unused_checked"] is True
    assert client.get(
        f"/api/results/{result['id']}"
    ).json()["unused_checked"] is True
    # 照らし合わせる前に保存した結果 (印の無い結果) は false
    place = tmp_path / "home" / "results" / result["id"] / "result.yaml"
    meta = yaml.safe_load(place.read_text(encoding="utf-8"))
    del meta["unused_checked"]
    place.write_text(yaml.safe_dump(meta, allow_unicode=True),
                     encoding="utf-8")
    assert client.get(
        f"/api/results/{result['id']}"
    ).json()["unused_checked"] is False


def test_reading_error_keeps_reason(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    項目が足されて列がずれたファイルは, 列の名前の行が学習のときと違う
    ことと直し方を, 読み込みの文のまま返すことを確かめる関数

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
    bundle_id = raw_bundle(client, tmp_path / "project")
    entry = client.get(f"/api/bundles/{bundle_id}").json()
    bundle = ml_inference.load_bundle(entry["path"])
    shifted = write_raw(tmp_path / "shifted.csv", 5, extra=True)
    with pytest.raises(ValueError) as caught:
        reasons.read_input(bundle, shifted, None)
    message = str(caught.value)
    assert message.startswith("列の名前の行の左から 4 列目は「日照時間」で、")
    assert "「値 b」" in message and message.endswith("。")


def write_chain_raw(path: Path, csv: Path) -> Path:
    """
    段に分けた問題の表を, 先頭に説明の行と補足の行がある形で書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    csv: Path
        段に分けた問題の表 (a, b, c, rain, label)

    Returns
    ----------
    path: Path
        書いたファイル (列の名前は日本語. 品質情報の列が間に入る)
    """
    frame = pd.read_csv(csv)
    lines = [
        "ダウンロードした時刻：2026/12/08 21:29:38",
        "",
        "値 a,値 b,値 b,値 c",
        ",,品質情報,",
    ]
    for _, row in frame.iterrows():
        lines.append(f"{row['a']},{row['b']},8,{row['c']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return path


def test_chain_reading(
    client: TestClient, chained: dict[str, Any],  # noqa: F811
    tmp_path: Path
) -> None:
    """
    段をつなぐ推論で, ファイルの読み方の案と, 変えた読み方で読めるかを
    返し, 変えた読み方で推論できることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    raw = write_chain_raw(tmp_path / "raw.csv", chained["csv"])
    bundles = {"天気": chained["weather"], "傘": chained["umbrella"]}
    url = f"/api/chains/{PROBLEM_ID}/reading"

    # 学習のときの読み方では読めない. 理由と, ファイルから作った案を返す
    first = client.post(url, json={"bundles": bundles, "source": str(raw)})
    assert first.status_code == 200, first.text
    reading = first.json()
    assert reading["recorded"] == {}
    # 理由は頭を付けずに返し, 読めなかった段は別に返す
    assert reading["error"].startswith("raw.csv を表として読めません。")
    assert reading["part"] == "天気" and reading["by_reading"] is True
    assert reading["columns_known"] is True
    assert reading["needs"] == [
        {"column": "a", "parts": ["天気"]},
        {"column": "b", "parts": ["天気"]},
        {"column": "c", "parts": ["傘"]},
    ]
    # 答え合わせに使う正解の列 (段の順)
    assert reading["answers"] == ["rain", "label"]
    suggested = reading["shape"]["options"]
    assert suggested["header_row"] == 2 and suggested["data_start"] == 4
    assert suggested["columns"] == [0, 1, 3]

    # 読み方を渡さずに推論すると, 読めない理由が画面に届く (400 の文)
    refused = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": bundles, "source": str(raw),
    })
    assert refused.status_code == 400
    assert refused.json()["detail"].startswith(
        "1 段目「天気」でファイルを読めません: raw.csv を表として読めません。"
    )
    assert "学習のときと同じ読み方で" not in refused.json()["detail"]

    # 案の列に, モデルが使う名前を付けて読む. 名前が足りなければ無い列を返す
    options = {"header_row": 2, "data_start": 4, "columns": [0, 1, 3],
               "names": ["a", "b", "値 c"], "headers": [], "header": None}
    short = client.post(url, json={
        "bundles": bundles, "source": str(raw), "options": options,
    }).json()
    assert short["error"] is None and short["missing"] == ["c"]
    # 渡した読み方で読めないときも, 読めなかった段と読み方の理由かを返す
    broken = client.post(url, json={
        "bundles": bundles, "source": str(raw),
        "options": {**options, "data_start": 1000},
    }).json()
    assert broken["error"] is not None and broken["shape"] is not None
    assert broken["part"] == "天気" and broken["by_reading"] is True
    options["names"] = ["a", "b", "c"]
    fit = client.post(url, json={
        "bundles": bundles, "source": str(raw), "options": options,
    }).json()
    assert fit["error"] is None and fit["missing"] == []
    assert fit["columns"] == ["a", "b", "c"] and fit["rows"] == 40

    # 変えた読み方で推論し, 結果にその読み方を残す
    done = client.post(f"/api/chains/{PROBLEM_ID}/predict", json={
        "bundles": bundles, "source": str(raw), "options": options,
    })
    assert done.status_code == 201, done.text
    result = done.json()
    assert result["summary"]["rows"] == 40
    meta = yaml.safe_load(
        (tmp_path / "home" / "results" / result["id"] / "result.yaml")
        .read_text(encoding="utf-8")
    )
    assert meta["options"] == options


def test_bundle_reading(
    client: TestClient, chained: dict[str, Any],  # noqa: F811
    tmp_path: Path
) -> None:
    """
    推論パッケージ 1 つの推論でも, 段をつなぐ推論と同じく, ファイルの読み
    方の案と, 変えた読み方で読めるかを返し, 変えた読み方で推論できること
    を確認する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    raw = write_chain_raw(tmp_path / "raw.csv", chained["csv"])
    bundle_id = chained["weather"]
    url = f"/api/bundles/{bundle_id}/reading"

    # 学習のときの読み方では読めない. 理由と, ファイルから作った案を返す
    first = client.post(url, json={"source": str(raw)})
    assert first.status_code == 200, first.text
    reading = first.json()
    assert reading["recorded"] == {}
    # 理由は段をつなぐ推論と同じく頭を付けずに返す (段は無い)
    assert reading["error"].startswith("raw.csv を表として読めません。")
    assert reading["part"] is None
    assert reading["columns_known"] is True
    assert reading["needs"] == [
        {"column": "a", "parts": []}, {"column": "b", "parts": []},
    ]
    assert reading["answers"] == ["rain"]
    suggested = reading["shape"]["options"]
    assert suggested["header_row"] == 2 and suggested["data_start"] == 4

    # 読み方を渡さずに推論すると, 読み方の欄と同じ文が画面に届く
    # (ML-Inference の「… を読めません (…)。」の形のまま出さない)
    refused = client.post(
        f"/api/bundles/{bundle_id}/predict", json={"source": str(raw)}
    )
    assert refused.status_code == 400
    detail = refused.json()["detail"]
    assert detail.startswith("raw.csv を表として読めません。"), detail
    assert "を読めません (" not in detail

    # 案の列に, モデルが使う名前を付けて読む. 名前が足りなければ無い列を
    # 返す. 重ねた読み方で読めない理由も, 頭を付けずに返す
    options = {"header_row": 2, "data_start": 4, "columns": [0, 1],
               "names": ["a", "値 b"], "headers": [], "header": None}
    short = client.post(
        url, json={"source": str(raw), "options": options}
    ).json()
    assert short["error"] is None and short["missing"] == ["b"]
    broken = client.post(url, json={
        "source": str(raw), "options": {**options, "data_start": 1000},
    }).json()
    assert broken["error"].startswith(
        "raw.csv には、データの始まる行 (上から 1001 行目) より後に"
    )
    options["names"] = ["a", "b"]
    fit = client.post(
        url, json={"source": str(raw), "options": options}
    ).json()
    assert fit["error"] is None and fit["missing"] == []
    assert fit["by_reading"] is False
    assert fit["columns"] == ["a", "b"] and fit["rows"] == 40

    # 変えた読み方で推論し, 結果にその読み方を残す
    done = client.post(f"/api/bundles/{bundle_id}/predict", json={
        "source": str(raw), "options": options,
    })
    assert done.status_code == 201, done.text
    result = done.json()
    assert result["summary"]["rows"] == 40
    meta = yaml.safe_load(
        (tmp_path / "home" / "results" / result["id"] / "result.yaml")
        .read_text(encoding="utf-8")
    )
    assert meta["options"] == options

    # 列の重要度も, 推論と同じ読み方で読んで求める
    explained = client.post(f"/api/results/{result['id']}/explain")
    assert explained.status_code == 200, explained.text
    assert explained.json()["explanation"]

    # 無いファイルと, 無い推論パッケージは断る
    missing = client.post(url, json={"source": str(tmp_path / "none.csv")})
    assert missing.status_code == 400
    assert client.post(
        "/api/bundles/none/reading", json={"source": str(raw)}
    ).status_code == 404


def test_overlay_on_recorded_reading(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    学習のときに読み方を決めた推論パッケージに, 画面で決め直した読み方を
    重ねると, 学習のときの列の名前の行と比べずに読み, 作る列は学習のとき
    のまま作ることを確認する関数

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
    bundle_id = raw_bundle(client, tmp_path / "project")
    entry = client.get(f"/api/bundles/{bundle_id}").json()
    bundle = ml_inference.load_bundle(entry["path"])

    # 項目が足されて列がずれたファイルを, ずれた後の位置で読む
    shifted = write_raw(tmp_path / "shifted.csv", 5, extra=True)
    options = {"header_row": 3, "data_start": 6, "columns": [0, 1, 4, 6],
               "names": ["date", "a", "b", "rain"], "headers": [],
               "header": None}
    frame = reasons.read_input(bundle, shifted, options)
    assert list(frame.columns) == ["date", "a", "b", "rain", "label"]
    cells = [line.split(",") for line in
             shifted.read_text(encoding="cp932").splitlines()[6:]]
    assert frame["b"].tolist() == [float(row[4]) for row in cells]
    assert frame["label"].tolist() == [
        "要る" if float(row[6]) >= 1 else "要らない" for row in cells
    ]


def test_unknown_columns() -> None:
    """
    推論に使わなかった列から, 学習のデータにあった列を除くことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    def bundle(columns: Any) -> Any:
        # 学習のデータの元の列だけを持つ推論パッケージの代わり
        info = {"source": {"columns": columns}}
        return SimpleNamespace(dataset=SimpleNamespace(info=info))

    # 学習で削除した列 (rain) は除き, 学習のデータに無い列だけを残す
    first = bundle(["date", "temp", "rain"])
    second = bundle(["date", "temp", "label"])
    unused = ["rain", "label", "天気概況", "prediction"]
    assert unknown_columns(unused, [first, second]) == [
        "天気概況", "prediction"
    ]
    # 学習のデータの列が分からない段は, 何も除かない
    assert unknown_columns(["rain"], [bundle(None)]) == ["rain"]
    # 求められなかった (None) はそのまま
    assert unknown_columns(None, [first]) is None
    # 学習の手順が作った特徴量の列 (時系列の過去の値の列) は, モデルが使う
    # 列なので除く (元のデータセットの分割には作った後の列が入る)
    lagged = SimpleNamespace(dataset=SimpleNamespace(info={
        "source": {"columns": ["date", "temp"]},
        "features": [{"name": "temp_lag1"}],
    }))
    assert unknown_columns(["temp_lag1", "memo"], [lagged]) == ["memo"]


def test_unknown_columns_kept_with_mark(
    tmp_path: Path, client: TestClient  # noqa: F811
) -> None:
    """
    単独の推論で, 学習のデータに無かった列と, 照らし合わせた印が一緒に
    結果に残ることを確かめる関数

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
    # 学習で削除した shop と, 学習のデータに無い memo を渡す
    paths = write_project(tmp_path / "project")
    bundle = create(client, paths)
    source = tmp_path / "new.csv"
    frame = pd.read_csv(paths["csv"])
    frame["memo"] = "メモ"
    frame.to_csv(source, index=False)
    response = client.post(
        f"/api/bundles/{bundle['id']}/predict", json={"source": str(source)}
    )
    assert response.status_code == 201, response.text
    result = response.json()
    # 学習のデータに無い memo だけが残り, 開き直しても同じ
    for view in (result, client.get(f"/api/results/{result['id']}").json()):
        assert view["unused_columns"] == ["memo"]
        assert view["unused_checked"] is True


def test_file_answers() -> None:
    """
    答え合わせに使う列に, 正解の列と, 正解の列を作る元の列が入ることを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    def bundle(targets: list[str], derive: Any) -> Any:
        # 正解の列と学習のときの読み方だけを持つ推論パッケージの代わり
        info = {"source": {"options": {"derive": derive}}}
        return SimpleNamespace(
            targets=targets, dataset=SimpleNamespace(info=info)
        )

    # 1 段目は気温, 2 段目は降水量から作った傘の要否が正解
    weather = bundle(["temp_mean", "humidity"], None)
    umbrella = bundle(["umbrella"], {"name": "umbrella", "column": "rain"})
    # (読み方で作る傘の要否はファイルに無くてよいので入れない)
    assert file_answers([({}, weather), ({}, umbrella)]) == [
        "temp_mean", "humidity", "rain"
    ]
    # 作る列が並びでも, 重なりは 1 回
    both = bundle(["temp_mean"], [{"name": "x", "column": "rain"},
                                  {"name": "y", "column": "temp_mean"}])
    assert file_answers([({}, both)]) == ["temp_mean", "rain"]


def test_bundle_kinds() -> None:
    """
    段をつなぐ推論の段に使える推論パッケージ (column_bundle) と, 画面で
    読み方を決められる推論パッケージ (readable_bundle) の見分け方を
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    flags = ("from_anomaly", "from_uplift", "from_price", "from_demand",
             "from_search", "from_noise")

    def bundle(kind: Any, column: bool = True, flag: str = "") -> Any:
        # 種類と出力の形だけを持つ推論パッケージの代わり
        dataset = None if kind is None else SimpleNamespace(
            info={"kind": kind}
        )
        return SimpleNamespace(
            column_output=column, dataset=dataset,
            **{name: name == flag for name in flags}
        )

    # 表と時系列の列の予測だけが, 段にも使え, 読み方も決められる
    for kind in ("table", "timeseries"):
        assert column_bundle(bundle(kind))
        assert readable_bundle(bundle(kind))
    # 画像の列の予測は段には使えるが, 表に整える設定で読まない
    assert column_bundle(bundle("image"))
    assert not readable_bundle(bundle("image"))
    assert not readable_bundle(bundle(None))
    # 列の出力でないものと, 型ごとの推論パッケージはどちらでもない
    assert not column_bundle(bundle("table", column=False))
    assert not readable_bundle(bundle("table", column=False))
    for flag in flags:
        assert not column_bundle(bundle("table", flag=flag))
        assert not readable_bundle(bundle("table", flag=flag))


def test_unknown_columns_are_not_checked(
    client: TestClient, chained: dict[str, Any],  # noqa: F811
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習のデータの列が分からない推論パッケージでは, 列がそろうかを確認
    できないことを columns_known で返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        要る列の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(readings, "needed_columns", lambda bundle: None)
    reading = client.post(
        f"/api/bundles/{chained['weather']}/reading",
        json={"source": str(chained["csv"])},
    ).json()
    assert reading["error"] is None and reading["missing"] == []
    assert reading["needs"] == [] and reading["columns_known"] is False


def test_rows_mismatch_is_not_a_reading(
    client: TestClient, chained: dict[str, Any],  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    段ごとに読んだ行の数が違うときは, 読み方でない理由として, 段の名前を
    付けずに by_reading を偽で返すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    monkeypatch: pytest.MonkeyPatch
        読み込みの差し替え

    Returns
    ----------
    None
    """
    # 2 段目だけ 1 行少なく読む
    calls: list[int] = []

    def read_input(bundle: Any, path: Path, options: Any) -> pd.DataFrame:
        calls.append(1)
        frame = pd.read_csv(path)
        return frame if len(calls) == 1 else frame.iloc[1:]

    monkeypatch.setattr(readings, "read_input", read_input)
    reading = client.post(f"/api/chains/{PROBLEM_ID}/reading", json={
        "bundles": {"天気": chained["weather"], "傘": chained["umbrella"]},
        "source": str(chained["csv"]),
    }).json()
    assert reading["error"] == (
        "段ごとに読んだ行の数が違います。"
        "各段の推論パッケージで、ファイルの読み込みの設定を確認してください。"
    )
    assert reading["part"] is None and reading["by_reading"] is False


def test_chain_part_without_reading(
    client: TestClient, chained: dict[str, Any],  # noqa: F811
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    段をつなぐ推論で読めないときに, 読み方の欄の設定を使える段では
    欄への案内を残し, 使えない段では学習のときと同じ形のファイルを選ぶよう
    出すことと, 読めなかった段の名前を出すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        読み方を決められるかの判定と, 段ごとの読み込みを差し替える

    Returns
    ----------
    None
    """
    raw = write_chain_raw(tmp_path / "raw.csv", chained["csv"])
    url = f"/api/chains/{PROBLEM_ID}/predict"
    body = {
        "bundles": {"天気": chained["weather"], "傘": chained["umbrella"]},
        "source": str(raw),
    }

    # 欄の設定を使える段では, ML-EDA の「読み方を決める」の案内を残す
    kept = client.post(url, json=body)
    assert kept.status_code == 400
    assert kept.json()["detail"].startswith(
        "1 段目「天気」でファイルを読めません: raw.csv を表として読めません。"
    )
    assert "「読み方を決める」で" in kept.json()["detail"]

    # 欄の設定を使えない段では, 案内の代わりの文を出す
    monkeypatch.setattr(chains, "readable_bundle", lambda bundle: False)
    refused = client.post(url, json=body)
    assert refused.status_code == 400
    detail = refused.json()["detail"]
    assert detail.startswith(
        "1 段目「天気」でファイルを読めません: raw.csv を表として読めません。"
    )
    assert "「読み方を決める」" not in detail
    assert detail.endswith(
        "1 段目「天気」の推論パッケージは、読み方の欄の設定を使えません。"
        "学習のときと同じ形のファイルを選んでください。"
    )

    # 2 段目で読めないときは, 2 段目の名前を出す (1 段目は読めたことにする)
    real = chains.read_input
    calls: list[int] = []

    def read_input(*args: Any) -> pd.DataFrame:
        calls.append(1)
        if len(calls) == 1:
            return pd.DataFrame({"a": [1.0]})
        return real(*args)

    monkeypatch.setattr(chains, "read_input", read_input)
    second = client.post(url, json=body)
    assert second.status_code == 400
    detail = second.json()["detail"]
    assert detail.startswith(
        "2 段目「傘」でファイルを読めません: raw.csv を表として読めません。"
    )
    assert detail.endswith(
        "2 段目「傘」の推論パッケージは、読み方の欄の設定を使えません。"
        "学習のときと同じ形のファイルを選んでください。"
    )


def test_without_reading_hint() -> None:
    """
    読み方を決める欄への案内を除く関数が, 案内の無い文を変えず, 文の
    途中の案内を除いても前の文を残すことを確かめる関数

    Returns
    ----------
    None
    """
    # 案内の無い文はそのまま
    plain = "raw.csv がありません。"
    assert reasons.without_reading_hint(plain) == plain

    # ML-EDA の表として読めないときの文 (案内が途中にあり, 前の文が続く)
    message = (
        "raw.csv を表として読めません。5 行目は 4 列で、それより前の行の "
        "2 列と違います。区切り文字か列の名前の行が合っていないか、値の中"
        "の区切り文字が引用符で囲まれていない可能性があります。「読み方を"
        "決める」で区切り文字やデータの始まる行を選び直すか、列の数がそろう"
        "ようにファイルを直してください。"
    )
    replaced = reasons.without_reading_hint(message)
    assert replaced == (
        "raw.csv を表として読めません。5 行目は 4 列で、それより前の行の "
        "2 列と違います。区切り文字か列の名前の行が合っていないか、値の中"
        "の区切り文字が引用符で囲まれていない可能性があります。"
        + reasons.NO_READING_HINT
    )

    # 代わりの文を渡すと, その文を添える
    owned = reasons.without_reading_hint(message, "別の文。")
    assert owned.endswith("可能性があります。別の文。")


def test_reading_text_options(
    client: TestClient, chained: dict[str, Any],  # noqa: F811
    tmp_path: Path
) -> None:
    """
    読み方の案に使った文字コードと区切り文字を返し, 欄で選び直した値で
    案と読めるかを求め直すことを確認する関数

    Parameters
    ----------
    client: TestClient
        クライアント
    chained: dict[str, Any]
        段に分けた問題と段ごとの推論パッケージ
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # セミコロンで区切った Shift_JIS の表 (地点の列は日本語)
    frame = pd.read_csv(chained["csv"])
    frame["地点"] = "東京"
    raw = tmp_path / "semicolon.csv"
    frame.to_csv(raw, sep=";", index=False, encoding="cp932")
    url = f"/api/bundles/{chained['weather']}/reading"

    # 学習のときに選んでいなければ, 推定した値で案を作って読む
    first = client.post(url, json={"source": str(raw)}).json()
    assert first["recorded"] == {}
    assert first["shape"]["sep"] == ";"
    assert first["shape"]["encoding"] == "cp932"
    assert first["error"] is None and first["missing"] == []

    # 区切り文字を選び直すと, その値で案を作り, その値で読む
    comma = client.post(url, json={
        "source": str(raw), "options": {"sep": ",", "encoding": "cp932"},
    }).json()
    assert comma["shape"]["sep"] == ","
    assert len(comma["shape"]["columns"]) == 1
    assert comma["error"] is None and comma["missing"] == ["a", "b"]

    # 読めない文字コードを選ぶと, 読めない理由を日本語の文で返す
    wrong = client.post(url, json={
        "source": str(raw), "options": {"encoding": "utf-8"},
    }).json()
    assert wrong["error"] is not None
    assert wrong["error"].endswith("。")
    assert "UnicodeDecodeError" not in wrong["error"]
    # この画面に無い「読み込みの設定」でなく, 読み方の欄の言葉で案内する
    assert "読み込みの設定" not in wrong["error"]
    assert "「文字コード」で選び直してください。" in wrong["error"]


def test_encoding_hint() -> None:
    """
    ML-EDA の「読み込みの設定」への案内を, 欄のある画面では欄の言葉に,
    欄の無い画面では欄が無いことを伝える文に替えることを確認する関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    message = (
        "a.csv は文字コード「utf-8」では読めません。"
        "読み込みの設定で文字コードを選び直してください。"
    )
    assert reasons.screen_hint(message) == (
        "a.csv は文字コード「utf-8」では読めません。"
        "「文字コード」で選び直してください。"
    )
    assert reasons.without_reading_hint(message) == (
        "a.csv は文字コード「utf-8」では読めません。"
        + reasons.NO_READING_HINT
    )
    assert reasons.screen_hint("読めません。") == "読めません。"


def test_text_options() -> None:
    """
    読み方の案に使う文字コードと区切り文字を, 重ねる設定, 学習のときに
    選んだ値の順に決め, 学習のときに選んだ値を記録として返すことを確認する
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    trained = SimpleNamespace(dataset=SimpleNamespace(info={
        "source": {"options": {"encoding": "cp932", "sep": "", **SHAPE}},
    }))
    bundle: Any = trained
    assert readings.text_options(bundle, None) == {"encoding": "cp932"}
    assert readings.text_options(bundle, {"sep": ";"}) == {
        "encoding": "cp932", "sep": ";",
    }
    assert readings.text_options(bundle, {"encoding": "utf-8"}) == {
        "encoding": "utf-8",
    }
    recorded = readings.recorded_shape(bundle)
    assert recorded["encoding"] == "cp932" and "sep" not in recorded
    assert recorded["header_row"] == 3
    plain: Any = SimpleNamespace(dataset=None)
    assert readings.text_options(plain, None) == {}
    assert readings.recorded_shape(plain) == {}
