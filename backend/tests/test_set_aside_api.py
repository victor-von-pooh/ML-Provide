"""
問題のデータを, 評価に使う行と残りの行に分けて書き出す API のテスト
"""

import os
import shutil
import threading
from pathlib import Path
from typing import Any, Optional

import ml_inference
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_measurements import (
    CHOOSE,
    add_amount,
    add_model,
    amount_rows,
    evaluation_of,
    post,
    refused,
)

from ml_provide import measurements as measurements_module
from ml_provide import set_aside as set_aside_module
from ml_provide.measure import ASIDE_MODEL, MISSING_COLUMNS

# 40 行のうち 12 行をテスト用に残す分け方
SPLIT = {"method": "random", "valid": 0.2, "test": 0.3, "seed": 1}

# 使わない列を落とす手順
DROP = {"op": "drop_columns", "columns": ["day", "member", "guess"]}

# 前の日の x も使う手順 (日付は使った後に落とす)
LAG = [
    {"op": "drop_columns", "columns": ["member", "guess"]},
    {"op": "lag", "columns": ["x"], "lags": [1], "windows": [2], "gap": 2,
     "time": "day"},
    {"op": "drop_columns", "columns": ["day"]},
]


def add_split(
    api: TestClient, root: Path, name: str = "元",
    frame: Optional[pd.DataFrame] = None, **recipe: Any
) -> tuple[str, Path]:
    """
    表を学習用, 検証用, テスト用に分けて学習した推論パッケージを登録する関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        実験を置くディレクトリ
    name: str = "元"
        名前
    frame: Optional[pd.DataFrame] = None
        学習に使う表 (省くと amount_rows の 40 行)
    **recipe: Any
        レシピに足す項目

    Returns
    ----------
    added: tuple[str, Path]
        推論パッケージの id と, 学習に使った表のファイル
    """
    frame = amount_rows() if frame is None else frame
    bundle = add_model(
        api, root, name, frame,
        {"target": "y", "task": "regression", "steps": [DROP], "split": SPLIT,
         **recipe},
        [[1.0]], [0.0]
    )

    return bundle, root / name / "train.csv"


def call(
    api: TestClient, bundle: str, source: Any, directory: Any, **more: Any
) -> tuple[int, dict[str, Any]]:
    """
    取り分ける API を呼ぶ関数

    Parameters
    ----------
    api: TestClient
        クライアント
    bundle: str
        推論パッケージの id
    source: Any
        問題のデータの場所
    directory: Any
        書き出すフォルダ
    **more: Any
        リクエストの他の項目

    Returns
    ----------
    answer: tuple[int, dict[str, Any]]
        状態の番号と, 返ってきた中身
    """
    response = api.post(f"/api/bundles/{bundle}/set-aside", json={
        "source": str(source), "directory": str(directory), **more
    })

    return response.status_code, response.json()


def test_set_aside_returns_measurable_rows(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    取り分けた 2 つの表がそのまま使える場所と設定で返り, 評価の表の全ての
    行を元のモデルで測れることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, csv = add_split(client, tmp_path)
    directory = tmp_path / "まだ無い" / "評価"
    status, found = call(client, bundle, csv, directory,
                         options={"time_column": None, "kind": "table"})
    assert status == 200
    assert set(found) == {"evaluation", "rest", "excluded", "reason", "unit"}
    assert found["reason"] is None and found["excluded"] == 0
    assert found["unit"] == "行"
    sides = [found[side] for side in ("evaluation", "rest")]
    assert [side["rows"] for side in sides] == [12, 28]
    for side in sides:
        path = Path(side["path"])
        assert path.is_absolute() and path.parent == directory.resolve()
        assert len(pd.read_csv(path)) == side["rows"]
        # 学習のときの設定を打ち消す None も, 後で読むときに要る
        assert side["options"]["time_column"] is None
    joined = pd.concat([pd.read_csv(side["path"]) for side in sides])
    assert sorted(joined["x"]) == sorted(pd.read_csv(csv)["x"])

    # 返った場所と設定のまま測れる (学習に使った行は 1 つも無い)
    evaluation = evaluation_of(Path(sides[0]["path"]),
                               options=sides[0]["options"])
    view = post(client, bundle, evaluation, set_aside=True)
    assert view["measurement"]["metrics"][0]["count"] == 12
    assert view["measurement"]["left_out"] == {
        "failed": 0, "unlabeled": 0, "learned": 0
    }

    # 同じ場所には 2 度書かない
    before = {path: path.read_bytes() for path in directory.iterdir()}
    status, found = call(client, bundle, csv, directory)
    assert (status, found["detail"]) == (
        400, set_aside_module.EXISTS.format(directory=directory.resolve())
    )
    assert {path: path.read_bytes() for path in directory.iterdir()} == before


def test_set_aside_counts_excluded_rows(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    どちらの表にも入れなかった重複の行の数が返ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = amount_rows()
    frame = pd.concat([frame, frame], ignore_index=True)
    bundle, csv = add_split(client, tmp_path, frame=frame, steps=[
        DROP, {"op": "drop_duplicates"}
    ])
    status, found = call(client, bundle, csv, tmp_path / "評価")
    assert status == 200 and found["reason"] is None
    assert found["excluded"] == found["evaluation"]["rows"] == 12
    assert found["rest"]["rows"] == 80 - 12 - 12


@pytest.mark.parametrize("case", ["lag", "edited", "folder"])
def test_set_aside_tells_reason(
    client: TestClient, tmp_path: Path, case: str  # noqa: F811
) -> None:
    """
    取り分けられないときはエラーにせず, 理由を返して何も残さないことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    case: str
        前の行を使うモデル, 書き換えたデータ, フォルダのどれか

    Returns
    ----------
    None
    """
    bundle, csv = add_split(client, tmp_path)
    source = csv
    if case == "lag":
        bundle = add_model(client, tmp_path, "前の行", amount_rows(), {
            "target": "y", "task": "regression", "steps": LAG, "split": SPLIT,
        }, [[1.0, 0.0, 0.0]], [0.0])
    elif case == "edited":
        source = tmp_path / "edited.csv"
        frame = pd.read_csv(csv)
        frame.assign(x=frame["x"] + 0.5).to_csv(source, index=False)
    else:
        source = tmp_path / "folder"
        source.mkdir()
        shutil.copy(csv, source)
    status, found = call(client, bundle, source,
                         tmp_path / "まだ無い" / "評価")
    assert status == 200
    assert found["evaluation"] is None and found["rest"] is None
    assert found["excluded"] == 0
    assert isinstance(found["reason"], str) and found["reason"].endswith("。")
    assert not (tmp_path / "まだ無い").exists()


@pytest.mark.parametrize(
    ("source", "directory", "reason"),
    [
        (" ", "{root}/評価", set_aside_module.NO_SOURCE),
        ("{csv}", " ", set_aside_module.NO_DIRECTORY),
        ("{root}/無い.csv", "{root}/評価", "{root}/無い.csv がありません。"),
        ("~無いユーザー/行.csv", "{root}/評価",
         set_aside_module.UNOPENED.format(path="~無いユーザー/行.csv")),
        ("{csv}", "{csv}",
         set_aside_module.EXISTS.format(directory="{csv}")),
        ("{csv}", "{csv}/中/評価",
         set_aside_module.UNWRITABLE.format(directory="{csv}/中/評価")),
        ("{csv}", "{bundle}/評価", set_aside_module.INSIDE),
        ("{csv}", "{around}/評価", set_aside_module.INSIDE),
        ("{root}/空.csv", "{root}/評価", "空.csv は空です。"),
        ("{root}/別.csv", "{root}/評価",
         set_aside_module.NO_COLUMNS.format(names="x")),
    ],
)
def test_set_aside_refuses(
    client: TestClient, tmp_path: Path, source: str,  # noqa: F811
    directory: str, reason: str
) -> None:
    """
    データか書き出す場所が使えなければ, 直し方の分かる文で断り, 何も残さない
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    source: str
        データの場所
    directory: str
        書き出すフォルダ
    reason: str
        断る文

    Returns
    ----------
    None
    """
    bundle, csv = add_split(client, tmp_path)
    (tmp_path / "空.csv").write_text("", encoding="utf-8")
    (tmp_path / "別.csv").write_text("a,y\n1,2\n", encoding="utf-8")
    place = client.get(f"/api/bundles/{bundle}").json()["path"]
    places = {
        "root": tmp_path.resolve(), "csv": csv.resolve(), "bundle": place,
        # 別のフォルダから「..」でたどった, 同じ場所
        "around": csv.parent / os.path.relpath(place, csv.parent),
    }
    before = sorted(tmp_path.rglob("*"))
    status, found = call(client, bundle, source.format(**places),
                         directory.format(**places))
    assert (status, found["detail"]) == (400, reason.format(**places))
    assert sorted(tmp_path.rglob("*")) == before


def test_similar_names_are_the_same_place() -> None:
    """
    大文字と小文字や, 濁点の付け方だけが違う名前を, 同じ場所と見ることを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    place = set_aside_module.same_name(Path("/Data/が/A"))
    assert place == set_aside_module.same_name(Path("/data/か\u3099/a"))
    assert place != set_aside_module.same_name(Path("/data/か/a"))


def test_set_aside_finds_bundle_by_other_name(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    大文字と小文字を区別しない OS では, 名前の書き方を変えても, 推論パッケージ
    の中には書き出せないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, csv = add_split(client, tmp_path)
    place = Path(client.get(f"/api/bundles/{bundle}").json()["path"])
    other = place.parent.with_name(place.parent.name.swapcase()) / place.name
    if not other.exists():
        pytest.skip("大文字と小文字を区別する OS")
    before = sorted(place.rglob("*"))
    status, found = call(client, bundle, str(csv), str(other / "評価"))
    assert (status, found["detail"]) == (400, set_aside_module.INSIDE)
    assert sorted(place.rglob("*")) == before


def test_set_aside_explains_encoding(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    文字コードが違って読めなければ, このアプリの画面の案内に書き換えない文で
    断ることを確かめる関数 (呼ぶ側の画面には, このアプリの欄が無いため)

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    frame = amount_rows().assign(member="会員")
    bundle, csv = add_split(client, tmp_path, frame=frame)
    csv.write_text(csv.read_text(encoding="utf-8"), encoding="cp932")
    status, found = call(client, bundle, csv, tmp_path / "評価",
                         options={"encoding": "utf-8"})
    assert (status, found["detail"]) == (400, (
        "train.csv は文字コード「utf-8」では読めません。読み込みの設定で文字"
        "コードを選び直してください。"
    ))


def test_set_aside_needs_bundle(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    推論パッケージが無ければ 404, 読めなくなっていれば 400 で断ることを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle, csv = add_split(client, tmp_path)
    assert call(client, "無い", csv, tmp_path / "評価")[0] == 404
    shutil.rmtree(client.get(f"/api/bundles/{bundle}").json()["path"])
    status, found = call(client, bundle, csv, tmp_path / "評価")
    assert status == 400 and found["detail"]
    assert not (tmp_path / "評価").exists()


@pytest.mark.parametrize("ending", ["written", "reason", "failure"])
@pytest.mark.parametrize("changed", ["source", "bundle", None])
def test_set_aside_notices_change(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, ending: str, changed: Optional[str]
) -> None:
    """
    取り分けている間にデータか推論パッケージが変わったら, 書き出した表を残さず
    に, 変わったことを知らせることを確かめる関数

    途中で変わったために失敗したときも, 失敗の文でなく変わったことを知らせる

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        取り分ける関数の置き換え
    ending: str
        取り分けの終わり方 (書き出した, 理由を返した, 失敗した)
    changed: Optional[str]
        途中で変わるもの (何も変わらなければ None)

    Returns
    ----------
    None
    """
    bundle, csv = add_split(client, tmp_path)
    place = Path(client.get(f"/api/bundles/{bundle}").json()["path"])
    original = ml_inference.set_aside_rows

    def changing(
        opened: ml_inference.Bundle, source: Path, directory: Path,
        options: Optional[dict[str, Any]]
    ) -> dict[str, Any]:
        found: dict[str, Any] = original(opened, source, directory, options)
        if changed == "source":
            csv.write_text(csv.read_text(encoding="utf-8") + "\n",
                           encoding="utf-8")
        elif changed == "bundle":
            (place / "memo.txt").write_text("作り直した", encoding="utf-8")
        if ending != "written":
            shutil.rmtree(directory)
        if ending == "failure":
            raise ValueError("途中で読めなくなりました。")
        if ending == "reason":
            found = {"evaluation": None, "rest": None, "excluded": 0,
                     "reason": "取り分けられません。"}

        return found

    monkeypatch.setattr(ml_inference, "set_aside_rows", changing)
    directory = tmp_path / "まだ無い" / "評価"
    status, found = call(client, bundle, csv, directory)
    if changed is not None:
        assert (status, found["detail"]) == (400, {
            "source": set_aside_module.CHANGED,
            "bundle": set_aside_module.REBUILT,
        }[changed])
    elif ending == "failure":
        assert (status, found["detail"]) == (400, "途中で読めなくなりました。")
    else:
        assert status == 200
        assert (found["reason"] is None) == (ending == "written")
    kept = changed is None and ending == "written"
    assert directory.exists() == directory.parent.exists() == kept


def test_set_aside_notices_rebuild_while_opening(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    推論パッケージを開いた直後に作り直されたときも, 古い中身で取り分けずに
    断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        推論パッケージを開く関数の置き換え

    Returns
    ----------
    None
    """
    bundle, csv = add_split(client, tmp_path)
    original = set_aside_module.read_bundle

    def opened(path: str) -> ml_inference.Bundle:
        found = original(path)
        (Path(path) / "memo.txt").write_text("作り直した", encoding="utf-8")

        return found

    monkeypatch.setattr(set_aside_module, "read_bundle", opened)
    status, found = call(client, bundle, csv, tmp_path / "評価")
    assert (status, found["detail"]) == (400, set_aside_module.REBUILT)
    assert not (tmp_path / "評価").exists()


def test_set_aside_does_not_overwrite_earlier(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    順番を待つ間に前の取り分けが同じ場所に書いたら, その表を残して断ることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        推論パッケージを開く関数の置き換え

    Returns
    ----------
    None
    """
    bundle, csv = add_split(client, tmp_path)
    directory = tmp_path / "評価"
    original = set_aside_module.read_bundle

    def opened(path: str) -> ml_inference.Bundle:
        directory.mkdir()
        (directory / "前の表.csv").write_text("x\n1\n", encoding="utf-8")

        return original(path)

    monkeypatch.setattr(set_aside_module, "read_bundle", opened)
    status, found = call(client, bundle, csv, directory)
    assert (status, found["detail"]) == (
        400, set_aside_module.EXISTS.format(directory=directory.resolve())
    )
    assert [path.name for path in directory.iterdir()] == ["前の表.csv"]


def test_set_aside_does_not_stop_predict(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    大きな表を取り分けている間も, 推論と推論パッケージの一覧が待たされない
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        取り分ける関数の置き換え

    Returns
    ----------
    None
    """
    bundle, csv = add_split(client, tmp_path)
    started, release = threading.Event(), threading.Event()
    original = ml_inference.set_aside_rows

    def slow(*args: Any) -> dict[str, Any]:
        started.set()
        assert release.wait(60)
        found: dict[str, Any] = original(*args)

        return found

    monkeypatch.setattr(ml_inference, "set_aside_rows", slow)
    answers: list[tuple[int, dict[str, Any]]] = []
    thread = threading.Thread(target=lambda: answers.append(
        call(client, bundle, csv, tmp_path / "評価")
    ), daemon=True)
    thread.start()
    try:
        assert started.wait(60)
        # 推論の鍵が空いていて, 推論も一覧も終わる
        assert measurements_module.PREDICT_LOCK.acquire(timeout=10)
        measurements_module.PREDICT_LOCK.release()
        response = client.post(f"/api/bundles/{bundle}/predict",
                               json={"source": str(csv)})
        assert response.status_code == 201, response.text
        assert client.get("/api/bundles").status_code == 200
        assert not answers
    finally:
        release.set()
        thread.join(60)
    assert [status for status, _ in answers] == [200]


def test_set_aside_runs_one_at_a_time(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    同じ場所への 2 つの取り分けを同時に頼むと, 後の方が順番を待ってから断られ
    ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        取り分ける関数の置き換え

    Returns
    ----------
    None
    """
    bundle, csv = add_split(client, tmp_path)
    started, release = threading.Semaphore(0), threading.Event()
    original = ml_inference.set_aside_rows

    def slow(*args: Any) -> dict[str, Any]:
        started.release()
        assert release.wait(60)
        found: dict[str, Any] = original(*args)

        return found

    monkeypatch.setattr(ml_inference, "set_aside_rows", slow)
    answers: list[tuple[int, dict[str, Any]]] = []
    threads = [threading.Thread(target=lambda: answers.append(
        call(client, bundle, csv, tmp_path / "評価")
    ), daemon=True) for _ in range(2)]
    try:
        for thread in threads:
            thread.start()
        assert started.acquire(timeout=60)
        assert not started.acquire(timeout=0.5)
    finally:
        release.set()
        for thread in threads:
            thread.join(60)
    # (返事が届く順は決まらない)
    (first, _), (second, refused) = sorted(answers, key=lambda one: one[0])
    assert (first, second) == (200, 400)
    assert refused["detail"] == set_aside_module.EXISTS.format(
        directory=(tmp_path / "評価").resolve()
    )


def test_measure_refuses_row_order_model(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    前の行の値を使うモデルを取り分けた行で測ると黙って違う値になるので, 理由を
    付けて断ることを確かめる関数

    前に全ての行で測った結果が残っていても, 使い回さずに断る

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    train = amount_rows(12)
    train["x"] += 1000.0
    lagged = add_model(client, tmp_path, "前の行", train, {
        "target": "y", "task": "regression", "steps": LAG,
    }, [[1.0, 0.0, 0.0]], [0.0])
    plain = add_amount(client, tmp_path)
    csv = tmp_path / "rows.csv"
    amount_rows().to_csv(csv, index=False)
    evaluation = evaluation_of(csv)

    # 取り分けていない評価なら測れる
    view = post(client, lagged, evaluation)
    assert view["measurement"]["metrics"][0]["value"] is not None
    assert refused(client, lagged, evaluation, set_aside=True) == ASIDE_MODEL

    # 比べる相手だけが前の行を使うなら, 今回のモデルは測り, 差の理由にする
    view = post(client, plain, evaluation, question=CHOOSE,
                other_bundle=lagged, set_aside=True)
    assert view["measurement"]["metrics"][0]["value"] is not None
    assert view["other"] == {"measurement": None, "reason": ASIDE_MODEL}
    assert view["gap"] is None
    view = post(client, plain, evaluation, question=CHOOSE,
                other_bundle=lagged)
    assert view["other"]["measurement"] is not None


@pytest.mark.parametrize(
    ("before", "after"),
    [
        # 会員の列で除く手順 (member は 2 行ずつ)
        ([], ["member"]),
        (["member"], ["shop"]),
        (["shop", "member"], ["member"]),
        (["member"], ["member"]),
        ([], []),
        # 全ての列が同じ行を除く手順
        ([], None),
        (["member"], None),
    ],
)
def test_measure_rows_taken_as_twins(
    client: TestClient, tmp_path: Path,  # noqa: F811
    before: Optional[list[str]], after: Optional[list[str]]
) -> None:
    """
    次のモデルが重複とみなす行が取り分けた行にあっても, どの行もその行の値で
    予測し, 正しい誤差になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    before: Optional[list[str]]
        前のモデルが重複を比べる列 (空なら手順が無く, None なら全ての列)
    after: Optional[list[str]]
        次のモデルが重複を比べる列

    Returns
    ----------
    None
    """
    # 最後の 20 行は, 使わない列 guess の他は同じ行の繰り返し
    rows = amount_rows(80).assign(shop=[f"s{at % 16:02d}" for at in range(80)])
    frame = pd.concat([rows, rows[-20:].assign(guess=-1.0)],
                      ignore_index=True)

    def recipe(columns: Optional[list[str]]) -> dict[str, Any]:
        chosen = {} if columns is None else {"columns": columns}
        steps = [
            {"op": "drop_columns", "columns": ["day", "guess"]},
            *([] if columns == [] else [{"op": "drop_duplicates", **chosen}]),
            {"op": "drop_columns", "columns": ["member", "shop"]},
        ]
        return {"target": "y", "task": "regression", "steps": steps}

    first, csv = add_split(client, tmp_path, frame=frame, **recipe(before))
    status, found = call(client, first, csv, tmp_path / "評価")
    assert status == 200 and found["reason"] is None, found
    side = found["evaluation"]
    train = pd.read_csv(found["rest"]["path"])
    second = add_model(client, tmp_path, "次", train, recipe(after),
                       [[1.0]], [0.5])
    view = post(client, first, evaluation_of(
        Path(side["path"]), options=side["options"]
    ), question=CHOOSE, other_bundle=second, set_aside=True)

    # どちらのモデルも, 取り分けた全ての行を自分の値で予測した誤差になる
    table = pd.read_csv(side["path"])
    for result, bias in ((view, 0.0), (view["other"], 0.5)):
        metric = result["measurement"]["metrics"][0]
        assert metric["value"] == pytest.approx(
            (table["x"] + bias - table["y"]).abs().mean()
        )
        assert metric["count"] == side["rows"]
    assert view["gap"] is not None


def test_measure_allows_blank_rows(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    取り分けた行に空の値があるか, 読み込みの設定で列を作っていても, 重複を除く
    手順のあるモデルを測れることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    bundle = add_amount(client, tmp_path, recipe={"steps": [
        {"op": "drop_duplicates", "columns": ["day"]}, DROP
    ]})
    csv = tmp_path / "rows.csv"
    frame = amount_rows()
    frame.loc[3, "x"] = None
    frame.to_csv(csv, index=False)
    view = post(client, bundle, evaluation_of(csv), set_aside=True)
    assert view["measurement"]["metrics"][0]["count"] == 39
    assert view["measurement"]["left_out"]["failed"] == 1

    # 読み込みの設定で作る列
    frame.drop(columns="x").to_csv(csv, index=False)
    made = {"name": "x", "column": "guess", "compare": ">", "value": 5}
    view = post(client, bundle, evaluation_of(csv, options={"derive": [made]}),
                set_aside=True)
    assert view["measurement"]["metrics"][0]["count"] == 40


@pytest.mark.parametrize("set_aside", [False, True])
@pytest.mark.parametrize(
    ("steps", "weight", "lost", "names"),
    [
        ([DROP], [1.0, 0.0], ["x"], "x"),
        ([DROP], [1.0, 0.0], ["x", "気温 (℃)"], "x, 気温 (℃)"),
        ([DROP, {"op": "standardize", "columns": ["x", "気温 (℃)"]}],
         [1.0, 0.0], ["x", "気温 (℃)"], "x, 気温 (℃)"),
        ([DROP, {"op": "condition", "column": "x", "name": "多い",
                 "compare": ">", "value": 5}],
         [1.0, 0.0, 0.0], ["x"], "x"),
        # 前の行の値から作った列の名前は, 元の列の名前にする
        (LAG, [1.0, 0.0, 0.0, 0.0], ["x"], "x"),
        (LAG, [1.0, 0.0, 0.0, 0.0], ["day"], "day"),
        ([{"op": "drop_columns", "columns": ["guess"]},
          {**LAG[1], "by": ["member"]},
          {"op": "drop_columns", "columns": ["day", "member"]}],
         [1.0, 0.0, 0.0, 0.0], ["member"], "member"),
        ([DROP, {"op": "drop_duplicates", "columns": ["x"]}],
         [1.0, 0.0], ["気温 (℃)"], "気温 (℃)"),
        # 元の表にある, 似た名前の列はそのまま
        ([DROP, {"op": "standardize", "columns": ["x"]}], [1.0, 0.0, 0.0],
         ["x_lag1"], "x_lag1"),
    ],
)
def test_measure_names_missing_columns(
    client: TestClient, tmp_path: Path,  # noqa: F811
    steps: list[dict[str, Any]], weight: list[float], lost: list[str],
    names: str, set_aside: bool
) -> None:
    """
    モデルが使う列が評価のデータに無ければ, 前処理の手順の名前でなく, 無い列の
    名前を挙げて断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    steps: list[dict[str, Any]]
        前処理の手順
    weight: list[float]
        層の重み
    lost: list[str]
        評価のデータから無くす列
    names: str
        文に出る列の名前
    set_aside: bool
        問題のデータから取り分けた評価の行か (前後の行を使うモデルは, 列が足り
        ていても測れないので, その理由を先に出す)

    Returns
    ----------
    None
    """
    frame = amount_rows().assign(**{"気温 (℃)": range(40)})
    if "x_lag1" in lost:
        frame["x_lag1"] = frame["x"] * 2.0
    bundle = add_model(client, tmp_path, "列", frame.iloc[:12], {
        "target": "y", "task": "regression", "steps": steps,
    }, [weight], [0.0])
    csv = tmp_path / "rows.csv"
    frame.iloc[12:].drop(columns=lost).to_csv(csv, index=False)
    evaluation = evaluation_of(csv)
    reason = (
        ASIDE_MODEL if set_aside and any(step["op"] == "lag" for step in steps)
        else MISSING_COLUMNS.format(names=names)
    )
    assert refused(client, bundle, evaluation, set_aside=set_aside) == reason
    # 比べる相手に足りないときの理由も同じ
    plain = add_model(client, tmp_path, "定数", frame.iloc[:12], {
        "target": "y", "task": "regression", "steps": [{
            "op": "drop_columns",
            "columns": [name for name in frame if name not in ("guess", "y")],
        }],
    }, [[1.0]], [0.0])
    view = post(client, plain, evaluation, question=CHOOSE,
                other_bundle=bundle, set_aside=set_aside)
    assert view["other"] == {"measurement": None, "reason": reason}
