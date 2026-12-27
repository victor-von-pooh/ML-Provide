"""
取り分けた評価の行に, 足した列の値を入れて書き出す API のテスト
"""

import shutil
from pathlib import Path
from typing import Any, Optional

import ml_inference
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from test_api import client  # noqa: F401
from test_measurements import (
    CHOOSE,
    add_model,
    amount_rows,
    evaluation_of,
    post,
)
from test_set_aside_api import DROP, SPLIT, add_split, call

from ml_provide import set_aside as set_aside_module
from ml_provide import widen as widen_module

# 学習が違う行の並びになる, 次の問題の分け方 (評価の行の半分以上が学習に入ら
# ないように, テスト用を多くする)
NEXT_SPLIT = {**SPLIT, "seed": 2, "valid": 0.1, "test": 0.7}


def grown_rows() -> pd.DataFrame:
    """
    amount_rows に, 前からある列では分からない列 extra を足した表を作る関数

    Returns
    ----------
    frame: pd.DataFrame
        extra を足し, 行の並びを変えた表
    """
    frame = amount_rows()
    frame["extra"] = frame["y"] - frame["x"]

    return frame.iloc[::-1].reset_index(drop=True)


def prepare(api: TestClient, root: Path) -> tuple[str, dict[str, Any], Path]:
    """
    前の問題の評価の行を取り分け, 列を足したデータを書く関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        作業のディレクトリ

    Returns
    ----------
    ready: tuple[str, dict[str, Any], Path]
        前の推論パッケージの id, 評価の行 (取り分けの evaluation), 列を足し
        たデータ
    """
    bundle, csv = add_split(api, root)
    status, found = call(api, bundle, csv, root / "取り分け")
    assert status == 200 and found["reason"] is None
    source = root / "列を足した.csv"
    grown_rows().to_csv(source, index=False)

    return bundle, found["evaluation"], source


def add_next(
    api: TestClient, root: Path, name: str = "次",
    frame: Optional[pd.DataFrame] = None
) -> str:
    """
    足した列も使って学習した, 次の問題の推論パッケージを登録する関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        実験を置くディレクトリ
    name: str = "次"
        名前
    frame: Optional[pd.DataFrame] = None
        学習に使う表 (省くと grown_rows)

    Returns
    ----------
    bundle: str
        推論パッケージの id. x と extra を足して必ず当てる
    """
    bundle = add_model(
        api, root, name, grown_rows() if frame is None else frame,
        {"target": "y", "task": "regression", "steps": [DROP],
         "split": NEXT_SPLIT},
        [[1.0, 1.0]], [0.0]
    )

    return bundle


def widen(
    api: TestClient, bundle: str, evaluation: dict[str, Any], source: Any,
    directory: Any, /, **more: Any
) -> tuple[int, dict[str, Any]]:
    """
    足した列の値を入れる API を呼ぶ関数 (more で上の項目も替えられる)

    Parameters
    ----------
    api: TestClient
        クライアント
    bundle: str
        前の推論パッケージの id
    evaluation: dict[str, Any]
        評価の行 (path と options)
    source: Any
        列を足したデータ
    directory: Any
        書き出すフォルダ
    **more: Any
        リクエストの他の項目

    Returns
    ----------
    answer: tuple[int, dict[str, Any]]
        状態の番号と, 返ってきた中身
    """
    response = api.post(f"/api/bundles/{bundle}/widen-evaluation", json={
        "evaluation": evaluation["path"],
        "evaluation_options": evaluation["options"],
        "source": str(source), "directory": str(directory), **more
    })

    return response.status_code, response.json()


def test_both_models_are_measured_on_the_same_rows(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    次のモデルが学習に使った行を外した評価の表が返り, 前のモデルも次のモデル
    も, その全ての行で測れることを確かめる関数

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
    previous, evaluation, source = prepare(client, tmp_path)
    learned = add_next(client, tmp_path)
    directory = tmp_path / "まだ無い" / "評価"
    status, found = widen(client, previous, evaluation, source, directory,
                          learned_bundle=learned)
    assert status == 200
    assert set(found) == {
        "evaluation", "rest", "total", "left_out", "corrected", "columns",
        "reason"
    }
    assert found["reason"] is None and found["rest"] is None
    assert found["columns"] == ["extra"]
    side = found["evaluation"]
    assert found["total"] == 12
    assert found["left_out"] == {
        "learned": 12 - side["rows"], "undecided": 0, "missing": 0
    }
    assert 6 <= side["rows"] < 12
    assert Path(side["path"]).parent == directory.resolve()
    table = pd.read_csv(side["path"])
    assert (table["extra"] == table["y"] - table["x"]).all()

    # 同じ行で比べられ, 学習に使った行は 1 つも無い
    view = post(client, learned, evaluation_of(
        Path(side["path"]), options=side["options"]
    ), question=CHOOSE, other_bundle=previous, set_aside=True)
    for measurement in (view["measurement"], view["other"]["measurement"]):
        assert measurement["metrics"][0]["count"] == side["rows"]
        assert set(measurement["left_out"].values()) == {0}
    assert view["measurement"]["metrics"][0]["value"] == pytest.approx(0)
    assert view["other"]["measurement"]["metrics"][0]["value"] == (
        pytest.approx((table["x"] - table["y"]).abs().mean())
    )


def test_rest_is_returned_before_learning(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    学習の前なら, 評価の全ての行と, それを除いた残りの行が返り, 読み込みの
    設定が効くことを確かめる関数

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
    previous, evaluation, source = prepare(client, tmp_path)
    source.write_text(source.read_text(encoding="utf-8"), encoding="cp932")
    status, found = widen(
        client, previous, evaluation, source, tmp_path / "評価",
        options={"derive": [{"name": "多い", "column": "extra",
                             "compare": ">", "value": 0}]}
    )
    assert status == 200 and found["reason"] is None
    sides = [found[side] for side in ("evaluation", "rest")]
    assert [side["rows"] for side in sides] == [12, 28]
    assert all(side["options"]["derive"] for side in sides)
    tables = [pd.read_csv(side["path"], encoding=side["options"]["encoding"])
              for side in sides]
    assert sorted(pd.concat(tables)["x"]) == sorted(amount_rows()["x"])


@pytest.mark.parametrize("case", ["same", "edited", "folder"])
def test_reason_is_returned(
    client: TestClient, tmp_path: Path, case: str  # noqa: F811
) -> None:
    """
    列の値を入れられないときはエラーにせず, 理由を返して何も残さないことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    case: str
        足した列の無いデータで学習したモデル, 学習の後に変わったデータ,
        フォルダのどれか

    Returns
    ----------
    None
    """
    previous, evaluation, source = prepare(client, tmp_path)
    more: dict[str, Any] = {}
    if case == "same":
        more["learned_bundle"], source = add_split(client, tmp_path, "同じ列")
    elif case == "edited":
        more["learned_bundle"] = add_next(client, tmp_path)
        frame = grown_rows()
        frame.assign(extra=frame["extra"] + 0.5).to_csv(source, index=False)
    else:
        source = tmp_path / "folder"
        source.mkdir()
    status, found = widen(client, previous, evaluation, source,
                          tmp_path / "まだ無い" / "評価", **more)
    assert status == 200
    assert found["evaluation"] is None and found["rest"] is None
    assert found["reason"].endswith("新しい列の値を入れられません。")
    assert not (tmp_path / "まだ無い").exists()


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"evaluation": " "}, widen_module.NO_EVALUATION),
        ({"source": " "}, widen_module.NO_SOURCE),
        ({"directory": " "}, set_aside_module.NO_DIRECTORY),
        ({"evaluation": "{root}/無い.csv"}, "{root}/無い.csv がありません。"),
        ({"source": "{root}/無い.csv"}, "{root}/無い.csv がありません。"),
        ({"directory": "{root}/取り分け"},
         set_aside_module.EXISTS.format(directory="{root}/取り分け")),
        ({"directory": "{source}/評価"},
         set_aside_module.UNWRITABLE.format(directory="{source}/評価")),
        ({"directory": "{bundle}/評価"}, set_aside_module.INSIDE),
        ({"source": "{root}/空.csv"}, "空.csv は空です。"),
        ({"evaluation": "{root}/空.csv"},
         "評価のデータ 空.csv を表として読めません (空.csv は空です)。"),
        ({"source": "{root}/別.csv", "learned_bundle": "{learned}"},
         widen_module.NO_COLUMNS.format(names="extra")),
    ],
)
def test_wrong_places_are_refused(
    client: TestClient, tmp_path: Path,  # noqa: F811
    changed: dict[str, str], reason: str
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
    changed: dict[str, str]
        リクエストのうち, 替える項目
    reason: str
        断る文

    Returns
    ----------
    None
    """
    previous, evaluation, source = prepare(client, tmp_path)
    learned = add_next(client, tmp_path)
    (tmp_path / "空.csv").write_text("", encoding="utf-8")
    amount_rows().to_csv(tmp_path / "別.csv", index=False)
    places = {
        "root": tmp_path.resolve(), "source": source.resolve(),
        "learned": learned,
        "bundle": client.get(f"/api/bundles/{learned}").json()["path"],
    }
    before = sorted(tmp_path.rglob("*"))
    more = {key: value.format(**places) for key, value in changed.items()}
    status, found = widen(client, previous, evaluation, source,
                          tmp_path / "評価", **more)
    assert (status, found["detail"]) == (400, reason.format(**places))
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize("role", ["evaluation", "source"])
def test_encoding_is_explained(
    client: TestClient, tmp_path: Path, role: str  # noqa: F811
) -> None:
    """
    どちらのファイルの文字コードが違っても, 読めないファイルの名前を挙げた文で
    断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    role: str
        文字コードの違うファイル

    Returns
    ----------
    None
    """
    previous, evaluation, source = prepare(client, tmp_path)
    wrong = source if role == "source" else Path(evaluation["path"])
    pd.read_csv(wrong).assign(member="会員").to_csv(
        wrong, index=False, encoding="cp932"
    )
    evaluation["options"] = {**evaluation["options"], "encoding": "utf-8"}
    status, found = widen(client, previous, evaluation, source,
                          tmp_path / "評価", options={"encoding": "utf-8"})
    assert status == 400
    assert (
        f"{wrong.name} は文字コード「utf-8」では読めません。読み込みの設定で"
        "文字コードを選び直してください"
    ) in found["detail"]


@pytest.mark.parametrize("missing", ["previous", "learned"])
def test_unknown_bundle_is_not_found(
    client: TestClient, tmp_path: Path, missing: str  # noqa: F811
) -> None:
    """
    登録の無い推論パッケージは 404 で断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    missing: str
        登録の無い側

    Returns
    ----------
    None
    """
    previous, evaluation, source = prepare(client, tmp_path)
    ids = ("無い", None) if missing == "previous" else (previous, "無い")
    status, found = widen(client, ids[0] or "", evaluation, source,
                          tmp_path / "評価", learned_bundle=ids[1])
    assert (status, found["detail"]) == (
        404, "推論パッケージ 無い が見つかりません。"
    )
    assert not (tmp_path / "評価").exists()


@pytest.mark.parametrize(
    "changed", ["evaluation", "source", "previous", "learned"]
)
def test_change_while_writing_is_noticed(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    """
    書き出している間に, 読んだファイルか推論パッケージのどれが変わっても,
    書いた表を消して断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        列の値を入れる関数の置き換え
    changed: str
        途中で変わるもの

    Returns
    ----------
    None
    """
    previous, evaluation, source = prepare(client, tmp_path)
    learned = add_next(client, tmp_path)
    original = ml_inference.widen_evaluation

    def changing(*args: Any) -> dict[str, Any]:
        found: dict[str, Any] = original(*args)
        assert found["evaluation"] is not None
        if changed in ("evaluation", "source"):
            file = source if changed == "source" else evaluation["path"]
            with open(file, "a", encoding="utf-8") as opened:
                opened.write("\n")
        else:
            bundle = previous if changed == "previous" else learned
            place = client.get(f"/api/bundles/{bundle}").json()["path"]
            (Path(place) / "memo.txt").write_text("変更", encoding="utf-8")

        return found

    monkeypatch.setattr(ml_inference, "widen_evaluation", changing)
    directory = tmp_path / "まだ無い" / "評価"
    status, found = widen(client, previous, evaluation, source, directory,
                          learned_bundle=learned)
    assert (status, found["detail"]) == (
        400, widen_module.CHANGED if changed in ("evaluation", "source")
        else widen_module.REBUILT
    )
    assert not directory.parent.exists()


def test_broken_bundle_is_explained(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    学習した推論パッケージのファイルが壊れていれば, 書き出さずに断ることを確
    かめる関数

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
    previous, evaluation, source = prepare(client, tmp_path)
    learned = add_next(client, tmp_path)
    place = client.get(f"/api/bundles/{learned}").json()["path"]
    shutil.rmtree(Path(place) / "dataset")
    status, _ = widen(client, previous, evaluation, source,
                      tmp_path / "評価", learned_bundle=learned)
    assert status == 400
    assert not (tmp_path / "評価").exists()
