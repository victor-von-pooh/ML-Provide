"""
取り分けた評価に, 後から集めたデータを足して書き出す API のテスト
"""

import json
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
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
from test_set_aside_api import DROP, LAG, SPLIT, add_split, call

from ml_provide import add_items as add_items_module
from ml_provide import measure as measure_module
from ml_provide import set_aside as set_aside_module
from ml_provide.reasons import UNREADABLE_FILE

# 足さなかった行が無いときの, 理由ごとの数
NONE = {"learned": 0, "rest": 0, "grouped": 0, "repeated": 0, "undecided": 0,
        "unlabeled": 0, "failed": 0}

# 名前に波括弧があっても, 文に名前を入れるときに崩れないことを一緒に確かめる
SECOND = "次 {names}"


def told(reason: str, model: str = SECOND) -> str:
    """
    1 つのモデルのことの理由に, モデルの名前を付けた文を返す関数

    Parameters
    ----------
    reason: str
        理由
    model: str = SECOND
        文に出る名前

    Returns
    ----------
    text: str
        文
    """
    text = add_items_module.MODEL_REASON.format(model=model, reason=reason)

    return text


@dataclass
class Case:
    # 作業のディレクトリ
    root: Path
    # 評価を取り分けた前のモデルと, 新しい行も使って学習した次のモデルの id
    previous: str
    following: str
    # 取り分けの evaluation と rest
    evaluation: dict[str, Any]
    rest: dict[str, Any]
    # 次のモデルの学習に渡したデータ
    trained: Path
    # 足すデータ
    source: Path

    def models(self) -> list[dict[str, Any]]:
        """
        比べる 2 つのモデルを, リクエストの形で返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        models: list[dict[str, Any]]
            前のモデルと次のモデル
        """
        models = [
            {"bundle": self.previous, "source": self.rest["path"],
             "options": self.rest["options"]},
            {"bundle": self.following, "source": str(self.trained)},
        ]

        return models


def fresh_rows() -> pd.DataFrame:
    """
    評価を取り分けた後に集めた 20 行を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    frame: pd.DataFrame
        amount_rows の 40 行のどれとも, 日付も人も違う行
    """
    frame = amount_rows(60).iloc[40:].reset_index(drop=True)

    return frame


def prepare(api: TestClient, root: Path) -> Case:
    """
    評価の行を取り分け, 残りの行と新しい 6 行で次のモデルを学習する関数

    Parameters
    ----------
    api: TestClient
        クライアント
    root: Path
        作業のディレクトリ

    Returns
    ----------
    case: Case
        2 つのモデル, 評価, 足すデータ (新しい 20 行)
    """
    previous, csv = add_split(api, root)
    status, found = call(api, previous, csv, root / "取り分け")
    assert status == 200 and found["reason"] is None
    train = pd.concat([pd.read_csv(found["rest"]["path"]), fresh_rows()[:6]])
    following = add_model(
        api, root, SECOND, train,
        {"target": "y", "task": "regression", "steps": [DROP],
         "split": {**SPLIT, "seed": 2}},
        [[1.0]], [0.5]
    )
    source = root / "新しい行.csv"
    fresh_rows().to_csv(source, index=False)
    case = Case(root, previous, following, found["evaluation"],
                found["rest"], root / SECOND / "train.csv", source)

    return case


def add(
    api: TestClient, case: Case, directory: Any, **more: Any
) -> tuple[int, dict[str, Any]]:
    """
    評価にデータを足す API を呼ぶ関数

    Parameters
    ----------
    api: TestClient
        クライアント
    case: Case
        2 つのモデルと, 評価, 足すデータ
    directory: Any
        書き出すフォルダ
    **more: Any
        リクエストの, 替えるか足す項目

    Returns
    ----------
    answer: tuple[int, dict[str, Any]]
        状態の番号と, 返ってきた中身
    """
    response = api.post("/api/evaluations/add-items", json={
        "evaluation": case.evaluation["path"],
        "evaluation_options": case.evaluation["options"],
        "source": str(case.source), "models": case.models(),
        "directory": str(directory), **more
    })

    return response.status_code, response.json()


def place_of(api: TestClient, bundle: str) -> Path:
    """
    推論パッケージのディレクトリを返す関数

    Parameters
    ----------
    api: TestClient
        クライアント
    bundle: str
        推論パッケージの id

    Returns
    ----------
    place: Path
        ディレクトリ
    """
    place = Path(api.get(f"/api/bundles/{bundle}").json()["path"])

    return place


def test_unreadable_column_name_is_refused(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    対の無い文字の入った列の名前は, 理由を付けて断ることを確かめる関数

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
    case = prepare(client, tmp_path)
    response = client.post(
        "/api/evaluations/add-items",
        content=json.dumps({
            "evaluation": case.evaluation["path"],
            "evaluation_options": case.evaluation["options"],
            "source": str(case.source), "models": case.models(),
            "key_columns": ["会員\ud800"], "directory": str(tmp_path / "評価")
        }),
        headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 400, response.text
    assert response.json()["detail"] == add_items_module.BROKEN_KEY
    assert not (tmp_path / "評価").exists()


def test_both_models_are_measured_on_longer_evaluation(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    どれかのモデルが学習に使った行を除いた新しい行が, 今の評価の後ろに足さ
    れ, 返った場所と設定のまま, 両方のモデルで全ての行を測れることを確かめる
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
    case = prepare(client, tmp_path)
    old = Path(case.evaluation["path"])
    kept = old.read_bytes()

    # 残りの 3 行, 今の評価の 2 行, 新しい 20 行 (初めの 6 行は, 次のモデル
    # だけの学習に渡したもの)
    pd.concat([
        pd.read_csv(case.rest["path"])[:3], pd.read_csv(old)[:2],
        fresh_rows().assign(memo="使わない列")
    ]).to_csv(case.source, index=False)
    directory = tmp_path / "まだ無い" / "評価"
    status, found = add(client, case, directory)
    assert status == 200, found
    assert set(found) == {
        "evaluation", "before", "given", "added", "left_out",
        "unused_columns", "unit", "notes", "reason", "reason_model"
    }
    left_out = found["left_out"]
    assert left_out["learned"] + left_out["rest"] == 3 + 6
    assert left_out["learned"] >= 3
    assert left_out == {**NONE, "learned": left_out["learned"],
                        "rest": left_out["rest"], "repeated": 2}
    assert (found["before"], found["given"], found["added"]) == (12, 25, 14)
    assert found["reason"] is None and found["unit"] == "行"
    assert found["unused_columns"] == ["memo"]

    # 今の評価のファイルは変わらず, 同じ行が新しい評価の先頭にそのまま残る
    side = found["evaluation"]
    path = Path(side["path"])
    assert path.is_absolute() and path.parent == directory.resolve()
    assert old.read_bytes() == kept and path.read_bytes().startswith(kept)
    table = pd.read_csv(path)
    assert side["rows"] == len(table) == 26
    assert table["x"][12:].tolist() == fresh_rows()["x"][6:].tolist()

    # どちらのモデルも, 足した全ての行を自分の値で測れる
    view = post(client, case.following, evaluation_of(
        path, options=side["options"], loader=side["loader"]
    ), question=CHOOSE, other_bundle=case.previous, set_aside=True)
    for result, bias in ((view, 0.5), (view["other"], 0.0)):
        measurement = result["measurement"]
        assert measurement["learned_checked"] is True
        assert set(measurement["left_out"].values()) == {0}
        assert measurement["metrics"][0]["count"] == 26
        assert measurement["metrics"][0]["value"] == pytest.approx(
            (table["x"] + bias - table["y"]).abs().mean()
        )
    assert view["gap"] is not None


def test_every_model_counts(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    渡した全てのモデルを照らすことを確かめる関数 (次のモデルを渡さないと, その
    学習に使った行も足される)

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
    case = prepare(client, tmp_path)
    counts = []
    for name, models in (("前だけ", case.models()[:1]),
                         ("両方", case.models())):
        status, found = add(client, case, tmp_path / name, models=models)
        assert status == 200 and found["reason"] is None
        counts.append(found["added"])
    assert counts == [20, 14]


def test_options_and_keys_are_passed(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    今の評価, 足すデータ, 学習に渡したデータのそれぞれの読み込みの設定が効き,
    同じ人の行が外れることを確かめる関数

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
    case = prepare(client, tmp_path)

    # 新しい行のうち 4 行を, 前のモデルが学習に使った人の行にする
    member = pd.read_csv(case.rest["path"])["member"].iloc[0]
    frame = fresh_rows()
    frame.loc[16:, "member"] = member
    frame.to_csv(case.source, index=False)

    # どのファイルも, 列の名前の行の前に, 数の違う説明の行がある
    def titled(path: Path, count: int) -> dict[str, Any]:
        text = path.read_text(encoding="utf-8")
        path.write_text("説明,1,2,3,4\n" * count + text, encoding="utf-8")
        shape = {"header_row": count, "data_start": count + 1}

        return shape

    models = case.models()
    models[0]["options"] = titled(Path(case.rest["path"]), 1)
    models[1]["options"] = titled(case.trained, 2)
    status, found = add(
        client, case, tmp_path / "評価", models=models,
        evaluation_options=titled(Path(case.evaluation["path"]), 3),
        options=titled(case.source, 4), key_columns=["member"]
    )
    assert status == 200 and found["reason"] is None, found
    assert found["left_out"]["grouped"] == 4 and found["added"] == 10
    side = found["evaluation"]
    table = pd.read_csv(side["path"], skiprows=3)
    assert len(table) == side["rows"] == 22
    assert member not in table["member"][12:].tolist()


@pytest.mark.parametrize("case_name", ["known", "former", "edited", "order"])
def test_reason_is_returned(
    client: TestClient, tmp_path: Path, case_name: str  # noqa: F811
) -> None:
    """
    足せないときはエラーにせず, 理由を返して何も残さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    case_name: str
        もうある行だけのデータ, 学習の後に変わったデータ (前のモデルと次のモデ
        ル), 前の行を使うモデルのどれか

    Returns
    ----------
    None
    """
    case = prepare(client, tmp_path)
    models = case.models()
    if case_name == "known":
        shutil.copy(case.rest["path"], case.source)
    elif case_name in ("former", "edited"):
        place = case.trained if case_name == "edited" else (
            Path(case.rest["path"])
        )
        frame = pd.read_csv(place)
        frame.assign(x=frame["x"] + 0.5).to_csv(place, index=False)
    else:
        models[1]["bundle"] = add_model(
            client, tmp_path, "前の行", pd.read_csv(case.rest["path"]),
            {"target": "y", "task": "regression", "steps": LAG,
             "split": SPLIT}, [[1.0, 0.0, 0.0]], [0.0]
        )
    before = sorted(tmp_path.rglob("*"))
    status, found = add(client, case, tmp_path / "まだ無い" / "評価",
                        models=models)
    assert status == 200, found
    assert found["evaluation"] is None and found["added"] == 0
    assert isinstance(found["reason"], str) and found["reason"].endswith("。")

    # 1 つのモデルのことなら, そのモデルの名前がある
    name, place = {
        "former": ("元", 0), "edited": (SECOND, 1), "order": ("前の行", 1)
    }.get(case_name, (None, None))
    assert found["reason_model"] == place
    assert found["reason"].startswith(told("", str(name))) == (name is not None)
    assert sorted(tmp_path.rglob("*")) == before


@pytest.mark.parametrize(
    ("changed", "reason"),
    [
        ({"models": []}, "比べるモデルを 1 つ以上選んでください。"),
        ({"evaluation": " "}, add_items_module.NO_EVALUATION),
        ({"source": " "}, add_items_module.NO_SOURCE),
        ({"trained": " "},
         add_items_module.NO_TRAINED.format(model=SECOND)),
        ({"directory": " "}, add_items_module.NO_DIRECTORY),
        ({"evaluation": "<root>/無い.csv"}, "<root>/無い.csv がありません。"),
        ({"source": "<root>/無い.csv"}, "<root>/無い.csv がありません。"),
        ({"trained": "<root>/無い.csv"}, told("<root>/無い.csv がありません。")),
        ({"directory": "<root>/取り分け"},
         set_aside_module.EXISTS.format(directory="<root>/取り分け")),
        ({"directory": "<source>/評価"},
         set_aside_module.UNWRITABLE.format(directory="<source>/評価")),
        ({"directory": "<previous>/評価"}, set_aside_module.INSIDE),
        ({"directory": "<following>/評価"}, set_aside_module.INSIDE),
        ({"directory": "<previous>/dataset/中/評価"}, set_aside_module.INSIDE),
        ({"trained": "<root>/空.csv"}, told("空.csv は空です。")),
        ({"source": "<root>/空.csv"}, "空.csv は空です。"),
        ({"evaluation": "<root>/空.csv"}, "空.csv は空です。"),
        ({"source": "<root>/壊れた.xlsx"},
         UNREADABLE_FILE.format(name="壊れた.xlsx")),
        ({"evaluation": "<root>/壊れた.xlsx"},
         UNREADABLE_FILE.format(name="壊れた.xlsx")),
        ({"source": "無い\0.csv"},
         set_aside_module.UNOPENED.format(path="無い\0.csv")),
        ({"evaluation": "x" * 300},
         set_aside_module.UNOPENED.format(path="x" * 300)),
        ({"directory": "<root>/" + "x" * 300},
         set_aside_module.UNOPENED.format(path="<root>/" + "x" * 300)),
        ({"trained": "<root>/輪/行.csv"},
         set_aside_module.UNOPENED.format(path="<root>/輪/行.csv")),
        ({"source": "<root>/列なし.csv"},
         "足すデータに、今の評価にある列 (x) がありません。列の名前をそろえて"
         "ください。"),
        ({"key_columns": ["会員"]},
         "同じ人や物を表す列 (会員) が、今の評価にありません。"),
    ],
)
def test_wrong_requests_are_refused(
    client: TestClient, tmp_path: Path,  # noqa: F811
    changed: dict[str, Any], reason: str
) -> None:
    """
    モデル, データ, 書き出す場所が使えなければ, 直し方の分かる文で断り, 何も
    残さないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    changed: dict[str, Any]
        リクエストのうち, 替える項目 (trained は次のモデルの学習に渡した
        データ)
    reason: str
        断る文

    Returns
    ----------
    None
    """
    case = prepare(client, tmp_path)
    (tmp_path / "空.csv").write_text("", encoding="utf-8")
    (tmp_path / "壊れた.xlsx").write_bytes(b"PK\x03\x04")
    (tmp_path / "輪").symlink_to(tmp_path / "輪")
    fresh_rows().drop(columns="x").to_csv(tmp_path / "列なし.csv", index=False)
    places = {
        "<root>": tmp_path.resolve(), "<source>": case.source.resolve(),
        "<previous>": place_of(client, case.previous),
        "<following>": place_of(client, case.following),
    }

    def filled(text: Any) -> Any:
        for mark, place in places.items():
            text = (text.replace(mark, str(place)) if isinstance(text, str)
                    else text)

        return text

    more = {"directory": str(tmp_path / "まだ無い" / "評価"), **{
        key: filled(value) for key, value in changed.items()
    }}
    trained = more.pop("trained", None)
    if trained is not None:
        more["models"] = [case.models()[0],
                          {**case.models()[1], "source": trained}]
    before = sorted(tmp_path.rglob("*"))
    status, found = add(client, case, **more)
    assert (status, found["detail"]) == (400, filled(reason))
    assert sorted(tmp_path.rglob("*")) == before


def test_encoding_is_explained(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    2 つ目のモデルの学習に渡したデータの文字コードが違っても, このアプリの画面
    の案内に書き換えない文で断ることを確かめる関数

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
    case = prepare(client, tmp_path)
    pd.read_csv(case.trained).assign(member="会員").to_csv(
        case.trained, index=False, encoding="cp932"
    )
    models = case.models()
    models[1]["options"] = {"encoding": "utf-8"}
    status, found = add(client, case, tmp_path / "評価", models=models)
    assert (status, found["detail"]) == (400, told(
        "train.csv は文字コード「utf-8」では読めません。読み込みの設定で文字"
        "コードを選び直してください。"
    ))


@pytest.mark.parametrize("place", [0, 1])
def test_unknown_bundle_is_not_found(
    client: TestClient, tmp_path: Path, place: int  # noqa: F811
) -> None:
    """
    登録の無い推論パッケージが 1 つでもあれば, 404 で断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    place: int
        登録の無いモデルの位置

    Returns
    ----------
    None
    """
    case = prepare(client, tmp_path)
    models = case.models()
    models[place]["bundle"] = "無い"
    status, found = add(client, case, tmp_path / "評価", models=models)
    assert (status, found["detail"]) == (
        404, "推論パッケージ 無い が見つかりません。"
    )
    assert not (tmp_path / "評価").exists()


@pytest.mark.parametrize(("place", "name"), [(0, "元"), (1, SECOND)])
def test_broken_bundle_is_explained(
    client: TestClient, tmp_path: Path, place: int, name: str  # noqa: F811
) -> None:
    """
    推論パッケージのファイルが壊れているか, 学習に渡したデータを読む権限が無けれ
    ば, どのモデルのことかを挙げて, 書き出さずに断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    place: int
        使えないモデルの位置
    name: str
        文に出るモデルの名前

    Returns
    ----------
    None
    """
    case = prepare(client, tmp_path)
    model = case.models()[place]
    trained = Path(model["source"])
    trained.chmod(0)
    status, found = add(client, case, tmp_path / "評価")
    trained.chmod(0o600)
    assert (status, found["detail"]) == (
        400, told(UNREADABLE_FILE.format(name=trained.name), name)
    )
    dataset = place_of(client, model["bundle"]) / "dataset"
    shutil.rmtree(dataset)
    status, found = add(client, case, tmp_path / "評価")
    assert (status, found["detail"]) == (400, told(
        f"{dataset} に dataset.yaml がありません。", name
    ))
    assert not (tmp_path / "評価").exists()


def test_place_of_lost_bundle_is_not_used(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    比べない推論パッケージの置き場所が今だけ無くても, その中には書き出さず, 外に
    は書き出せることを確かめる関数 (中に書くと, 登録を消したときに一緒に消える)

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
    case = prepare(client, tmp_path)
    lost = place_of(client, case.following)
    shutil.rmtree(lost)
    models = case.models()[:1]
    # (同じ場所になる OS があるので, 大文字と小文字だけが違う名前も断る)
    other = lost.parent.with_name(lost.parent.name.swapcase()) / lost.name
    for directory in (lost, lost / "中" / "評価", other / "評価"):
        status, found = add(client, case, directory, models=models)
        assert (status, found["detail"]) == (400, set_aside_module.INSIDE)
        assert not lost.exists()
    status, found = add(client, case, tmp_path / "評価", models=models)
    assert status == 200 and found["reason"] is None, found


def test_place_of_linked_bundle_is_not_used(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    推論パッケージをほかの場所に移してリンクを置いていても, その深い所にも書き出
    さないことを確かめる関数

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
    case = prepare(client, tmp_path)
    place = place_of(client, case.following)
    moved = tmp_path / "移した先"
    place.rename(moved)
    place.symlink_to(moved)
    before = sorted(moved.rglob("*"))
    for directory in (place, moved / "dataset" / "中" / "評価"):
        status, found = add(client, case, directory / "評価")
        assert (status, found["detail"]) == (400, set_aside_module.INSIDE)
    assert sorted(moved.rglob("*")) == before


@pytest.mark.parametrize("key", ["evaluation", "source"])
def test_unreadable_shared_data_is_not_of_a_model(
    client: TestClient, tmp_path: Path, key: str  # noqa: F811
) -> None:
    """
    今の評価か足すデータを読む権限が無いときは, モデルの名前を付けずに断ることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    key: str
        読めないデータ

    Returns
    ----------
    None
    """
    case = prepare(client, tmp_path)
    place = {"evaluation": Path(case.evaluation["path"]),
             "source": case.source}[key]
    place.chmod(0)
    status, found = add(client, case, tmp_path / "評価")
    place.chmod(0o600)
    assert (status, found["detail"]) == (
        400, UNREADABLE_FILE.format(name=place.name)
    )
    assert not (tmp_path / "評価").exists()


@pytest.mark.parametrize("key", ["evaluation", "source", "directory"])
def test_broken_letters_are_refused(
    client: TestClient, tmp_path: Path, key: str  # noqa: F811
) -> None:
    """
    画面に返せない文字の入った場所も, 直し方の分かる文で断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    key: str
        場所の項目

    Returns
    ----------
    None
    """
    case = prepare(client, tmp_path)
    body = {
        "evaluation": case.evaluation["path"], "source": str(case.source),
        "directory": str(tmp_path / "評価"), "models": case.models(),
        key: "\ud800.csv"
    }
    response = client.post(
        "/api/evaluations/add-items", content=json.dumps(body),
        headers={"content-type": "application/json"}
    )
    assert (response.status_code, response.json()["detail"]) == (
        400, set_aside_module.UNOPENED.format(path="?.csv")
    )


@pytest.mark.parametrize(
    ("lacking", "names"),
    [
        # 前のモデルのデータだけ, 次のモデルのデータだけに, 使う列が無い
        ({"前": "x"}, "x"), ({"次": "x"}, "x"),
        # 次のモデルだけが使う列が, 同じファイルを渡した両方に無い
        ({"前": "extra", "次": "extra"}, "extra"),
        ({"次": "extra"}, "extra"),
    ],
)
def test_lacking_columns_name_the_model(
    client: TestClient, tmp_path: Path,  # noqa: F811
    lacking: dict[str, str], names: str
) -> None:
    """
    学習に渡したデータに使う列が無ければ, どのモデルのデータに無いかを挙げて
    断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    lacking: dict[str, str]
        列の無いデータを渡すモデルから, 無い列の名前
    names: str
        文に出る列の名前

    Returns
    ----------
    None
    """
    case = prepare(client, tmp_path)

    # 前のモデルは x だけ, 次のモデルは x と extra を使う. 評価と足すデータ
    # にはどの列もある
    wide = pd.read_csv(case.rest["path"]).assign(extra=1.0)
    recipe = {"target": "y", "task": "regression",
              "split": {**SPLIT, "seed": 2}}
    following = add_model(client, tmp_path, "列の多い {names}", wide,
                          {**recipe, "steps": [DROP]}, [[1.0, 0.0]], [0.0])
    evaluation = tmp_path / "列を足した評価.csv"
    for source, target in ((case.evaluation["path"], evaluation),
                           (case.source, case.source)):
        pd.read_csv(source).assign(extra=1.0).to_csv(target, index=False)
    sources = {"前": Path(case.rest["path"]),
               "次": tmp_path / "列の多い {names}" / "train.csv"}
    for model, name in lacking.items():
        sources[model] = tmp_path / f"{name} の無いデータ.csv"
        wide.drop(columns=name).to_csv(sources[model], index=False)
    status, found = add(
        client, case, tmp_path / "評価", evaluation=str(evaluation), models=[
            {"bundle": case.previous, "source": str(sources["前"])},
            {"bundle": following, "source": str(sources["次"])},
        ]
    )
    guilty = "次" if "次" in lacking else "前"
    assert (status, found["detail"]) == (
        400, add_items_module.NO_COLUMNS.format(
            model="元" if guilty == "前" else "列の多い {names}",
            file=sources[guilty].name, names=names
        )
    )
    assert not (tmp_path / "評価").exists()


def test_models_of_same_name_are_numbered(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    比べるモデルの名前が同じでも, 何番目のモデルのデータのことかが分かることと,
    読み込みの設定の違いも理由になることを確かめる関数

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
    case = prepare(client, tmp_path)
    first, second = case.models()
    lost = tmp_path / "無い.csv"
    again = {**second, "source": str(lost)}
    status, found = add(client, case, tmp_path / "評価",
                        models=[first, second, again])
    assert (status, found["detail"]) == (400, told(
        f"{lost.resolve()} がありません。", f"{SECOND} (3 つ目)"
    ))
    again = {**second, "options": {"header_row": 2, "data_start": 3}}
    status, found = add(client, case, tmp_path / "評価",
                        models=[second, first, again])
    assert status == 400
    assert f"モデル「{SECOND} (3 つ目)」" in found["detail"]

    # 足せない理由でも同じ
    frame = pd.read_csv(case.trained)
    changed = tmp_path / "変えた.csv"
    frame.assign(x=frame["x"] + 0.5).to_csv(changed, index=False)
    again = {**second, "source": str(changed)}
    status, found = add(client, case, tmp_path / "評価",
                        models=[first, second, again])
    assert status == 200 and found["reason_model"] == 2, found
    assert found["reason"].startswith(told("", f"{SECOND} (3 つ目)"))


def test_rebuilt_model_of_same_name_is_numbered(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    名前が同じ 2 つのモデルの片方が途中で作り直されたら, 何番目かが分かることを確
    かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        データを足す関数の置き換え

    Returns
    ----------
    None
    """
    case = prepare(client, tmp_path)
    twin = add_model(
        client, tmp_path / "別", SECOND, pd.read_csv(case.trained),
        {"target": "y", "task": "regression", "steps": [DROP],
         "split": {**SPLIT, "seed": 3}}, [[1.0]], [0.1]
    )
    models = [case.models()[1], {
        "bundle": twin, "source": str(tmp_path / "別" / SECOND / "train.csv")
    }]
    original = ml_inference.add_evaluation_items

    def changing(*args: Any) -> dict[str, Any]:
        found: dict[str, Any] = original(*args)
        write_more(place_of(client, twin))

        return found

    monkeypatch.setattr(ml_inference, "add_evaluation_items", changing)
    status, found = add(client, case, tmp_path / "評価", models=models)
    assert (status, found["detail"]) == (
        400, add_items_module.REBUILT.format(model=f"{SECOND} (2 つ目)")
    )
    assert not (tmp_path / "評価").exists()


def test_name_of_data_is_from_library(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    1 つのモデルのことの失敗では, 元の例外の文でなく, どのデータのことかを直した
    文を出すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        データを足す関数の置き換え

    Returns
    ----------
    None
    """
    case = prepare(client, tmp_path)

    def failing(*args: Any) -> None:
        origin = ValueError("評価のデータに、列が 1 つもありません。")
        raise ml_inference.ModelDataError(
            "学習に渡したデータに、列が 1 つもありません。", 0
        ) from origin

    monkeypatch.setattr(ml_inference, "add_evaluation_items", failing)
    status, found = add(client, case, tmp_path / "評価")
    assert (status, found["detail"]) == (400, told(
        "学習に渡したデータに、列が 1 つもありません。", "元"
    ))


def test_made_columns_are_named_by_origin(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    前の行の値から作った列が足りなければ, そのモデルの手順を見て, 元の列の名前を挙
    げることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        データを足す関数の置き換え

    Returns
    ----------
    None
    """
    case = prepare(client, tmp_path)
    models = case.models()
    models[1]["bundle"] = add_model(
        client, tmp_path, "前の行", pd.read_csv(case.rest["path"]),
        {"target": "y", "task": "regression", "steps": LAG, "split": SPLIT},
        [[1.0, 0.0, 0.0]], [0.0]
    )

    def failing(*args: Any) -> None:
        origin = ValueError(
            "前処理の後に、学習に使う列が足りません: x_lag1 (元のデータと同じ"
            "列を渡してください。)"
        )
        raise ml_inference.ModelDataError(str(origin), 1) from origin

    monkeypatch.setattr(ml_inference, "add_evaluation_items", failing)
    status, found = add(client, case, tmp_path / "評価", models=models)
    assert (status, found["detail"]) == (
        400, add_items_module.NO_COLUMNS.format(
            model="前の行", file=case.trained.name, names="x"
        )
    )


def test_columns_the_evaluation_lacks(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    次のモデルの学習に使った列が今の評価に無ければ, 列の名前と直し方を挙げて
    断ることを確かめる関数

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
    case = prepare(client, tmp_path)
    models = case.models()
    models[1] = {"source": str(tmp_path / "列の多い" / "train.csv"),
                 "bundle": add_model(
        client, tmp_path, "列の多い",
        pd.read_csv(case.rest["path"]).assign(extra=1.0),
        {"target": "y", "task": "regression", "steps": [DROP],
         "split": SPLIT}, [[1.0, 0.0]], [0.0]
    )}
    status, found = add(client, case, tmp_path / "評価", models=models)
    assert (status, found["detail"]) == (400, told(
        "学習に渡したデータ (train.csv) にある列 (extra) が、今の評価にありま"
        "せん。列を足す前の評価に行を足してから、列の値を入れてください。",
        "列の多い"
    ))
    assert not (tmp_path / "評価").exists()


def write_more(path: Path) -> None:
    """
    ファイルの終わりに空の行を足すか, フォルダにファイルを足す関数

    Parameters
    ----------
    path: Path
        ファイルか, 推論パッケージのフォルダ

    Returns
    ----------
    None
    """
    if path.is_dir():
        (path / "memo.txt").write_text("変更", encoding="utf-8")
        return
    with path.open("a", encoding="utf-8") as opened:
        opened.write("\n")


def remove(path: Path) -> None:
    """
    ファイルかフォルダを消す関数

    Parameters
    ----------
    path: Path
        ファイルかフォルダ

    Returns
    ----------
    None
    """
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


@pytest.mark.parametrize("change", [write_more, remove])
@pytest.mark.parametrize(("role", "name"), [
    ("evaluation", None), ("source", None), ("rest", "元"),
    ("trained", SECOND), ("previous", "元"), ("following", SECOND),
])
def test_change_while_writing_is_noticed(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch, role: str, name: Optional[str],
    change: Callable[[Path], None]
) -> None:
    """
    書き出している間に, 読んだファイルか推論パッケージのどれが変わっても, 書い
    た評価を消し, どれが変わったかを挙げて断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        データを足す関数の置き換え
    role: str
        途中で変わるもの
    name: Optional[str]
        文に出るモデルの名前 (無ければ None)
    change: Callable[[Path], None]
        変え方

    Returns
    ----------
    None
    """
    case = prepare(client, tmp_path)
    places = {
        "evaluation": Path(case.evaluation["path"]), "source": case.source,
        "rest": Path(case.rest["path"]), "trained": case.trained,
        "previous": place_of(client, case.previous),
        "following": place_of(client, case.following),
    }
    original = ml_inference.add_evaluation_items

    def changing(*args: Any) -> dict[str, Any]:
        found: dict[str, Any] = original(*args)
        assert Path(found["evaluation"]["path"]).exists()
        change(places[role])

        return found

    monkeypatch.setattr(ml_inference, "add_evaluation_items", changing)
    directory = tmp_path / "まだ無い" / "評価"
    status, found = add(client, case, directory)
    if role in ("previous", "following"):
        reason = add_items_module.REBUILT.format(model=name)
    else:
        what = {
            "evaluation": add_items_module.EVALUATION,
            "source": add_items_module.SOURCE,
        }.get(role, add_items_module.TRAINED.format(model=name))
        reason = add_items_module.CHANGED.format(what=what,
                                                 file=places[role].name)
    assert (status, found["detail"]) == (400, reason)
    assert not directory.parent.exists()


def test_same_places_are_read_once(
    client: TestClient, tmp_path: Path,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    同じ推論パッケージと同じファイルが何度出てきても, 中身を読む印を 1 度だけ
    取ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        印を取る関数の置き換え

    Returns
    ----------
    None
    """
    case = prepare(client, tmp_path)
    link = tmp_path / "同じデータ.csv"
    link.symlink_to(case.trained)
    first, second = case.models()
    taken: list[Path] = []

    def counted(module: Any) -> None:
        original = module.path_version

        def mark(path: Path) -> str:
            taken.append(path.resolve())
            found: str = original(path)

            return found

        monkeypatch.setattr(module, "path_version", mark)

    counted(measure_module)
    counted(set_aside_module)
    status, found = add(client, case, tmp_path / "評価", models=[
        first, second, first, {**second, "source": str(link)}
    ])
    assert status == 200 and found["added"] == 14
    assert sorted(taken) == sorted(path.resolve() for path in (
        Path(case.evaluation["path"]), case.source, Path(case.rest["path"]),
        case.trained, place_of(client, case.previous),
        place_of(client, case.following)
    ))


def test_earlier_result_is_not_overwritten(
    client: TestClient, tmp_path: Path  # noqa: F811
) -> None:
    """
    ほかの書き出しが終わるのを待ち, 待つ間に同じ場所に書かれたら, その表を残
    して断ることを確かめる関数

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
    case = prepare(client, tmp_path)
    directory = tmp_path / "評価"
    answers: list[tuple[int, dict[str, Any]]] = []
    thread = threading.Thread(
        target=lambda: answers.append(add(client, case, directory)),
        daemon=True
    )
    with set_aside_module.SET_ASIDE_LOCK:
        thread.start()
        thread.join(1)
        assert thread.is_alive() and not answers
        directory.mkdir()
        (directory / "前の表.csv").write_text("x\n1\n", encoding="utf-8")
    thread.join(60)
    assert [(status, found["detail"]) for status, found in answers] == [(
        400, set_aside_module.EXISTS.format(directory=directory.resolve())
    )]
    assert [path.name for path in directory.iterdir()] == ["前の表.csv"]
