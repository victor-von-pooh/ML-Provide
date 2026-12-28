"""
2 つのモデルが作った文を人が見比べる API のテスト
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, Optional

import ml_inference
import ml_quest
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model
from test_bundle_v3 import register
from test_noise_bundle import (  # noqa: F401
    client,
    create_noise,
    diffusion_files,
)
from test_side_by_side import (
    CHOOSE,
    choose,
    finished,
    image_bundle,
    lefts,
    record_of,
)

import ml_provide.side_by_side_texts as texts_module
from ml_provide.side_by_side import (
    FEW_PAIRS,
    ONLY_DIFFERENT,
    ROUND_PAIRS,
    Comparison,
    Data,
    Model,
    Pair,
    least_pairs,
    measured_sides,
    shuffled_pairs,
)

# 入力の文に使う文字と, 番号の並びの長さ
LETTERS = "あいうえおかきくけこ"
LENGTH = 4

# 語彙の大きさ (文字と, 埋め草などの番号)
SIZE = 14

# 正解の文の印 (見比べの返事に入ってはいけない)
SECRET = "正解の文"

# 差し替える文の作り方 (モデルの名前と入力の文から, 作った文)
Writer = Callable[[str, str], Optional[str]]


def words(start: int, count: int) -> list[str]:
    """
    重ならない入力の文を並べる関数

    Parameters
    ----------
    start: int
        最初の文の番号
    count: int
        文の数

    Returns
    ----------
    texts: list[str]
        4 文字の文
    """
    texts = [
        "".join(LETTERS[int(digit)] for digit in f"{number:04d}")
        for number in range(start, start + count)
    ]

    return texts


def write_table(path: Path, texts: list[str]) -> Path:
    """
    入力の文と正解の文の表を書く関数

    Parameters
    ----------
    path: Path
        書くファイル
    texts: list[str]
        入力の文

    Returns
    ----------
    path: Path
        書いたファイル
    """
    pd.DataFrame({
        "text": texts,
        "answer": [f"{SECRET}{number % 2}" for number in range(len(texts))],
    }).to_csv(path, index=False)

    return path


def text_bundle(
    client: TestClient,  # noqa: F811
    root: Path, seed: int, name: str, procedure: str = "greedy"
) -> str:
    """
    渡した文の続きを書く, 小さな推論パッケージを作って登録する関数

    学習に使った文は words(0, 40) (検証用も含む)

    Parameters
    ----------
    client: TestClient
        クライアント
    root: Path
        書くディレクトリ
    seed: int
        重みの乱数の種
    name: str
        推論パッケージの名前
    procedure: str = "greedy"
        言葉の選び方 (greedy か sample)

    Returns
    ----------
    bundle_id: str
        推論パッケージの id
    """
    root.mkdir(parents=True, exist_ok=True)
    dataset = root / "dataset"
    if not dataset.exists():
        source = write_table(root / "learned.csv", words(0, 40))
        recipe = {
            "format_version": 1, "target": "answer",
            "task": "classification", "steps": [],
            "item_steps": [{"op": "vocabulary", "unit": "char",
                            "length": LENGTH}],
            "split": {"method": "random", "valid": 0.2, "test": 0.0,
                      "seed": 0},
        }
        export_dataset(load_data(source, text_column="text"), recipe,
                       dataset)
    spec = {
        "format_version": 1,
        "inputs": {"ids": {"shape": [2, LENGTH], "dtype": "int64"}},
        "nodes": {
            "embed": {"unit": "nn.Embedding", "inputs": "ids",
                      "params": {"num_embeddings": SIZE,
                                 "embedding_dim": 8}},
            "head": {"unit": "nn.Linear", "inputs": "embed",
                     "params": {"in_features": 8, "out_features": SIZE}},
        },
        "outputs": {"logits": "head"},
    }
    weights = root / f"{name}.pt"
    torch.save(build_model(spec, seed=seed).state_dict(), weights)
    path = root / name
    ml_inference.make_bundle(
        path, spec, dataset, weights, form="text", role="generate",
        inputs={"ids": {"source": "state"}},
        procedure={"name": procedure, "steps": 6, "seed": 0}
    )
    bundle_id: str = register(client, path)["id"]

    return bundle_id


@pytest.fixture
def writers(
    client: TestClient,  # noqa: F811
    tmp_path: Path
) -> list[str]:
    """
    見比べる, 文を作る 2 つの推論パッケージを作る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    bundles: list[str]
        2 つの id
    """
    bundles = [text_bundle(client, tmp_path / "model", seed, name)
               for seed, name in ((1, "new"), (2, "old"))]

    return bundles


def post(
    client: TestClient,  # noqa: F811
    bundles: list[str], source: Path, **options: Any
) -> dict[str, Any]:
    """
    文の見比べを始めて, 作り終えるか止まるまで待つ関数

    Parameters
    ----------
    client: TestClient
        クライアント
    bundles: list[str]
        2 つの推論パッケージの id
    source: Path
        入力のデータ
    **options: Any
        読み込みの設定

    Returns
    ----------
    view: dict[str, Any]
        見比べ
    """
    response = client.post("/api/side-by-side", json={
        "bundles": bundles,
        "data": {"source": str(source), "options": options or None},
    })
    assert response.status_code == 200, response.text
    view = finished(client, response.json()["id"])

    return view


def shown(
    client: TestClient,  # noqa: F811
    name: str, number: int
) -> tuple[str, list[str]]:
    """
    組の入力の文と, モデルごとの文を読む関数

    Parameters
    ----------
    client: TestClient
        クライアント
    name: str
        見比べの番号
    number: int
        組の番号

    Returns
    ----------
    texts: tuple[str, list[str]]
        入力の文と, models の順の 2 つの文
    """
    base = f"/api/side-by-side/{name}/pairs/{number}"
    given = client.get(f"{base}/input")
    sides = [client.get(f"{base}/{side}") for side in ("left", "right")]
    for one in (given, *sides):
        assert one.status_code == 200, one.text
        assert one.headers["content-type"] == "text/plain; charset=utf-8"
    left = lefts(client, name)[number]
    pair = [sides[0].text, sides[1].text]

    return given.text, pair if left == 0 else pair[::-1]


def write_with(monkeypatch: pytest.MonkeyPatch, writer: Writer) -> list[str]:
    """
    文を作る処理を, 決めた文を返すものに差し替える関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え
    writer: Writer
        モデルの名前と入力の文から, 作った文を返す関数

    Returns
    ----------
    given: list[str]
        1 つ目のモデルに渡した入力の文 (渡した順に足す)
    """
    given: list[str] = []

    def fake(model: Any, text: str, seed: int) -> Optional[str]:
        if model.name == "new":
            given.append(text)
        return writer(model.name, text)

    monkeypatch.setattr(texts_module, "one_text", fake)
    monkeypatch.setattr(texts_module, "YIELD_SECONDS", 0)

    return given


def differing(name: str, text: str) -> str:
    """
    モデルごとに必ず違う文を返す関数

    Parameters
    ----------
    name: str
        モデルの名前
    text: str
        入力の文

    Returns
    ----------
    made: str
        作った文
    """
    return f"{name} {text}"


def test_answer_with_real_models(
    client: TestClient,  # noqa: F811
    writers: list[str], tmp_path: Path
) -> None:
    """
    本物の 2 つのモデルに同じ入力を渡した文を並べ, 答えから, どれにするかの
    答えまで出ることと, 学習に使った文と正解の文を見せないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    writers: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    # 学習に使った 40 件と, 使っていない 60 件 (同じ文が 2 度ずつある)
    fresh = words(5000, 60)
    source = write_table(tmp_path / "all.csv", words(0, 40) + fresh + fresh)
    view = post(client, writers, source, text_column="text")
    name = view["id"]
    assert view["kind"] == "text" and view["state"] == "answering"
    assert view["notes"] == []
    data = view["data"]
    assert data["source"] == str(source) and data["now"] == "same"
    assert data["options"] == {"text_column": "text"}
    assert data["usable"] == 60 and data["failed"] == 0
    assert data["tried"] == data["same"] + len(view["pairs"])
    assert SECRET not in client.get(f"/api/side-by-side/{name}").text

    given = []
    for number in range(len(view["pairs"])):
        text, pair = shown(client, name, number)
        assert pair[0] != pair[1] and SECRET not in "".join([text, *pair])
        given.append(text)
        if number:
            continue
        # 登録した推論パッケージで, そのまま推論した文と同じ (続きを書く
        # モデルなので, 渡した文は除いて見せる)
        for bundle, made in zip(view["models"], pair, strict=True):
            result = client.post(f"/api/bundles/{bundle['bundle']}/predict",
                                 json={"texts": [text]}).json()
            rows = client.get(f"/api/results/{result['id']}/rows").json()
            assert rows["rows"][0]["prediction"] == text + made
    assert len(set(given)) == len(given) and set(given) <= set(fresh)
    # データの先頭からではなく, ランダムに選ぶ
    assert given != fresh[:len(given)]

    # 1 つ目を選び続ければ, 1 つ目が良いと言える
    choose(client, name, [0] * len(given))
    result = client.post(f"/api/side-by-side/{name}/count").json()["result"]
    assert result["chosen"] == view["models"][0]["bundle"]
    assert result["can_add"] is False and result["more"] == 0
    found = client.post("/api/measurements/answer", json={
        "question": CHOOSE,
        "measurement": result["models"][0]["measurement"],
        "other": result["models"][1]["measurement"],
    })
    assert found.status_code == 200, found.text
    assert found.json()["answer"]["answer"] == "first"


def test_few_rows_are_all_used(
    client: TestClient,  # noqa: F811
    writers: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    使える件が 30 件に足りなければ全てを使い, 少ないことを限界に残し, 足す件が
    無いので組を足せないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    writers: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    given = write_with(monkeypatch, differing)
    fresh = words(5000, 20)
    source = write_table(tmp_path / "few.csv", words(0, 10) + fresh)
    view = post(client, writers, source)
    name = view["id"]
    assert view["state"] == "answering" and view["made"] == 20
    assert len(view["pairs"]) == 20 and sorted(given) == sorted(fresh)
    # 左右は半分ずつのまま
    assert sorted(lefts(client, name)) == [0] * 10 + [1] * 10

    choose(client, name, [0, 1] * 10)
    view = client.post(f"/api/side-by-side/{name}/count").json()
    result = view["result"]
    assert result["chosen"] is None and result["alike"] is None
    assert FEW_PAIRS.format(count=20) in result["limits"]
    assert result["can_add"] is False and result["more"] == 0
    # 足せないなら, どちらのモデルかをもう見せる
    assert all(pair["left"] for pair in view["pairs"])
    response = client.post(f"/api/side-by-side/{name}/more")
    assert response.status_code == 409
    assert "使える件が残っていない" in response.json()["detail"]


def test_least_pairs(
    client: TestClient,  # noqa: F811
    writers: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    全ての組で片方が選ばれても良いと言えない数なら, あと何件要るかを出して止め,
    言える数なら始めることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    writers: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    write_with(monkeypatch, differing)
    least = least_pairs()
    source = write_table(tmp_path / "less.csv",
                         words(0, 40) + words(5000, least - 2))
    view = post(client, writers, source)
    assert view["state"] == "stopped" and view["made"] == 0
    assert f"使っていない件は {least - 2} 件です" in view["error"]
    assert "あと 2 件以上足してください" in view["error"]

    source = write_table(tmp_path / "just.csv", words(5000, least))
    view = post(client, writers, source)
    assert view["state"] == "answering" and len(view["pairs"]) == least
    choose(client, view["id"], [1] * least)
    result = client.post(
        f"/api/side-by-side/{view['id']}/count"
    ).json()["result"]
    assert result["chosen"] == view["models"][1]["bundle"]

    # 1 組でも少なければ, 選ばれ続けても言えない
    models = [Model(one, one, None, one) for one in ("a", "b")]
    counted = Comparison("", "text", "", models,
                         [Pair(0, "left") for _ in range(least - 1)], {})
    choice = texts_choice(counted)
    assert choice == "unknown"


def texts_choice(comparison: Comparison) -> str:
    """
    見比べの答えを, 残す測った結果から求める関数

    Parameters
    ----------
    comparison: Comparison
        全ての組に答えた記録

    Returns
    ----------
    answer: str
        judge_choice の答え
    """
    first, second = measured_sides(comparison, "2026-01-01T00:00:00+09:00")
    answer: str = ml_quest.judge_choice(first, second).answer

    return answer


def test_same_texts_are_not_shown(
    client: TestClient,  # noqa: F811
    writers: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    2 つの文が同じ件は見せずに数え, 違った件だけの割合だと, 結果と答えの限界に
    書くことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    writers: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    fresh = words(5000, 40)
    # 40 件のうち 28 件は, 空白のほかは同じ文
    same = set(fresh[:28])

    def writer(name: str, text: str) -> str:
        if text in same:
            return f"{text}  です\n" if name == "new" else f"{text} です"
        return differing(name, text)

    write_with(monkeypatch, writer)
    view = post(client, writers, write_table(tmp_path / "a.csv", fresh))
    assert len(view["pairs"]) == 12
    assert (view["data"]["tried"], view["data"]["same"]) == (40, 28)
    for number in range(12):
        assert shown(client, view["id"], number)[0] not in same
    choose(client, view["id"], [0] * 12)
    result = client.post(
        f"/api/side-by-side/{view['id']}/count"
    ).json()["result"]
    said = ("40 件のうち 28 件は 2 つのモデルの文が同じだったので、違った 12 件"
            "だけを見比べました。")
    assert result["alike"] == said
    assert said + ONLY_DIFFERENT in result["limits"]
    found = client.post("/api/measurements/answer", json={
        "question": CHOOSE,
        "measurement": result["models"][0]["measurement"],
        "other": result["models"][1]["measurement"],
    }).json()
    assert said + ONLY_DIFFERENT in found["answer"]["limits"]


def test_part_of_rows(
    client: TestClient,  # noqa: F811
    writers: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    組がそろえば残りの件の文は作らず, 作った件だけの数を出すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    writers: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    fresh = words(5000, 200)
    same = set(fresh[::2])
    given = write_with(monkeypatch, lambda name, text: (
        text if text in same else differing(name, text)
    ))
    view = post(client, writers, write_table(tmp_path / "a.csv", fresh))
    tried = view["data"]["tried"]
    assert view["data"]["usable"] == 200 and tried == len(given) < 120
    assert len(view["pairs"]) == ROUND_PAIRS
    choose(client, view["id"], [None] * ROUND_PAIRS)
    result = client.post(
        f"/api/side-by-side/{view['id']}/count"
    ).json()["result"]
    assert result["alike"] == (
        f"200 件のうち {tried} 件の文を作り、{tried - 30} 件は 2 つのモデルの文が"
        "同じだったので、違った 30 件だけを見比べました。"
    )
    assert result["can_add"] is True and result["more"] == ROUND_PAIRS


def test_mostly_same_texts(
    client: TestClient,  # noqa: F811
    writers: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    ほとんど同じ文を作る 2 つでは, 作る件の数の上限で止め, 件が足りないだけなら
    あと何件要るかを出すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    writers: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    given = write_with(monkeypatch, lambda name, text: text)
    source = write_table(tmp_path / "many.csv", words(5000, 200))
    view = post(client, writers, source)
    assert view["state"] == "stopped"
    assert len(given) == texts_module.MOST_TRIES
    assert "ほとんど同じ文を作る" in view["error"]
    assert "あと" not in view["error"]

    fresh = words(5000, 25)
    write_with(monkeypatch, lambda name, text: (
        differing(name, text) if text in fresh[:3] else text
    ))
    view = post(client, writers, write_table(tmp_path / "a.csv", fresh))
    assert view["state"] == "stopped"
    assert "使える 25 件の全てで文を作りましたが" in view["error"]
    assert "違ったのは 3 件だけです" in view["error"]
    assert f"あと {least_pairs() - 3} 件要る" in view["error"]


def test_added_pairs_use_other_rows(
    client: TestClient,  # noqa: F811
    writers: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    足した組は前と違う件から作り, 残りが少なければ残りの全てを使うことを確かめる
    関数

    Parameters
    ----------
    client: TestClient
        クライアント
    writers: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    given = write_with(monkeypatch, differing)
    fresh = words(5000, 42)
    view = post(client, writers, write_table(tmp_path / "a.csv", fresh))
    name = view["id"]
    choose(client, name, [0, 1] * 15)
    result = client.post(f"/api/side-by-side/{name}/count").json()["result"]
    assert result["can_add"] is True and result["more"] == 12
    before = [shown(client, name, number) for number in range(30)]

    response = client.post(f"/api/side-by-side/{name}/more")
    assert response.status_code == 200, response.text
    view = finished(client, name)
    assert view["state"] == "answering" and view["made"] == 42
    assert view["counted"] == 30
    assert before == [shown(client, name, number) for number in range(30)]
    assert sorted(given) == sorted(fresh)
    assert lefts(client, name)[30:].count(0) == 6
    choose(client, name, [0] * 12, 30)
    result = client.post(f"/api/side-by-side/{name}/count").json()["result"]
    assert "30 組を数えて分からなかったので、12 組足しました。" in (
        result["limits"]
    )
    assert result["can_add"] is False


def test_no_other_texts_to_add(
    client: TestClient,  # noqa: F811
    writers: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    足すために作った文が全て同じなら, 前の結果のままにし, 残りの件が無くなれば
    足せなくすることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    writers: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    write_with(monkeypatch, differing)
    source = write_table(tmp_path / "a.csv", words(5000, 40))
    name = post(client, writers, source)["id"]
    choose(client, name, [None] * 30)
    client.post(f"/api/side-by-side/{name}/count")
    write_with(monkeypatch, lambda name, text: text)
    client.post(f"/api/side-by-side/{name}/more")
    view = finished(client, name)
    assert view["state"] == "counted" and len(view["pairs"]) == 30
    assert "足すために 10 件の文を作りましたが" in view["error"]
    result = view["result"]
    assert result["can_add"] is False
    assert result["alike"].startswith("40 件のうち 10 件は")
    assert any("組を足そうとしましたが" in one for one in result["limits"])


def test_rows_without_text(
    client: TestClient,  # noqa: F811
    writers: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    文が空の件は使わず, 片方のモデルが文を作れなかった件は外して, その数を限界に
    残すことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    writers: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    fresh = words(5000, 12)
    given = write_with(monkeypatch, lambda name, text: (
        None if name == "old" and text in fresh[:3] else differing(name, text)
    ))
    source = write_table(tmp_path / "a.csv", [*fresh, "", "  "])
    view = post(client, writers, source)
    assert sorted(given) == sorted(fresh)
    assert len(view["pairs"]) == 9 and view["data"]["failed"] == 3
    assert view["notes"] == [texts_module.FAILED.format(count=3)]


def test_unchecked_rows(
    client: TestClient,  # noqa: F811
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習に使った件を見分けられない推論パッケージでは, そのことを答えの限界に残す
    ことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    write_with(monkeypatch, differing)
    root = tmp_path / "model"
    bundles = [text_bundle(client, root, 1, "new")]
    old = text_bundle(client, root, 2, "old")
    (root / "old" / "dataset" / "learned.npz").unlink()
    source = write_table(tmp_path / "a.csv", words(5000, 30))
    view = post(client, [*bundles, old], source)
    assert view["notes"] == [texts_module.UNCHECKED]
    choose(client, view["id"], [0] * 30)
    result = client.post(
        f"/api/side-by-side/{view['id']}/count"
    ).json()["result"]
    assert texts_module.UNCHECKED in result["limits"]


def test_same_texts_when_made_again(
    client: TestClient,  # noqa: F811
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    言葉をランダムに選ぶモデルでも, 作り直すと同じ文になり, 件ごとに違う乱数を
    使い, 推論パッケージの設定は変えないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    bundles = [text_bundle(client, tmp_path / "model", seed, name, "sample")
               for seed, name in ((1, "new"), (2, "old"))]
    source = write_table(tmp_path / "a.csv", words(5000, 30))
    seeds: list[tuple[str, int]] = []
    make = texts_module.one_text

    opened: list[Any] = []

    def watch(model: Any, text: str, seed: int) -> Optional[str]:
        opened.append(model)
        seeds.append((model.name, seed))
        made = make(model, text, seed)
        assert model.bundle.procedure["seed"] == 0
        return made

    # 1 度目は保存できずに止まり, もう一度作る
    write = Path.write_bytes
    with monkeypatch.context() as patch:
        patch.setattr(texts_module, "one_text", watch)
        found = []
        patch.setattr(Path, "write_bytes", lambda path, content: (
            found.append((path.name, content)) or full_disk()
        ))
        view = post(client, bundles, source)
        assert view["state"] == "stopped" and len(found) == 1
        patch.setattr(Path, "write_bytes", lambda path, content: (
            found.append((path.name, content)) or write(path, content)
        ))
        first = len(seeds)
        view = post(client, bundles, source)
    assert view["state"] == "answering"
    assert found[0] == found[1] and seeds[:first] == seeds[first:]
    # 2 つのモデルには同じ種, 件ごとには違う種
    new = [seed for name, seed in seeds[:first] if name == "new"]
    old = [seed for name, seed in seeds[:first] if name == "old"]
    assert new == old and len(set(new)) == len(new)
    # 渡した種で, 文の作り方が変わる
    made = [make(opened[0], "あいうえ", seed) for seed in range(8)]
    assert len(set(made)) > 1
    assert made == [make(opened[0], "あいうえ", seed) for seed in range(8)]

    # 開き直しても, 同じ文が出る
    name = view["id"]
    before = [shown(client, name, number)
              for number in range(len(view["pairs"]))]
    assert post(client, bundles, source)["id"] == name
    assert before == [shown(client, name, number)
                      for number in range(len(view["pairs"]))]


def full_disk() -> int:
    """
    ディスクに空きが無いときのエラーを出す関数

    Parameters
    ----------
    None

    Returns
    ----------
    size: int
        返らない

    Raises
    ----------
    OSError
        いつも
    """
    raise OSError(28, "No space left on device")


def test_data_changed(
    client: TestClient,  # noqa: F811
    writers: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    データの中身が変わったことを返し, 変わったデータで始めると別の見比べになり,
    同じデータなら前の続きを開くことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    writers: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    write_with(monkeypatch, differing)
    source = write_table(tmp_path / "a.csv", words(5000, 40))
    first = post(client, writers, source)
    assert post(client, writers[::-1], source)["id"] == first["id"]
    other = write_table(tmp_path / "b.csv", words(6000, 40))
    assert post(client, writers, other)["id"] != first["id"]

    # 組を足す前にデータが変わっていたら, 前の結果のまま理由を出す
    name = first["id"]
    choose(client, name, [None] * 30)
    client.post(f"/api/side-by-side/{name}/count")
    write_table(source, words(7000, 40))
    view = client.get(f"/api/side-by-side/{name}").json()
    assert view["data"]["now"] == "changed"
    client.post(f"/api/side-by-side/{name}/more")
    view = finished(client, name)
    assert view["state"] == "counted" and len(view["pairs"]) == 30
    assert view["error"] == texts_module.DATA_CHANGED
    again = post(client, writers, source)
    assert again["id"] != name and again["data"]["now"] == "same"

    source.unlink()
    listed = {one["id"]: one["data"]["now"]
              for one in client.get("/api/side-by-side").json()}
    assert listed[name] == "missing"
    assert listed[again["id"]] == "missing"


def test_refused(
    client: TestClient,  # noqa: F811
    writers: list[str], tmp_path: Path
) -> None:
    """
    見比べられない組み合わせとデータを, 理由を付けて断ることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    writers: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    source = write_table(tmp_path / "a.csv", words(5000, 40))
    data = {"source": str(source)}
    drawn = [image_bundle(client, tmp_path / "image", seed, f"画像 {seed}")
             for seed in (0, 1)]
    vector = create_noise(client, diffusion_files(tmp_path / "vector"))["id"]
    for bundles, given, text in (
        (writers, None, "2 つのモデルに渡す文のデータが要ります"),
        (writers, {"source": " "}, "2 つのモデルに渡す文のデータが要ります"),
        (writers, {"source": str(tmp_path / "none.csv")},
         "文のデータ none.csv が見つかりません"),
        ([writers[0], drawn[0]], data, "画像を作るモデルと文を作るモデル"),
        ([writers[0], vector], data, "文だけを渡して文を作る"),
        (drawn, data, "入力のデータを使いません"),
    ):
        response = client.post("/api/side-by-side", json={
            "bundles": bundles, "data": given
        })
        assert response.status_code == 400, response.text
        assert text in response.json()["detail"]
    assert client.get("/api/side-by-side").json() == []

    # 画像の見比べには入力が無く, まだ無い組の入力は返さない
    name = client.post("/api/side-by-side",
                       json={"bundles": drawn}).json()["id"]
    assert finished(client, name)["data"] is None
    response = client.get(f"/api/side-by-side/{name}/pairs/0/input")
    assert response.status_code == 404
    name = post(client, writers, source)["id"]
    response = client.get(f"/api/side-by-side/{name}/pairs/30/input")
    assert response.status_code == 404


def test_different_columns(
    client: TestClient,  # noqa: F811
    writers: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    2 つのモデルが違う列の文を読むデータでは, 同じ入力にならないので止まることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    writers: list[str]
        2 つの推論パッケージの id
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        pytest が用意する差し替え

    Returns
    ----------
    None
    """
    read = texts_module.unlearned_texts

    def shifted(bundle: Any, data: Data) -> Any:
        found, used, checked = read(bundle, data)
        if bundle.path.name == "old":
            found = {place: text[::-1] for place, text in found.items()}
        return found, used, checked

    monkeypatch.setattr(texts_module, "unlearned_texts", shifted)
    source = write_table(tmp_path / "a.csv", words(5000, 40))
    view = post(client, writers, source)
    assert view["state"] == "stopped"
    assert view["error"] == texts_module.OTHER_COLUMN


def test_given_text_is_cut_from_both() -> None:
    """
    渡した文は, 2 つとも続きを書くモデルで, 2 つとも渡した文で始まるときだけ除く
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    class Written:
        def __init__(self, start: Optional[str]):
            self.state_start = start

    def cut(starts: tuple[str, str], pair: list[str]) -> list[str]:
        models: Any = [
            texts_module.Opened("", Written(start), Path())  # type: ignore
            for start in starts
        ]
        return texts_module.without_input(models, "今日は", pair)

    both = ["今日は晴れ", "今日は雨"]
    assert cut(("items", "items"), both) == ["晴れ", "雨"]
    assert cut(("items", "prepend"), both) == both
    assert cut(("items", "items"), ["今日は晴れ", "明日は雨"]) == [
        "今日は晴れ", "明日は雨"
    ]


def test_odd_sides_are_balanced() -> None:
    """
    組の数が奇数でも, 左に置く回数の差が 1 で, どちらが多いかは決まっていない
    ことを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    counts = {sum(pair.left for pair in shuffled_pairs(7))
              for _ in range(200)}
    assert counts == {3, 4}


def test_old_record_without_data(
    client: TestClient,  # noqa: F811
    tmp_path: Path
) -> None:
    """
    入力のデータの欄が無い前の記録も読めることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        pytest が用意する一時ディレクトリ

    Returns
    ----------
    None
    """
    drawn = [image_bundle(client, tmp_path / "image", seed, f"画像 {seed}")
             for seed in (0, 1)]
    name = client.post("/api/side-by-side",
                       json={"bundles": drawn}).json()["id"]
    finished(client, name)
    record = record_of(client, name)
    assert record.pop("data") is None
    path = next(tmp_path.glob(f"**/{name}/comparison.json"))
    path.write_text(json.dumps(record), encoding="utf-8")
    view = client.post("/api/side-by-side", json={"bundles": drawn}).json()
    assert view["id"] == name and view["state"] == "answering"
    assert view["data"] is None
