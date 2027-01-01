"""
書いた式で学習した実験の, 使う値ごとの推論パッケージを見つけて使うテスト
"""
import json
import os
import time
from pathlib import Path
from typing import Any, Optional

import ml_inference
import ml_quest
import numpy as np
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from ml_modelcontrol import build_model
from PIL import Image
from test_asked_texts import model  # noqa: F401
from test_problems import generate_problem, shop_problem
from test_progress import (
    A,
    B,
    auto,
    client,
    get,
    problems_dir,
    save,
    stub_needs,
)

from ml_provide.briefs import FORMULA_UNCOMPARED
from ml_provide.progress import (
    LEFT_OUT_SUMMARY,
    UNMADE_SUMMARY,
    UNREGISTERED_SUMMARY,
)

# 画像 1 件の形と, 縮めた数の個数
PICTURE = (3, 8, 8)
SMALL = 4

# 1 つ目に戻した画像, 2 つ目に使えない値, 3 つ目に縮めた数
USES = {"戻した画像": "G(E(image))", "求めた倍率": "scale",
        "縮めた数": "E(image)", "戻した明るさ": "mean(G(E(image)), dim=1)"}
SHAPES = {"戻した画像": [2, *PICTURE], "縮めた数": [2, SMALL],
          "戻した明るさ": [2, *PICTURE[1:]]}
LEFT_OUT = "新しいデータや座標から計算する値ではありません。"

# 画像を縮めて戻す問題
TERMS = "戻す誤差: mse(G(E(image)), image)"
NAMES = (f"E: モデル image -> {SMALL}\nG: モデル {SMALL} -> image と同じ\n"
         "scale = 2 * pi")

__all__ = ["client"]


def layer(before: tuple[int, ...], after: tuple[int, ...]) -> dict[str, Any]:
    """
    平らにして 1 層を通し, 決まった形に戻すモデルの定義を返す関数

    Parameters
    ----------
    before: tuple[int, ...]
        1 件の入力の形
    after: tuple[int, ...]
        1 件の出力の形

    Returns
    ----------
    spec: dict[str, Any]
        ML-ModelControl の定義
    """
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, *before], "dtype": "float32"}},
        "nodes": {
            "flat": {"unit": "nn.Flatten", "inputs": "x"},
            "line": {"unit": "nn.Linear", "inputs": "flat",
                     "params": {"in_features": int(np.prod(before)),
                                "out_features": int(np.prod(after))}},
            "shaped": {"unit": "nn.Unflatten", "inputs": "line",
                       "params": {"dim": 1, "unflattened_size": [*after]}},
        },
        "outputs": {"out": "shaped"},
    }

    return spec


def value_spec(name: str) -> dict[str, Any]:
    """
    使う値の, 式の定義を返す関数

    Parameters
    ----------
    name: str
        値の名前

    Returns
    ----------
    spec: dict[str, Any]
        ML-ModelControl の定義のバージョン 4
    """
    models = {"E": {"spec": layer(PICTURE, (SMALL,)), "inputs": ["image"]},
              "G": {"spec": layer((SMALL,), PICTURE)}}
    formula = USES[name]
    spec = {
        "format_version": 4, "name": name, "formula": formula,
        "inputs": {"image": {"shape": [2, *PICTURE], "dtype": "float32",
                             "source": "x"}},
        "models": {key: part for key, part in models.items()
                   if f"{key}(" in formula},
        "outputs": {"value": {"shape": SHAPES[name], "dtype": "float32"}},
    }

    return spec


def write_pictures(folder: Path, count: int) -> Path:
    """
    画像を書く関数

    Parameters
    ----------
    folder: Path
        書くディレクトリ
    count: int
        枚数

    Returns
    ----------
    folder: Path
        書いたディレクトリ
    """
    folder.mkdir(parents=True)
    rng = np.random.default_rng(count)
    for index in range(count):
        pixels = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(folder / f"{index}.png")

    return folder


def train(root: Path, day: str = "1") -> Path:
    """
    学習の書き出しと同じ形の実験と, 使う値ごとの推論パッケージを作る関数

    Parameters
    ----------
    root: Path
        一時ディレクトリ (project に学習のプロジェクトを置く)
    day: str = "1"
        実験の日付のディレクトリの名前

    Returns
    ----------
    made: Path
        値ごとの推論パッケージをまとめたディレクトリ
    """
    dataset = root / "dataset"
    if not dataset.exists():
        write_pictures(root / "pictures" / "a", 6)
        write_pictures(root / "pictures" / "b", 7)
        export_dataset(load_data(root / "pictures"), {
            "format_version": 1, "target": "label", "task": "classification",
            "item_steps": [{"op": "resize", "width": 8, "height": 8}],
            "split": {"method": "random", "valid": 0.3, "seed": 0},
        }, dataset)
    run = root / "project" / "outputs" / "squeeze" / day / "10-00-00"
    (run / "formulas").mkdir(parents=True)
    rows = []
    for number, (name, formula) in enumerate(USES.items(), 1):
        row = {"name": name, "formula": formula, "spec": None,
               "reason": LEFT_OUT}
        if name in SHAPES:
            row.update(spec=f"{number}.yaml", reason=None)
            (run / "formulas" / f"{number}.yaml").write_text(
                json.dumps(value_spec(name)), encoding="utf-8"
            )
        rows.append(row)
    torch.save(
        build_model(value_spec("戻した画像"), seed=0).state_dict(),
        run / "formulas" / "weights.pt"
    )
    (run / "formulas" / "index.json").write_text(json.dumps(
        {"format_version": 1, "weights": "weights.pt", "formulas": rows}
    ), encoding="utf-8")
    (run / "run.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )
    ml_inference.make_formula_bundles(run / "inference", run, dataset)

    return run / "inference"


def left_out(root: Path, day: str) -> Path:
    """
    学習は終わったのに, どの値の推論パッケージも作れなかった実験を作る関数

    Parameters
    ----------
    root: Path
        一時ディレクトリ (project に学習のプロジェクトを置く)
    day: str
        実験の日付のディレクトリの名前

    Returns
    ----------
    file: Path
        値ごとの理由を書いたファイル
    """
    made = root / "project" / "outputs" / "squeeze" / day / "10-00-00"
    file = made / "inference" / "formulas.json"
    file.parent.mkdir(parents=True)
    file.write_text(json.dumps({"format_version": 1, "formulas": [
        {"name": name, "formula": formula, "bundle": None, "reason": LEFT_OUT}
        for name, formula in USES.items()
    ]}), encoding="utf-8")

    return file


@pytest.fixture
def problem(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> str:
    """
    学習を終えた, 画像を縮めて戻す問題を保存する関数

    Parameters
    ----------
    client: TestClient
        クライアント (問題の設定の保存場所を先に決める)
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        差し替え

    Returns
    ----------
    problem_id: str
        問題の識別子
    """
    part = {
        "keeps": ["solution"], "what": "式の値を小さくする値",
        "role": "compose", "baseline": "今の方法", "compose": {
            "names": NAMES, "terms": TERMS,
            "uses": "\n".join(f"{k}: {v}" for k, v in USES.items())
        },
    }
    made = {
        "format_version": 3, "name": "画像を縮める",
        "created_at": "2026-12-28T00:00:00+09:00",
        "issue": {"kind": "build", "pain": "画像を小さくして送りたい。"},
        "ml": {"use": True, "parts": [part]},
        "data": {"source": str(tmp_path / "pictures"),
                 "loader": "image_folder", "size": 5184, "modified": 1.0},
        "information": {"columns": ["path", "width", "height", "channels"]},
        "verification": {"success": "今の方法より小さい"},
    }
    save(tmp_path, A, made, tmp_path / "project")
    stub_needs(monkeypatch, True)

    return A


def test_values_found(
    client: TestClient, tmp_path: Path, problem: str
) -> None:
    """
    1 つの実験から, 使う値ごとの行ができて, 作れなかった値は理由が出ることを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    problem: str
        問題の識別子

    Returns
    ----------
    None
    """
    made = train(tmp_path)
    rows = client.get("/api/experiments").json()["experiments"]
    assert [row["value"] for row in rows] == list(USES)
    assert [row["path"] for row in rows] == [
        str((made / "1").resolve()), None, str((made / "3").resolve()),
        str((made / "4").resolve()),
    ]
    assert [row["reason"] for row in rows] == [None, LEFT_OUT, None, None]
    assert {row["experiment"] for row in rows} == {"squeeze/1/10-00-00"}
    assert all(row["verdict"]["level"] == "unknown" for row in rows)

    # 登録した値だけが登録済みになる
    added = client.post("/api/bundles", json={"path": rows[2]["path"]}).json()
    rows = client.get("/api/experiments").json()["experiments"]
    assert [row["bundle_id"] for row in rows] == [
        None, None, added["id"], None
    ]


def written(client: TestClient, problem: str) -> tuple[Any, Any]:
    """
    学習の後に使う値を書いたかと, 学習のコードが推論パッケージを作るかを読む関数

    Parameters
    ----------
    client: TestClient
        クライアント
    problem: str
        問題の識別子

    Returns
    ----------
    uses: Any
        式で組み立てる問題に, 学習の後に使う値を書いたか
    makes: Any
        書き出した学習のコードが, 推論パッケージを作るか
    """
    view = client.get("/api/answers", params={"problem": problem}).json()
    uses, makes = view["uses"], view["makes"]

    return uses, makes


def test_missing_values_tell_next_step(
    client: TestClient, tmp_path: Path, problem: str
) -> None:
    """
    推論パッケージが無いとき, 学習のコードがそれを作るかで, 書き出し直すか学習
    するかを分け, 学習しても作れなければ理由を見て式を直すように, 作った後は登
    録するように伝えることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    problem: str
        問題の識別子

    Returns
    ----------
    None
    """
    # 前に書き出した学習のコードのまま学習し直しても, 推論パッケージはできない
    assert written(client, problem) == (True, False)
    found = get(client, problem).json()
    assert (found["state"], found["back"], found["summary"]) == (
        "blocked", "problem", UNMADE_SUMMARY
    )
    (tmp_path / "project" / "train.py").write_text(
        "rows = make_formula_bundles(run_dir)\n", encoding="utf-8"
    )
    assert written(client, problem) == (True, True)
    found = get(client, problem).json()
    assert (found["state"], found["back"]) == ("blocked", "train")

    # 学習したのに 1 つも作れなかった. 学習のコードが何でも, 式を直すのが先
    file = left_out(tmp_path, "0")
    code = tmp_path / "project" / "train.py"
    for text in ("print()\n", code.read_text(encoding="utf-8")):
        code.write_text(text, encoding="utf-8")
        found = get(client, problem).json()
        assert (found["state"], found["back"], found["summary"]) == (
            "blocked", "problem", LEFT_OUT_SUMMARY
        )

    # 前の学習で作れた値があれば, 登録を案内する
    train(tmp_path)
    stamp = time.time() + 60
    os.utime(file, (stamp, stamp))
    found = get(client, problem).json()
    assert (found["state"], found["summary"]) == ("none", UNREGISTERED_SUMMARY)

    # 式で組み立てた課題で, 使う値を書いていない
    path = problems_dir(tmp_path) / problem / "problem.yaml"
    made = yaml.safe_load(path.read_text(encoding="utf-8"))
    made["ml"]["parts"][0]["compose"].pop("uses")
    path.write_text(yaml.safe_dump(made, allow_unicode=True), encoding="utf-8")
    assert written(client, problem) == (False, True)


def save_writer(tmp_path: Path, uses: Optional[str] = None) -> Path:
    """
    言語モデルを調整して, 新しい問い合わせに返事を書かせる問題を保存する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    uses: Optional[str] = None
        学習の後に使う値 (書かなければ None)

    Returns
    ----------
    project: Path
        学習のプロジェクトの場所
    """
    asks = tmp_path / "asks.csv"
    asks.write_text("question,answer\n" + "".join(
        f"{number} 番は返品できますか,はい\n" for number in range(12)
    ), encoding="utf-8")
    compose = {
        "names": "policy: 学習済みのモデル Qwen/Qwen2.5-0.5B-Instruct, LoRA 8\n"
                 "qa: 文 question に続けて answer",
        "terms": "a: ce(policy(qa, qa_mask), qa_labels)",
        **({} if uses is None else {"uses": uses}),
    }
    project = tmp_path / "project"
    save(tmp_path, A, {
        "format_version": 3, "name": "返事を書く",
        "created_at": "2026-12-28T00:00:00+09:00",
        "issue": {"kind": "build", "pain": "返事に時間がかかる。"},
        "ml": {"use": True, "parts": [{
            "keeps": ["model"], "materials": ["text"], "shapes": ["text"],
            "what": "問い合わせへの返事", "role": "compose",
            "baseline": "今の返事", "compose": compose,
        }]},
        "data": {"source": str(asks), "loader": "table", "size": 1,
                 "modified": 1.0},
        "information": {"columns": ["question", "answer"]},
        "verification": {"success": "今より読みやすい"},
    }, project)
    project.mkdir(exist_ok=True)

    return project


@pytest.mark.parametrize("uses", [None, "損失: a"])
def test_language_model_tells_next_step(
    client: TestClient, tmp_path: Path, uses: Optional[str]
) -> None:
    """
    調整した言語モデルに新しい文を渡す課題では, 学習の後に使う値を書かなくても,
    推論パッケージを作るコードの書き出しか学習を案内することを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    uses: Optional[str]
        学習の後に使う値 (書かなければ None)

    Returns
    ----------
    None
    """
    project = save_writer(tmp_path, uses)

    # 使う値も書いた課題では, 両方を作るコードが要る
    writer = "add_language_bundle(run_dir)\n"
    values = "make_formula_bundles(run_dir)\n"
    whole = writer if uses is None else writer + values
    for code, makes in (
        ("print()\n", False), (values, False),
        (writer, uses is None), (whole, True)
    ):
        (project / "train.py").write_text(code, encoding="utf-8")
        view = client.get("/api/answers", params={"problem": A}).json()
        assert (view["uses"], view["writes"], view["makes"]) == (
            uses is not None, True, makes
        )
        if uses is not None:
            continue
        found = get(client, A).json()
        assert (found["state"], found["back"]) == (
            "blocked", "train" if makes else "problem"
        )
        assert (found["summary"] == UNMADE_SUMMARY) is not makes


def test_language_model_is_linked(
    client: TestClient, tmp_path: Path, model: Path  # noqa: F811
) -> None:
    """
    式で書いた問題で調整した言語モデルの推論パッケージが, 直す所の無い問題につな
    がり, 次の 1 手が画面にあるボタンを言うことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    model: Path
        言語モデルの推論パッケージ

    Returns
    ----------
    None
    """
    save_writer(tmp_path)
    added = client.post(
        "/api/bundles", json={"path": str(model), "problem": A}
    ).json()
    assert added["problem_note"] is None
    state = client.get(f"/api/bundles/{added['id']}/problem").json()
    assert state["error"] is None and state["linked"]["issues"] == []
    assert state["linked"]["output"] is None
    assert "学習した言語モデルに文を書かせる" in state["linked"]["text"]
    step = get(client, A).json()["next"]
    assert (step["label"], step["detail"]) == (
        "返事を書かせる",
        "モデルに渡す文を書いてから、「返事を書かせる」を押します。"
    )


def test_language_model_fits_text(
    client: TestClient, tmp_path: Path, model: Path  # noqa: F811
) -> None:
    """
    言語モデルの推論パッケージが, 文を出力する役割の問題にもつながり, 列を当てる問
    題にはつながらないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    model: Path
        言語モデルの推論パッケージ

    Returns
    ----------
    None
    """
    writer = generate_problem()
    for key, value in (
        ("output", "text"), ("target.kind", "text"),
        ("evaluation.metric", "bleu"),
    ):
        writer = ml_quest.answer(writer, f"ml.parts.0.{key}", value)
    save(tmp_path, A, writer)
    save(tmp_path, B, shop_problem())
    added = client.post(
        "/api/bundles", json={"path": str(model), "problem": A}
    ).json()
    assert added["problem_note"] is None
    linked = client.get(
        f"/api/bundles/{added['id']}/problem"
    ).json()["linked"]
    assert linked["output"] == "文"
    assert "この問題の出力は文です。" in linked["text"]

    client.delete(f"/api/bundles/{added['id']}")
    refused = client.post(
        "/api/bundles", json={"path": str(model), "problem": B}
    ).json()
    assert "式を書いて学習する問題でも、文を出力する問題でもない" in (
        refused["problem_note"]
    )


def test_values_registered(
    client: TestClient, tmp_path: Path, problem: str
) -> None:
    """
    推論の段階を開くと使う値が全て登録され, どれか 1 つで推論すれば済むことを
    確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    problem: str
        問題の識別子

    Returns
    ----------
    None
    """
    made = train(tmp_path)
    assert get(client, problem).json()["state"] == "none"
    body = auto(client, problem).json()
    assert body["created"] is True
    first = body["bundle"]
    assert first["path"] == str((made / "1").resolve())
    assert first["name"] == "戻した画像 / 画像を縮める (squeeze/1/10-00-00)"
    listed = client.get("/api/bundles").json()
    assert {item["path"] for item in listed} == {
        str((made / name).resolve()) for name in ("1", "3", "4")
    }
    assert {item["problem_id"] for item in listed} == {problem}

    # 問題とつながり, 問題の出力の形との食い違いを言わない
    state = client.get(f"/api/bundles/{first['id']}/problem").json()
    assert state["error"] is None and state["linked"]["issues"] == []
    assert "その式で使う値を求める" in state["linked"]["text"]

    # 次は先頭の値の画面へ. もう一度開いても増えない
    step = get(client, problem).json()["next"]
    assert step["path"] == f"/bundles/{first['id']}"
    assert auto(client, problem).json()["created"] is False
    assert len(client.get("/api/bundles").json()) == 3

    # 画面から, 同じ学習のほかの値へ移れる
    values = client.get(f"/api/bundles/{first['id']}").json()["formula_values"]
    assert [row["name"] for row in values] == list(USES)
    assert [row["current"] for row in values] == [True, False, False, False]
    assert values[1]["bundle_id"] is None and values[1]["reason"] == LEFT_OUT
    small = values[2]["bundle_id"]
    assert small in {item["id"] for item in listed}

    # 先頭でない値で推論しても, 残りの値の推論を求めない
    fresh = write_pictures(tmp_path / "fresh", 3)
    done = client.post(
        f"/api/bundles/{small}/predict", json={"source": str(fresh)}
    )
    assert done.status_code == 201, done.text
    assert get(client, problem).json()["state"] == "done"

    # 学習し直すと, 新しい実験の値を登録する
    later = train(tmp_path, day="2")
    stamp = os.stat(later / "formulas.json").st_mtime + 60
    os.utime(later / "formulas.json", (stamp, stamp))
    assert get(client, problem).json()["state"] == "stale"
    body = auto(client, problem).json()
    assert body["bundle"]["path"] == str((later / "1").resolve())
    assert len(client.get("/api/bundles").json()) == 6
    assert auto(client, problem).json()["created"] is False


@pytest.mark.parametrize("name", ["1", "3", "4"])
def test_formula_result(
    client: TestClient, tmp_path: Path, name: str
) -> None:
    """
    式で求めた値の結果に, 値の名前と式の文が残り, 正解の予測ではないことが
    分かる文になることを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント
    tmp_path: Path
        一時ディレクトリ
    name: str
        推論パッケージのディレクトリの名前 (画像, 数の並び, 数値の配列)

    Returns
    ----------
    None
    """
    made = train(tmp_path)
    added = client.post(
        "/api/bundles", json={"path": str(made / name)}
    ).json()
    used = [*USES][int(name) - 1]
    assert added["description"]["formula"]["name"] == used

    # 標準化した正解を予測するモデルではないので, 単位の注意は出さない
    assert added["value_unit"] is None and added["unit_note"] is None
    fresh = write_pictures(tmp_path / "fresh", 3)
    result = client.post(
        f"/api/bundles/{added['id']}/predict", json={"source": str(fresh)}
    ).json()
    text = f"求めた値は「{used}」で、式は「{USES[used]}」です。"
    assert text in result["sentences"]
    assert result["formula"]["formula"] == USES[used]
    assert result["unit_note"] is None
    assert result["brief"]["reason"] == FORMULA_UNCOMPARED
    assert result["brief"]["level"] == "unknown"
    assert result["brief"]["decided"] == f"3 件で「{used}」を求めました。"
    assert result["brief"]["headline"] == f"3 件で「{used}」を求めた"
    assert text in result["brief"]["points"]
    found = client.get(f"/api/results/{result['id']}").json()
    assert text in found["sentences"]


def test_ordinary_bundle_values(client: TestClient) -> None:
    """
    式でない推論パッケージには, 値の一覧が付かないことを確かめる関数

    Parameters
    ----------
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    added = client.post("/api/samples").json()[0]
    view = client.get(f"/api/bundles/{added['id']}").json()
    assert view["ok"] is True and view["formula_values"] == []
