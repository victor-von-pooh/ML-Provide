"""
複素数の配列 (電波や光の波など) の結果で, 1 件ごとの入力, 正解, 予測を大きさと
位相に分けて見せ, 差には大きさと位相の両方のずれが入ることのテスト

モデルは, 入力の波の位相をチャンネルごとに違う角度だけ回して返す. 大きさは
正解と同じで位相だけが違うので, 大きさや実部だけを見ていると外れに
気付けない
"""
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from ml_eda import export_dataset, load_data
from test_array_bundle import (
    HEIGHT,
    WIDTH,
    arrays,
    create,
    infer,
    predicted,
    rewrite,
)
from test_array_bundle import client as client

from ml_provide.array_items import CHANGED, REWRITTEN
from ml_provide.array_view import array_view

# チャンネルごとの波の大きさと, モデルが回す角度
SIZES = np.array([3.0, 0.02])
TURNS = np.array([0.4, -2.0])

# 1 件の形
SHAPE = [2, HEIGHT, WIDTH]


@pytest.fixture(autouse=True)
def lost_imaginary() -> Iterator[None]:
    """
    虚部を捨てる変換の警告を, エラーにするフィクスチャ

    Parameters
    ----------
    None

    Yields
    ----------
    None
    """
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*discards the imaginary")
        yield


def waves(count: int, seed: int) -> np.ndarray:
    """
    大きさの違う 2 チャンネルの複素数の波を作る関数

    Parameters
    ----------
    count: int
        件数
    seed: int
        乱数の種

    Returns
    ----------
    values: np.ndarray
        (件数, 2, 縦, 横) の complex64
    """
    rng = np.random.default_rng(seed)
    shape = (count, 2, HEIGHT, WIDTH)
    size = SIZES[:, None, None] * rng.uniform(0.5, 1.5, shape)
    values = size * np.exp(1j * rng.uniform(-np.pi, np.pi, shape))

    return values.astype(np.complex64)


def wave_parts(
    root: Path, inputs: np.ndarray, targets: np.ndarray,
    nodes: dict[str, Any], last: str
) -> dict[str, str]:
    """
    推論パッケージの元になる, モデルの定義, データセット, 重みを書く関数

    Parameters
    ----------
    root: Path
        書くディレクトリ
    inputs: np.ndarray
        学習用の入力
    targets: np.ndarray
        学習用の正解
    nodes: dict[str, Any]
        モデルのノード. turn という名前のノードには, チャンネルごとに
        TURNS だけ位相を回す重みを入れる
    last: str
        モデルの出力にするノード

    Returns
    ----------
    parts: dict[str, str]
        推論パッケージを作る API の spec, dataset, weights
    """
    root.mkdir(parents=True, exist_ok=True)
    np.savez(root / "waves.npz", x=inputs, y=targets)
    recipe = {
        "target": "target", "task": "regression", "steps": [],
        "item_steps": [{"op": "standardize_array"}],
        "target_steps": [{"op": "align_array"}],
        "split": {"method": "random", "valid": 0.25, "seed": 0},
    }
    export_dataset(load_data(root / "waves.npz"), recipe, root / "dataset")
    dtype = "complex64" if np.iscomplexobj(inputs) else "float32"
    spec = {
        "format_version": 1,
        "inputs": {"x": {"shape": [2, *SHAPE], "dtype": dtype}},
        "nodes": nodes, "outputs": {"y": last},
    }
    (root / "model.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    turn = torch.tensor(np.exp(1j * TURNS)).to(torch.complex64)
    torch.save({"nodes.turn.weight": torch.diag(turn)[:, :, None, None],
                "nodes.turn.bias": torch.zeros(2, dtype=torch.complex64)},
               root / "w.pt")
    parts = {
        "spec": str(root / "model.yaml"), "weights": str(root / "w.pt"),
        "dataset": str(root / "dataset"),
    }

    return parts


def turning(given: str) -> dict[str, Any]:
    """
    チャンネルごとに位相を回すノードを返す関数

    Parameters
    ----------
    given: str
        渡すノードか入力の名前

    Returns
    ----------
    nodes: dict[str, Any]
        turn という名前のノード
    """
    nodes = {"turn": {
        "unit": "complex.Conv2d", "inputs": given,
        "params": {"in_channels": 2, "out_channels": 2, "kernel_size": 1},
    }}

    return nodes


def turned_result(
    client: TestClient, root: Path, gap: Optional[float] = None
) -> tuple[dict[str, Any], np.ndarray]:
    """
    正解と大きさが同じで, 位相だけが違う予測の結果を作る関数

    Parameters
    ----------
    client: TestClient
        クライアント
    root: Path
        書くディレクトリ
    gap: Optional[float] = None
        正解を, どの位置でも予測とこの値だけ違うものにする (None なら入力と
        同じ正解)

    Returns
    ----------
    made: tuple[dict[str, Any], np.ndarray]
        結果と, 渡したデータの入力 (gap が None なら正解も同じ)
    """
    train = waves(24, 0)
    parts = wave_parts(root / "parts", train, train, turning("x"), "turn")
    bundle = create(client, parts, "train")
    values = waves(4, 1)
    truth = values if gap is None else (
        values * np.exp(1j * TURNS)[:, None, None] + gap
    ).astype(np.complex64)
    np.savez(root / "test.npz", x=values, y=truth)
    result = infer(client, bundle, root / "test.npz")

    return result, values


def test_phase_only_error_is_seen(tmp_path: Path, client: TestClient) -> None:
    """
    正解と位相だけが違う予測で, 大きさと位相を分けて見せ, 差と, 差が最も大きい
    所と, 誤差に外れが出ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    result, values = turned_result(client, tmp_path)
    assert result["output_array"]["dtype"] == result["input_dtype"]
    assert result["input_dtype"] == "complex64"
    assert result["truth_metric"]["reason"] is None

    names = ["y0 の大きさ", "y0 の位相", "y1 の大きさ", "y1 の位相"]
    for channel, name in enumerate(names):
        view = arrays(client, result, 2, channel=channel)
        given = arrays(client, result, 2, side="input", channel=channel)
        assert (view["note"], given["note"]) == (None, None)
        own, part = divmod(channel, 2)
        read = (np.abs, np.angle)[part]
        guess = predicted(client, result, 2)[own]
        truth = values[2, own]
        shown = {**given["panels"], **view["panels"]}
        for key, item in (
            ("input", truth), ("target", truth), ("prediction", guess)
        ):
            panel = shown[key]
            assert panel["part"] == ("magnitude", "phase")[part]
            assert panel["channels"][channel] == (
                name.replace("y", "x") if key == "input" else name
            )
            # 形は, 分ける前の元の配列のもの
            assert panel["shape"] == SHAPE
            assert np.array(panel["values"]) == pytest.approx(
                read(item), rel=1e-5, abs=1e-5 * SIZES[own]
            )
            # 位相の色は, どの図でも -π から π の一周で塗り, 大きさは 0 から塗る
            assert (panel["min"], panel["max"]) == (
                (-np.pi, np.pi) if part
                else (0, pytest.approx(np.abs(item).max(), rel=1e-5))
            )
        assert np.abs(guess) == pytest.approx(np.abs(truth), rel=1e-4)

        # 差は, 大きさと位相のどちらを見ていても, 複素数の差の大きさ
        gaps = np.abs(guess.astype(np.complex128) - truth)
        diff = shown["diff"]
        assert "part" not in diff and diff["channels"] == ["y0", "y1"]
        assert gaps.min() > 0.05 * SIZES[own]
        assert np.array(diff["values"]) == pytest.approx(gaps, rel=1e-4)

        # 誤差は, 差の絵から求めた値とも, 件の表の値とも同じ
        rmse = np.sqrt((np.array(diff["values"]) ** 2).mean())
        assert view["errors"]["rmse"] == pytest.approx(rmse, rel=1e-4)
        rows = client.get(f"/api/results/{result['id']}/rows").json()["rows"]
        assert rows[2][f"rmse:y{own}"] == pytest.approx(rmse, rel=1e-4)

        # 差が最も大きい所は, 差の大きさで選び, 値は大きさと位相で返す
        place = np.unravel_index(int(np.argmax(gaps)), gaps.shape)
        gap = view["gap"]
        assert gap["place"] == list(place)
        assert gap["diff"] == pytest.approx(gaps.max(), rel=1e-5)
        for key, item in (("target", truth), ("prediction", guess)):
            assert gap[key] == pytest.approx(np.abs(item[place]), rel=1e-5)
            assert gap[f"{key}_phase"] == pytest.approx(
                np.angle(item[place]), rel=1e-5
            )

    refused = client.get(
        f"/api/results/{result['id']}/arrays/2", params={"channel": 4}
    )
    assert refused.status_code == 400
    assert "(0 から 3 まで)" in refused.json()["detail"]


def test_even_gap_is_drawn_from_zero(
    tmp_path: Path, client: TestClient
) -> None:
    """
    差の大きさがどこも 0.5 の件で, 丸めの誤差が模様に見えたり, 差の無い所に
    見えたりしないように, 差の範囲を 0 から始めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    result, _ = turned_result(client, tmp_path, gap=0.5)
    for channel in range(4):
        diff = arrays(client, result, 1, channel=channel)["panels"]["diff"]
        assert np.array(diff["values"]) == pytest.approx(
            np.full((HEIGHT, WIDTH), 0.5), rel=1e-5
        )
        assert diff["min"] == 0
        assert diff["max"] == pytest.approx(0.5, rel=1e-5)


def test_changed_phase_is_not_shown(
    tmp_path: Path, client: TestClient
) -> None:
    """
    推論した後に, 正解の位相だけが変わったときは並べず, 入力の位相だけが
    変わったときは断りを添えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント

    Returns
    ----------
    None
    """
    result, values = turned_result(client, tmp_path)
    # 複素共役は, 大きさが同じで位相だけが違う
    rewrite(tmp_path / "test.npz", x=values, y=values.conj())
    view = arrays(client, result, 1)
    assert set(view["panels"]) == {"prediction"}
    assert view["note"] == CHANGED.format(what="正解")

    rewrite(tmp_path / "test.npz", x=values.conj(), y=values)
    given = arrays(client, result, 1, side="input")
    assert given["note"] == REWRITTEN.format(what="入力")

    # 大きさだけの実数の正解に替わったときは, 形が同じでも並べない
    rewrite(tmp_path / "test.npz", x=values, y=np.abs(values))
    view = arrays(client, result, 1)
    assert set(view["panels"]) == {"prediction"}
    assert "は実数で、予測は複素数なので、並べられません" in view["note"]
    assert "推論し直してください。" in view["note"]


@pytest.mark.parametrize("complex_input", [False, True])
def test_only_complex_side_is_split(
    tmp_path: Path, client: TestClient, complex_input: bool
) -> None:
    """
    入力と予測の片方だけが複素数のとき, 複素数の側だけを大きさと位相に分ける
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        pytest が用意する一時ディレクトリ
    client: TestClient
        クライアント
    complex_input: bool
        入力が複素数か (他方は実数)

    Returns
    ----------
    None
    """
    train, values = waves(24, 0), waves(3, 1)
    if complex_input:
        nodes = {**turning("x"),
                 "parts": {"unit": "complex.ToRealImag", "inputs": "turn"}}
        last = "parts:real"
    else:
        train, values = train.real, values.real
        nodes = {"lifted": {"unit": "complex.FromRealImag", "inputs": "x"},
                 **turning("lifted")}
        last = "turn"
    # 正解は, 入力と複素数か実数かが逆のもの
    pairs = [
        (item, item.real if complex_input else item * (1 + 1j))
        for item in (train, values)
    ]
    parts = wave_parts(tmp_path / "parts", *pairs[0], nodes, last)
    np.savez(tmp_path / "test.npz", x=pairs[1][0], y=pairs[1][1])
    result = infer(
        client, create(client, parts, "train"), tmp_path / "test.npz"
    )
    dtypes = [result["input_dtype"], result["output_array"].get("dtype")]
    assert dtypes == (
        ["complex64", None] if complex_input else [None, "complex64"]
    )
    given = arrays(client, result, 0, side="input")["panels"]["input"]
    view = arrays(client, result, 0)
    assert view["note"] is None
    split = ("part" in given, "part" in view["panels"]["prediction"],
             "target_phase" in view["gap"])
    assert split == (complex_input, not complex_input, not complex_input)
    assert len(given["channels"]) == (4 if complex_input else 2)


def test_unreadable_wave_has_no_range() -> None:
    """
    数でない値しか無い複素数の配列は, 位相にも値と範囲を出さないことを確かめる
    関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    wave = np.full((1, 4), complex(np.nan, np.nan), dtype=np.complex64)
    for channel in (0, 1):
        view = array_view(wave, ["波"], channel)
        assert view["values"] == [None] * 4
        assert (view["min"], view["max"]) == (None, None)
