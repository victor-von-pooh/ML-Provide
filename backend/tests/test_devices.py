"""
言語モデルに文を書かせるデバイスを選ぶ処理のテスト
"""

from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest
import torch

import ml_provide.devices as devices_module
from ml_provide.api import text_frame
from ml_provide.devices import (
    NO_MEMORY,
    NO_SUPPORT,
    WARM_UP,
    make_ready,
    on_best_device,
)


class Moved:
    """
    どのデバイスに移したかを覚える, モデルの代わり
    """

    def __init__(self) -> None:
        self.places: list[str] = []

    def to(self, device: str) -> None:
        """
        移したデバイスを残す関数

        Parameters
        ----------
        device: str
            デバイスの名前

        Returns
        ----------
        None
        """
        self.places.append(device)


def writer(language: bool = True) -> Any:
    """
    モデルを読み込んだ推論パッケージの代わりを作る関数

    Parameters
    ----------
    language: bool = True
        言語モデルか

    Returns
    ----------
    bundle: Any
        on_best_device が読む所だけを持つ値
    """
    bundle = SimpleNamespace(
        info={"language": {"chat": True}} if language else {},
        cache={"model": Moved()},
    )

    return bundle


@pytest.fixture(autouse=True)
def gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """
    GPU (mps) のある PC にする関数

    Parameters
    ----------
    monkeypatch: pytest.MonkeyPatch
        pytest の差し替え

    Returns
    ----------
    None
    """
    monkeypatch.setattr(devices_module, "best_device", lambda: "mps")
    monkeypatch.setattr(devices_module, "make_ready", lambda *_: None)


@pytest.mark.parametrize("language, used", [(True, "mps"), (False, "cpu")])
def test_only_language_uses_gpu(language: bool, used: str) -> None:
    """
    言語モデルだけを GPU で動かし, 他は今までどおり CPU で動かすことを確かめる
    関数

    Parameters
    ----------
    language: bool
        言語モデルか
    used: str
        使うデバイス

    Returns
    ----------
    None
    """
    found = on_best_device(writer(language), lambda device: f"{device} の文")
    assert found[:3] == (f"{used} の文", used, None)
    assert found.seconds >= 0


@pytest.mark.parametrize("error, reason", [
    (RuntimeError("MPS backend out of memory (MPS allocated: 9 GB)"),
     NO_MEMORY),
    (RuntimeError("CUDA out of memory. Tried to allocate 2 GiB"), NO_MEMORY),
    (NotImplementedError("not implemented for the MPS device"), NO_SUPPORT),
])
def test_falls_back_to_cpu(error: Exception, reason: str) -> None:
    """
    GPU で動かせなければ, モデルを CPU に戻して動かし直し, 理由を返すことを確か
    める関数

    Parameters
    ----------
    error: Exception
        GPU で起きるエラー
    reason: str
        画面に出す理由

    Returns
    ----------
    None
    """
    bundle = writer()

    def run(device: str) -> str:
        if device != "cpu":
            raise error
        # (動かし直す前に, 途中まで GPU にあったモデルを戻す)
        assert bundle.cache["model"].places == ["cpu"]
        return "文"

    assert on_best_device(bundle, run)[:3] == ("文", "cpu", reason)


def test_other_errors_are_told() -> None:
    """
    CPU でも起きるエラーは, 動かし直さずにそのまま伝えることを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tried = []

    def run(device: str) -> str:
        tried.append(device)
        raise ValueError("文の列 question がありません。")

    bundle = writer()
    with pytest.raises(ValueError, match="文の列 question"):
        on_best_device(bundle, run)
    assert tried == ["mps"]
    assert bundle.cache["model"].places == ["cpu"]


@pytest.mark.parametrize("device, texts", [
    ("mps", [WARM_UP]), ("cpu", []),
])
def test_first_use_is_not_counted(
    device: str, texts: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    初めて使う GPU の準備を, 1 件の秒に含めないように, 測る前に 1 件だけ書かせ,
    2 回目からは書かせないことを確かめる関数

    Parameters
    ----------
    device: str
        計算するデバイス (モデルは推論のたびに CPU に戻る)
    texts: list[str]
        先に書かせる文
    monkeypatch: pytest.MonkeyPatch
        pytest の差し替え

    Returns
    ----------
    None
    """
    given: list[str] = []

    def predict(_: Any, frame: pd.DataFrame, device: str) -> None:
        given.extend(frame["question"])

    monkeypatch.setattr(devices_module.ml_inference, "predict", predict)
    bundle = writer()
    bundle.model = lambda: torch.nn.Linear(1, 1)
    bundle.dataset = SimpleNamespace(info={"text_column": "question"})
    make_ready(bundle, device)
    make_ready(bundle, device)
    assert given == texts


@pytest.mark.parametrize("language, kept", [
    (True, ["返品できますか。 ", "\n鞄です。"]),
    (False, ["返品できますか。", "鞄です。"]),
])
def test_language_reads_spaces(language: bool, kept: list[str]) -> None:
    """
    言語モデルには, 画面に書いた文を前後の空白も含めて渡すことを確かめる関数

    Parameters
    ----------
    language: bool
        言語モデルか
    kept: list[str]
        渡す文

    Returns
    ----------
    None
    """
    bundle = writer(language)
    bundle.kind = "text"
    bundle.dataset = SimpleNamespace(info={"text_column": "question"})
    frame = text_frame(bundle, ["返品できますか。 ", " ", "\n鞄です。"])
    assert frame["question"].tolist() == kept
