"""
言語モデルに文を書かせるデバイスを選ぶ処理のテスト
"""

from types import SimpleNamespace
from typing import Any

import pytest

import ml_provide.devices as devices_module
from ml_provide.api import text_frame
from ml_provide.devices import (
    NO_MEMORY,
    NO_SUPPORT,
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
    assert found == (f"{used} の文", used, None)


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

    assert on_best_device(bundle, run) == ("文", "cpu", reason)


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
