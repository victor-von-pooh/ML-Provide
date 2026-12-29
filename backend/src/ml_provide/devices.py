"""
言語モデルに文を書かせるデバイスを選ぶ処理

半分の精度の重みを持つ言語モデルは, 計算するデバイスが違うと丸めの差が重なり, 同じ
文を渡しても返事が途中から変わることがある. 学習の後に読んだ返事と同じになるよう
に, GPU があれば GPU で書かせる
"""
import gc
import time
from collections.abc import Callable
from typing import Any, NamedTuple, Optional

import ml_inference
import pandas as pd
import torch

CPU = "cpu"

# GPU で書けずに, CPU に切り替えた理由 (画面の文)
NO_MEMORY = "GPU のメモリが足りないので、CPU で計算した。"
NO_SUPPORT = "GPU で計算できない部分があるので、CPU で計算した。"

# GPU の計算の準備に, 1 件だけ書かせる文
WARM_UP = "."

# 計算の準備を済ませたデバイスを残す, 推論パッケージのキャッシュのキー
READY = "ready_device"


class Ran(NamedTuple):
    """
    推論の結果 (found), 計算したデバイス (device), CPU に切り替えた理由
    (switched. 切り替えなければ None), モデルの読み込みを除いた秒 (seconds)
    """

    found: Any
    device: str
    switched: Optional[str]
    seconds: float


def writes_language(bundle: ml_inference.Bundle) -> bool:
    """
    言語モデルの推論パッケージかを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    writes: bool
        渡した文の返事か続きを書くなら True
    """
    writes = isinstance(bundle.info.get("language"), dict)

    return writes


def best_device() -> str:
    """
    この PC で使える, 一番速いデバイスの名前を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    device: str
        cuda, mps, cpu のどれか
    """
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"

    return CPU


def switch_reason(error: Exception) -> Optional[str]:
    """
    GPU で起きたエラーが, CPU なら起きないものなら, 切り替える理由を返す関数

    Parameters
    ----------
    error: Exception
        起きた例外

    Returns
    ----------
    reason: Optional[str]
        画面の文 (CPU でも起きるエラーは None)
    """
    # (mps のメモリ不足は RuntimeError なので, 文で見分ける)
    if "out of memory" in str(error).lower():
        return NO_MEMORY
    if isinstance(error, NotImplementedError):
        return NO_SUPPORT

    return None


def leave_gpu(bundle: ml_inference.Bundle) -> None:
    """
    途中で止まったモデルを CPU に戻し, GPU のメモリを空ける関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    None
    """
    model = bundle.cache.get("model")
    if model is not None:
        model.to(CPU)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def make_ready(bundle: ml_inference.Bundle, device: str) -> None:
    """
    言語モデルを読み込んで, 計算するデバイスに移す関数

    GPU は初めて使うときに計算の準備をするので, 1 件だけ先に書かせておく. 準備の
    時間を含めると, 先頭の数件で測った秒から, 全ての件の時間を長く見積もる. モデル
    は推論のたびに CPU に戻るので, 済ませたことは推論パッケージのキャッシュに残す

    Parameters
    ----------
    bundle: ml_inference.Bundle
        言語モデルの推論パッケージ
    device: str
        計算するデバイス

    Returns
    ----------
    None
    """
    bundle.model()
    if device == CPU or bundle.cache.get(READY) == device:
        return
    column = bundle.dataset.info["text_column"]
    ml_inference.predict(
        bundle, pd.DataFrame({column: [WARM_UP]}), device=device
    )
    bundle.cache[READY] = device


def timed(
    bundle: ml_inference.Bundle, run: Callable[[str], Any], device: str,
    switched: Optional[str] = None
) -> Ran:
    """
    1 つのデバイスで推論し, かかった秒を測る関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    run: Callable[[str], Any]
        デバイスの名前を受け取って推論する関数
    device: str
        計算するデバイス
    switched: Optional[str] = None
        CPU に切り替えた理由

    Returns
    ----------
    ran: Ran
        結果
    """
    if writes_language(bundle):
        make_ready(bundle, device)
    began = time.perf_counter()
    found = run(device)
    ran = Ran(found, device, switched, time.perf_counter() - began)

    return ran


def on_best_device(
    bundle: ml_inference.Bundle, run: Callable[[str], Any]
) -> Ran:
    """
    言語モデルを GPU で動かし, 動かせなければ CPU で動かし直す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ (言語モデルでなければ, 今までどおり CPU で動かす)
    run: Callable[[str], Any]
        デバイスの名前を受け取って推論する関数

    Returns
    ----------
    ran: Ran
        推論の結果, 計算したデバイス, CPU に切り替えた理由, かかった秒
    """
    device = best_device() if writes_language(bundle) else CPU
    if device == CPU:
        return timed(bundle, run, CPU)
    try:
        return timed(bundle, run, device)
    except Exception as error:
        reason = switch_reason(error)
        if reason is None:
            leave_gpu(bundle)
            raise

    # (例外が GPU の値を持つので, 抜けてから空ける)
    leave_gpu(bundle)

    return timed(bundle, run, CPU, reason)
