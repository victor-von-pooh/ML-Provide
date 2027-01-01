"""
読み込んだ推論パッケージと, その説明をキャッシュして使い回す仕組み

組み立てたモデルを持つ推論パッケージ (推論に使う) と, 一覧のための説明を分けて
キャッシュする. 一覧を開いても, 推論に使うモデルを追い出さない
"""

import os
import threading
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import ml_inference

from ml_provide.bundle_kinds import readable_bundle
from ml_provide.class_words import worded
from ml_provide.licenses import named_licenses
from ml_provide.one_request import once, real_place

# 組み立てたモデルをキャッシュする推論パッケージの数を変える環境変数
MODEL_CACHE_ENV = "ML_PROVIDE_MODEL_CACHE"

# 組み立てたモデルをキャッシュする推論パッケージの数の既定 (モデルごとにメモリを使う)
MODEL_CACHE_DEFAULT = 4

# 説明をキャッシュする推論パッケージの数 (説明は小さい)
DESCRIPTION_CACHE_SIZE = 256

# 推論パッケージの目印 (パッケージのディレクトリのファイルと重みの, 更新時刻と大きさ)
Stamp = tuple[Any, ...]

# 場所ごとの (目印, 推論パッケージ)
MODELS: OrderedDict[str, tuple[Stamp, ml_inference.Bundle]] = OrderedDict()

# 場所ごとの (目印, 重みの場所, 説明)
DESCRIPTIONS: OrderedDict[
    str, tuple[Stamp, Optional[Path], dict[str, Any]]
] = (
    OrderedDict()
)

# 場所ごとの (細かい目印, モデルを組み立てていない推論パッケージ)
LIGHTS: OrderedDict[str, tuple[Stamp, ml_inference.Bundle]] = OrderedDict()

# 場所ごとの (目印, 学習済みの重みの警告. モデルを手放した後も出すため)
WARNINGS: dict[str, tuple[Stamp, list[str]]] = {}

LOCK = threading.Lock()


def model_cache_size() -> int:
    """
    組み立てたモデルをキャッシュする推論パッケージの数を返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    size: int
        数 (環境変数 ML_PROVIDE_MODEL_CACHE. 1 以上の整数でなければ既定)
    """
    # 読めない値は既定の数
    value = os.environ.get(MODEL_CACHE_ENV, "")
    size = MODEL_CACHE_DEFAULT
    if value.strip().isdigit() and int(value) >= 1:
        size = int(value)

    return size


def file_stamp(path: Path) -> tuple[float, ...]:
    """
    ファイルの更新時刻と大きさを返す関数

    Parameters
    ----------
    path: Path
        ファイル

    Returns
    ----------
    stamp: tuple[float, ...]
        更新時刻と大きさ (無ければ空)
    """
    # 消えたファイルは空 (読み込みでエラーになる)
    stamp: tuple[float, ...] = ()
    try:
        status = path.stat()
    except OSError:
        return stamp
    stamp = (status.st_mtime, float(status.st_size))

    return stamp


def weights_of(bundle: ml_inference.Bundle) -> Optional[Path]:
    """
    推論パッケージの重みのファイルを返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        読んだ推論パッケージ

    Returns
    ----------
    weights: Optional[Path]
        重みのファイル (モデルを持たない推論パッケージは None. 距離に基づく異常の
        度合いの推論パッケージなど)
    """
    # 重みの無い推論パッケージ (バージョン 11, model が null) は None
    weights = None if bundle.info.get("model") is None else (
        bundle.weights_path
    )

    return weights


def bundle_stamp(path: str, weights: Optional[Path]) -> Stamp:
    """
    推論パッケージのディレクトリの全てのファイルと重みの目印を返す関数

    定義, データセットの説明, レシピ, inference.yaml のどれが変わっても
    読み直すため

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ
    weights: Optional[Path]
        重みのファイル (推論パッケージの外を指す場合があるため. 分からなければ None)

    Returns
    ----------
    stamp: Stamp
        ファイルの相対パス, 更新時刻, 大きさの並び
    """
    # 推論パッケージのディレクトリの中のファイル (順をそろえたもの)
    root = Path(path)
    parts: list[Any] = []
    for folder, _, names in sorted(os.walk(root)):
        for name in sorted(names):
            file = Path(folder) / name
            parts.append((str(file.relative_to(root)), file_stamp(file)))
    if weights is not None:
        parts.append(("weights", str(weights), file_stamp(weights)))
    stamp = tuple(parts)

    return stamp


def fresh_model(path: str) -> Optional[ml_inference.Bundle]:
    """
    キャッシュした推論パッケージが古くなければ返す関数

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    bundle: Optional[ml_inference.Bundle]
        推論パッケージ (キャッシュしていないか古ければ None)
    """
    # 目印の比較 (重みはキャッシュした推論パッケージの場所)
    with LOCK:
        cached = MODELS.get(path)
    bundle: Optional[ml_inference.Bundle] = None
    if cached is None:
        return bundle
    if cached[0] != bundle_stamp(path, weights_of(cached[1])):
        return bundle
    with LOCK:
        if path in MODELS:
            MODELS.move_to_end(path)
    bundle = cached[1]

    return bundle


def open_bundle(path: str) -> ml_inference.Bundle:
    """
    推論に使う推論パッケージを読む関数 (古くなければキャッシュしたものを使う)

    組み立てたモデルも推論パッケージと一緒にキャッシュする. キャッシュする数は model_cache_size

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    """
    # キャッシュした推論パッケージか, 読み直したパッケージ
    found = fresh_model(path)
    if found is not None:
        return found
    bundle = ml_inference.load_bundle(path)
    stamp = bundle_stamp(path, weights_of(bundle))
    with LOCK:
        MODELS[path] = (stamp, bundle)
        MODELS.move_to_end(path)
        while len(MODELS) > model_cache_size():
            MODELS.popitem(last=False)

    return bundle


def read_bundle(path: str) -> ml_inference.Bundle:
    """
    モデルを使わない用途 (登録の確認, 問題の設定とのつなぎ) のために
    推論パッケージを読む関数 (キャッシュしたモデルを追い出さない)

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ (キャッシュしたパッケージが古くなければそれ)
    """
    # 推論に使う推論パッケージのキャッシュには入れない読み込み
    bundle = fresh_model(path) or ml_inference.load_bundle(path)

    return bundle


def exact_stamp(path: Path) -> tuple[Any, ...]:
    """
    ファイルが同じ中身のままかを見分ける, file_stamp より細かい目印を返す関数

    Parameters
    ----------
    path: Path
        ファイルかディレクトリ (リンクはたどる)

    Returns
    ----------
    stamp: tuple[Any, ...]
        ファイルの番号, 大きさ, 更新時刻と, 中身や名前を変えた時刻
        (更新時刻を残して置き換えたファイルも見分ける. 無ければ空)
    """
    try:
        status = path.stat()
    except OSError:
        return ()
    stamp = (status.st_dev, status.st_ino, status.st_size,
             status.st_mtime_ns, status.st_ctime_ns)

    return stamp


def light_stamp(path: str) -> Stamp:
    """
    推論パッケージの実際のパスと, 中の全てのファイルとリンクの細かい目印を返す
    関数

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    stamp: Stamp
        実際のパスと, 場所, リンクの先 (リンクでなければ None), exact_stamp
        の並び
    """
    # 途中のフォルダのリンクを張り替えると, 重みを探す場所が変わるため,
    # 実際のパスも比べる
    root = real_place(Path(path).expanduser())
    parts: list[Any] = [str(root)]
    for folder, folders, names in sorted(os.walk(root)):
        for name in sorted(folders + names):
            file = os.path.join(folder, name)
            link = os.readlink(file) if os.path.islink(file) else None
            parts.append((file, link, exact_stamp(Path(file))))
    stamp = tuple(parts)

    return stamp


def light_bundle(path: str) -> ml_inference.Bundle:
    """
    モデルを使わない用途で何度も読む推論パッケージを, 変わらない間は読み直さずに
    返す関数

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ (説明とモデルの定義はキャッシュと分け合うので, 書き換え
        ない. 組み立てたモデルは分け合わない. 例外は load_bundle と同じ)
    """
    # 目印は読む前に取る (読んでいる間に変わったら, 次は読み直すように)
    stamp = light_stamp(path)
    with LOCK:
        cached = LIGHTS.get(path)
    if cached is not None:
        bundle = cached[1]
        if cached[0] == (stamp, weights_stamp(bundle)):
            with LOCK:
                if path in LIGHTS:
                    LIGHTS.move_to_end(path)
            return replace(bundle, cache=dict(bundle.cache))
    bundle = ml_inference.load_bundle(path)
    weights = weights_stamp(bundle)
    # 読んだ直後に重みが消えたら, 次に読んだときにエラーになるように残さない
    if weights_of(bundle) is not None and not weights:
        return bundle
    with LOCK:
        LIGHTS[path] = ((stamp, weights), bundle)
        LIGHTS.move_to_end(path)
        while len(LIGHTS) > DESCRIPTION_CACHE_SIZE:
            LIGHTS.popitem(last=False)

    return replace(bundle, cache=dict(bundle.cache))


def weights_stamp(bundle: ml_inference.Bundle) -> tuple[Any, ...]:
    """
    推論パッケージの重みのファイルの細かい目印を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        読んだ推論パッケージ

    Returns
    ----------
    stamp: tuple[Any, ...]
        重みの exact_stamp (モデルを持たないか, ファイルが無ければ空)
    """
    weights = weights_of(bundle)
    stamp = () if weights is None else exact_stamp(weights)

    return stamp


def remember_warnings(path: str, bundle: ml_inference.Bundle) -> None:
    """
    組み立てた推論パッケージの学習済みの重みの警告をキャッシュする関数

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    None
    """
    # 組み立てる前は警告が分からないのでキャッシュしないこと
    if "model" not in bundle.cache:
        return
    warnings = list(bundle.cache.get("pretrained_warnings") or [])
    stamp = bundle_stamp(path, weights_of(bundle))
    with LOCK:
        WARNINGS[path] = (stamp, warnings)


def describe(path: str) -> tuple[dict[str, Any], bool]:
    """
    推論パッケージの説明と, モデルを組み立てたかを返す関数

    一覧と推論パッケージの画面のため. 推論に使うパッケージのキャッシュを動かさない

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    description: dict[str, Any]
        ML-Inference の describe_bundle に, 画面で読み方を決められるか
        (readable) を足したもの (学習済みの重みの警告は, モデルを手放した
        後もキャッシュしたものを出す). クラスと陽性クラスは, 番号に
        変えて学習していてもデータに書いてある値
    loaded: bool
        組み立てたモデルを今キャッシュしているか
    """
    # 1 回の要求の中では, 同じ推論パッケージのファイルを調べ直さない
    found = once(("describe", path), lambda: described(path))

    return found


def described(path: str) -> tuple[dict[str, Any], bool]:
    """
    今のファイルと組み立てたモデルから, 推論パッケージの説明を作る関数

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    description: dict[str, Any]
        describe の説明
    loaded: bool
        組み立てたモデルを今キャッシュしているか
    """
    # 組み立てた推論パッケージがあればその説明
    bundle = fresh_model(path)
    loaded = False
    if bundle is not None:
        remember_warnings(path, bundle)
        description = {**ml_inference.describe_bundle(worded(bundle)),
                       "readable": readable_bundle(bundle)}
        loaded = "model" in bundle.cache
    else:
        description = cached_description(path)

    # 前に組み立てたときの警告 (推論パッケージが変わっていなければ)
    with LOCK:
        known = WARNINGS.get(path)
        weights = DESCRIPTIONS.get(path, (None, None))[1]
    if known is not None and not description.get("pretrained_warnings"):
        weights = weights_of(bundle) if bundle is not None else weights
        if known[0] == bundle_stamp(path, weights):
            description = {**description, "pretrained_warnings": known[1]}
    description = with_cached_weights(description)
    # (学習済みの重みのライセンスに分類の名前と申請制かを足す)
    description = {
        **description,
        "licenses": named_licenses(
            description.get("licenses"), description.get("ready")
        ),
    }

    return description, loaded


def with_cached_weights(description: dict[str, Any]) -> dict[str, Any]:
    """
    学習済みのモデルの推論パッケージの, 出どころの重みのファイルがあるかを見直す関数

    出どころの重みは推論パッケージの外 (PyTorch の保存場所) にあり, パッケージの目印に入らない
    ので, キャッシュした説明でも毎回確かめる

    Parameters
    ----------
    description: dict[str, Any]
        推論パッケージの説明

    Returns
    ----------
    description: dict[str, Any]
        ready.weights_cached を今のファイルで直した説明 (学習済みのモデルの
        推論パッケージでなければそのまま)
    """
    # 保存場所のファイルの有無だけ (中身のハッシュ値は読むときに確かめる)
    ready = description.get("ready")
    if not isinstance(ready, dict) or not ready.get("weights_file"):
        return description
    cached = Path(str(ready["weights_file"])).is_file()
    description = {**description, "ready": {**ready, "weights_cached": cached}}

    return description


def cached_description(path: str) -> dict[str, Any]:
    """
    キャッシュした説明が古くなければ返し, 古ければ読み直してキャッシュする関数

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    description: dict[str, Any]
        説明
    """
    # 説明だけのキャッシュ (モデルは組み立てないこと)
    with LOCK:
        cached = DESCRIPTIONS.get(path)
    if cached is not None and cached[0] == bundle_stamp(path, cached[1]):
        description = dict(cached[2])
        return description
    bundle = ml_inference.load_bundle(path)
    # 画面で読み方を決められるか (推論パッケージ 1 つの画面の欄を出すか)
    description = {**ml_inference.describe_bundle(worded(bundle)),
                   "readable": readable_bundle(bundle)}
    stamp = bundle_stamp(path, weights_of(bundle))
    with LOCK:
        DESCRIPTIONS[path] = (stamp, weights_of(bundle), description)
        DESCRIPTIONS.move_to_end(path)
        while len(DESCRIPTIONS) > DESCRIPTION_CACHE_SIZE:
            DESCRIPTIONS.popitem(last=False)
    description = dict(description)

    return description


def forget(path: str) -> None:
    """
    推論パッケージのキャッシュしたもの (モデル, 説明, 警告) を手放す関数

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ

    Returns
    ----------
    None
    """
    with LOCK:
        MODELS.pop(path, None)
        DESCRIPTIONS.pop(path, None)
        LIGHTS.pop(path, None)
        WARNINGS.pop(path, None)
