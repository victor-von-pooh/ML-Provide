"""
数値の配列の推論パッケージの予測が, 元の単位の値か, 標準化されたままの値かを
見分ける関数

配列の課題の学習のコードは, 正解をチャンネルごとに標準化して学習する. 推論
パッケージが元の単位に戻す値 (model の target_scale) を持たなければ, 予測は標準化
されたままの値で出る. 標準化せずに学習したモデルに戻す値を付けた推論パッケージの
予測も, 元の単位からずれる. どちらも元の単位の正解とは比べられず, 見ただけでは
気付きにくいので, 推論パッケージと結果の画面で注意を出す
"""
import logging
import math
from pathlib import Path
from typing import Any, Optional

from ml_provide.result_verdicts import (
    BUNDLE_DIR,
    BUNDLE_FILE,
    experiment_of,
    traced_places,
)
from ml_provide.splits import read_yaml
from ml_provide.store import Store

LOGGER = logging.getLogger(__name__)

# 数値の配列の出力の形
ARRAY_FORM = "array"

# 予測の値の単位. 順に, 元の単位の値 (戻した値と, 標準化せずに学習したモデルの
# 値), 標準化されたままの値, 標準化せずに学習したモデルの値に戻す計算をした
# 値, 戻す値を持たず, 標準化して学習したかも分からない値
ORIGINAL = "original"
STANDARDIZED = "standardized"
RESCALED = "rescaled"
UNSURE = "unsure"

# 元の単位の値でないと分かっている単位の, そう言える訳 (後ろに「ので、」を
# 続けて, 判定できない理由と, 正解と比べた数を出さない理由の文にする)
UNSCALED_WHY = {
    STANDARDIZED: "予測が標準化されたままの値な",
    RESCALED: "標準化せずに学習したモデルの予測に、元の単位に戻す計算をして"
    "いる",
}

# 学習の記録から分かる, 正解の標準化. 順に, 標準化して学習した, 標準化せずに
# 学習した, 学習のコードが作った推論パッケージに戻す値が無い, 分からない.
# 戻す値が無い実験は, 標準化しなかったのか, 値を渡し忘れたのかを見分けられない
SCALED = "scaled"
PLAIN = "plain"
UNSTATED = "unstated"
UNKNOWN = "unknown"

# 元の単位の値と言えないときの, 画面に必ず出す注意 (text) と直し方 (next).
# 直し方が指す欄は, 推論パッケージを作る画面にある
REMAKE = (
    "「推論パッケージを足す」の「学習の結果から作る」で推論パッケージを作り"
    "直し、「予測の値の単位」で、元の単位に戻す方を選んでください。"
)
UNIT_NOTES = {
    STANDARDIZED: {
        "text": "予測は、標準化されたままの値です。元の単位の値ではないので、"
        "大きさをそのまま読めず、正解とも比べられません。",
        "next": f"元の単位の値にするには、{REMAKE}",
    },
    RESCALED: {
        "text": "標準化せずに学習したモデルの予測に、元の単位に戻す計算をして"
        "います。元の単位の値ではなくなるので、大きさをそのまま読めず、正解とも"
        "比べられません。",
        "next": "元の単位の値にするには、「推論パッケージを足す」の「学習の"
        "結果から作る」で、同じ実験を選んで推論パッケージを作り直してください。",
    },
    UNSURE: {
        "text": "この推論パッケージは、予測を元の単位に戻す値を持っていません。"
        "標準化して学習したモデルなら、予測は標準化されたままの値で、正解と"
        "比べた数も使えません。",
        "next": f"標準化して学習した場合は、{REMAKE}",
    },
}

# 標準化せずに学習したモデルに, 元の単位に戻す値を付けて作るのを断る理由と,
# 直し方
NEEDLESS_SCALE = (
    "学習の記録によると、正解を標準化せずに学習したモデルです。予測は元の単位"
    "の値で出ます。戻す計算をすると違う値になるので、戻す値 (target_scale) を"
    "付けずに作ってください。"
)


def is_formula(info: dict[str, Any]) -> bool:
    """
    書いた式で値を求める推論パッケージかを返す関数

    Parameters
    ----------
    info: dict[str, Any]
        inference.yaml の中身か, 推論パッケージの説明

    Returns
    ----------
    result: bool
        inference.yaml の model が, 渡した件を一度に計算するか (whole) を
        持つか, 説明が式 (formula) を持つなら True
    """
    model = info.get("model")
    result = info.get("formula") is not None or (
        isinstance(model, dict) and "whole" in model
    )

    return result


def is_array(info: Any) -> bool:
    """
    数値の配列の推論パッケージかを返す関数

    Parameters
    ----------
    info: Any
        inference.yaml の中身

    Returns
    ----------
    result: bool
        出力の形が数値の配列なら True (書いた式で求める値は, 正解の予測で
        はなく, 正解の単位に戻すものでもないので False)
    """
    output = info.get("output") if isinstance(info, dict) else None
    result = (
        isinstance(output, dict) and output.get("form") == ARRAY_FORM
        and not is_formula(info)
    )

    return result


def restores(info: Any) -> bool:
    """
    数値の配列の推論パッケージが, 予測を元の単位に戻す値を持つかを返す関数

    Parameters
    ----------
    info: Any
        inference.yaml の中身

    Returns
    ----------
    result: bool
        数値の配列の推論パッケージで, model の target_scale を持つなら True
    """
    model = info.get("model") if is_array(info) else None
    result = (
        isinstance(model, dict) and model.get("target_scale") is not None
    )

    return result


def channel_values(values: Any) -> Optional[list[float]]:
    """
    標準化の値の, チャンネルの順の並びを返す関数

    Parameters
    ----------
    values: Any
        model.target_scale の center か scale

    Returns
    ----------
    numbers: Optional[list[float]]
        有限の数の並び (他の形なら None)
    """
    if not isinstance(values, list) or not values or not all(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value) for value in values
    ):
        return None

    return [float(value) for value in values]


def changes_nothing(center: list[float], scale: list[float]) -> bool:
    """
    元の単位に戻す計算をしても, 値が変わらないかを返す関数

    Parameters
    ----------
    center: list[float]
        チャンネルの順の, 引いた値
    scale: list[float]
        チャンネルの順の, 割った値

    Returns
    ----------
    result: bool
        全てのチャンネルが平均 0 と標準偏差 1 なら True
    """
    result = all(value == 0 for value in center) and (
        all(value == 1 for value in scale)
    )

    return result


def moves_values(given: Any) -> bool:
    """
    元の単位に戻す値を付けると, 予測の値が変わるかを返す関数

    Parameters
    ----------
    given: Any
        target_scale (center と scale の辞書か, 学習用の分割から求める train)

    Returns
    ----------
    result: bool
        center と scale がチャンネルの順の数の並びで, 値の変わらない 0 と 1
        なら False. 他の形は変わるとみなして True
    """
    center, scale = (
        channel_values(given.get(key)) if isinstance(given, dict) else None
        for key in ("center", "scale")
    )
    result = (
        center is None or scale is None or not changes_nothing(center, scale)
    )

    return result


def learned_scale(places: list[Path]) -> dict[str, Any]:
    """
    数値の配列の正解を, 学習のコードがどう標準化したかを返す関数

    学習のコードは, 学習の最後に実験の中へ推論パッケージを作り, 標準化に
    使った平均と標準偏差を target_scale に渡す. 標準化しないコードは, 平均 0
    と標準偏差 1 を渡すか, 何も渡さない. 同じ重みから作る推論パッケージの
    モデルも, 同じ単位の値を出す

    Parameters
    ----------
    places: list[Path]
        元の実験をたどる場所 (traced_places の並びか, 画面で選んだ重みの場所)

    Returns
    ----------
    learned: dict[str, Any]
        state (SCALED, PLAIN, UNSTATED, UNKNOWN のどれか) と, SCALED なら
        標準化に使ったチャンネルの順の center と scale (他は None)
    """
    # 最初にたどれた実験だけを見る (結果の判定と同じ)
    info: Any = None
    for place in places:
        try:
            run = experiment_of(place)
        except (OSError, RuntimeError, ValueError):
            continue
        if run is not None:
            info = read_yaml(run / BUNDLE_DIR / BUNDLE_FILE)
            break
    learned: dict[str, Any] = {
        "state": UNKNOWN, "center": None, "scale": None
    }
    if not is_array(info):
        return learned
    if not restores(info):
        return {**learned, "state": UNSTATED}
    given = info["model"]["target_scale"]
    center, scale = (
        channel_values(given.get(key)) if isinstance(given, dict) else None
        for key in ("center", "scale")
    )
    if center is None or scale is None or len(center) != len(scale):
        return learned
    if changes_nothing(center, scale):
        return {**learned, "state": PLAIN}

    return {"state": SCALED, "center": center, "scale": scale}


def needless_scale(form: Optional[str], scale: Any, weights: str) -> bool:
    """
    標準化せずに学習したモデルに, 元の単位に戻す値を付けて推論パッケージを
    作ろうとしているかを返す関数

    作る画面は戻す選び方を出さないが, API を直に呼ぶと付けられる. 作った後で
    気付いて作り直さなくて済むように, 作る前に断る

    Parameters
    ----------
    form: Optional[str]
        作る推論パッケージの出力の形
    scale: Any
        渡された target_scale (train, center と scale, None)
    weights: str
        選んだ実験のフォルダか重みのファイル

    Returns
    ----------
    result: bool
        数値の配列で, 標準化せずに学習したと分かっているのに, 値が変わる
        target_scale を渡していれば True
    """
    if form != ARRAY_FORM or scale is None:
        return False
    result = (
        learned_scale([Path(weights)])["state"] == PLAIN
        and moves_values(scale)
    )

    return result


def value_unit(info: Any, places: list[Path]) -> Optional[str]:
    """
    推論パッケージの予測の値の単位を返す関数

    Parameters
    ----------
    info: Any
        inference.yaml の中身
    places: list[Path]
        元の実験をたどる場所

    Returns
    ----------
    unit: Optional[str]
        ORIGINAL, STANDARDIZED, RESCALED, UNSURE のどれか (数値の配列の
        推論パッケージでなければ None)
    """
    if not is_array(info):
        return None
    state = learned_scale(places)["state"]
    if restores(info):
        # 断る前に作ったものや, ML-Inference で作ったもの
        shifted = state == PLAIN and moves_values(
            info["model"]["target_scale"]
        )
        return RESCALED if shifted else ORIGINAL

    # 標準化せずに学習したモデルは, 戻さなくても元の単位の値を出す
    units = {SCALED: STANDARDIZED, PLAIN: ORIGINAL}

    return units.get(str(state), UNSURE)


def bundle_unit(entry: dict[str, Any]) -> Optional[str]:
    """
    登録した推論パッケージの, 予測の値の単位を返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    unit: Optional[str]
        value_unit の値
    """
    info = read_yaml(Path(str(entry["path"])) / BUNDLE_FILE)
    unit = value_unit(info, traced_places(entry, {}))

    return unit


def inferred_unit(
    info: Any, store: Store, result: dict[str, Any], bundle_id: str
) -> Optional[str]:
    """
    推論したばかりの結果の, 予測の値の単位を返す関数

    Parameters
    ----------
    info: Any
        推論パッケージの inference.yaml の中身
    store: Store
        登録の保存場所
    result: dict[str, Any]
        推論の結果 (bundle に推論パッケージの場所を持つ)
    bundle_id: str
        推論パッケージの識別子

    Returns
    ----------
    unit: Optional[str]
        value_unit の値
    """
    unit = value_unit(info, traced_places(store.find(bundle_id), result))

    return unit


def with_value_unit(
    meta: dict[str, Any], store: Optional[Store],
    cache: Optional[dict[str, Optional[str]]] = None
) -> dict[str, Any]:
    """
    予測の値の単位を持たない配列の結果の中身に, 単位を足す関数

    単位 (value_unit) は推論したときに残す. 残す前に推論した結果は, 推論
    パッケージを読んで見分ける. result.yaml には書き戻さない

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の保存場所 (省くと, 推論したときの推論パッケージの場所だけを見る)
    cache: Optional[dict[str, Optional[str]]] = None
        推論パッケージの識別子と場所ごとの単位 (一覧で同じ推論パッケージを
        何度も読まないため)

    Returns
    ----------
    meta: dict[str, Any]
        value_unit を足した中身. 既に持つ結果, 配列でない結果, 推論
        パッケージを読めない結果は元のまま. どんなエラーでも元のままにし,
        エラーは警告のログに残す
    """
    if meta.get("output_form") != ARRAY_FORM or meta.get("value_unit"):
        return meta
    bundle = meta.get("bundle")
    path = bundle.get("path") if isinstance(bundle, dict) else None
    key = f"{meta.get('bundle_id')}\n{path}"
    if cache is not None and key in cache:
        unit = cache[key]
    else:
        try:
            entry = None if store is None else store.find(
                str(meta.get("bundle_id"))
            )
            place = entry["path"] if entry is not None else path
            unit = None if place is None else value_unit(
                read_yaml(Path(str(place)) / BUNDLE_FILE),
                traced_places(entry, meta)
            )
        except Exception as error:
            LOGGER.warning("予測の値の単位を見分けられません", exc_info=error)
            unit = None
        if cache is not None:
            cache[key] = unit
    if unit is None:
        return meta

    return {**meta, "value_unit": unit}
