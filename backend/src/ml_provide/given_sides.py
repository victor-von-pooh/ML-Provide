"""
2 つのファイルを組にして学習した式の推論パッケージに, 何を渡せばよいかを伝える仕組み

式が片方だけを使うもの (片方の写真だけを重ね直すもの, 写真から深度を求めるものなど) に
は, どちらのファイルを渡すかを, 両方を使うもの (写真と音の近さを求めるものなど) には, 2
つの置き方を伝える

要る入力データと置き方は ML-Inference の説明のとおりで, ここでは, その入力データが組のどちらの側か
を, 学習したデータの組の記録から引くだけにする
"""
from typing import Any, Optional

import ml_inference
from ml_inference.formula_beside import (
    NAMED_LAYOUTS,
    pair_advice,
    used_partners,
)

from ml_provide.cache import read_bundle
from ml_provide.given_tables import TABLE_KINDS

# 表の列に相手の場所を書いた組の置き方 (相手の名前は列の名前)
TABLE_LAYOUT = "table"

# 拡張子だけが違う同じ名前のファイルを隣に置いた組の置き方 (側ごとの名前が無い)
BESIDE_LAYOUT = "beside"

# ファイルではない入力データの種類
CELL_KINDS = (*TABLE_KINDS, "text")


def given_side(
    entry: dict[str, Any], description: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    組の片方だけを渡せばよい推論パッケージの, 渡す側と要らない側を返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    description: Optional[dict[str, Any]]
        推論パッケージの説明 (読めなければ None)

    Returns
    ----------
    side: Optional[dict[str, Any]]
        渡す側の名前 name (表の file_name の列の側と, 隣に置いた組は, 名前が無いの
        で None) と種類 kind, 要らない側の unneeded (name と kind の一覧. 名前の無
        い側は, 種類で見分けられるものだけ). 組で学習し, 使うのが片方だけの式でなけれ
        ば None
    """
    needed = file_materials(description)
    if len(needed) != 1:
        return None
    sides = paired_sides(read_bundle(str(entry["path"])).dataset.info)
    [used] = needed
    column = used.get("column")
    # 相手の列が組の記録に無ければ, 組のどちらの側かを言えない
    if len(sides) < 2 or column not in sides:
        return None
    side = {
        "name": sides[column]["name"], "kind": used["kind"],
        "unneeded": [
            item for key, item in sides.items() if key != column and (
                item["name"] or item["kind"] not in (None, used["kind"])
            )
        ],
    }

    return side


def given_pair(
    entry: dict[str, Any], description: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    組のファイルをどちらも渡す推論パッケージの, 渡す側と置き方を返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    description: Optional[dict[str, Any]]
        推論パッケージの説明 (読めなければ None)

    Returns
    ----------
    pair: Optional[dict[str, Any]]
        使う側の sides (name と kind の一覧. name は given_side と同じ) と, 置き方の
        文 text (組にできないデータを渡したときの文と同じ). 組の側を 2 つ以上使う式で
        ないか, 置き方の文が無ければ None
    """
    needed = file_materials(description)
    if len(needed) < 2:
        return None
    bundle = read_bundle(str(entry["path"]))
    sides = paired_sides(bundle.dataset.info)
    columns = [item.get("column") for item in needed]
    text = pair_advice(bundle)
    if not text or not {*columns} <= {*sides}:
        return None
    pair = {"sides": [sides[column] for column in columns], "text": text}

    return pair


def file_materials(
    description: Optional[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    式が使う入力データのうち, ファイルで渡すものを返す関数

    Parameters
    ----------
    description: Optional[dict[str, Any]]
        推論パッケージの説明 (読めなければ None)

    Returns
    ----------
    needed: list[dict[str, Any]]
        入力データ (name, kind と, 相手なら column). 式の推論パッケージでなければ空
    """
    if not description or not description.get("formula"):
        return []
    needed = [item for item in description.get("materials") or []
              if item["kind"] not in CELL_KINDS]

    return needed


def used_partner(
    bundle: Optional[ml_inference.Bundle]
) -> Optional[dict[str, Any]]:
    """
    式が, 件のファイルを使わず, 組の相手だけを使うときの, 相手の入力データを返す関数

    結果の画面の「入力」を, 計算に使った側のファイルにするため

    Parameters
    ----------
    bundle: Optional[ml_inference.Bundle]
        推論した推論パッケージ (読めなければ None)

    Returns
    ----------
    partner: Optional[dict[str, Any]]
        入力データ (name, kind と, 場所を書いた列 column) と, 組の中での名前 side. 相手を 2
        つ以上使う式では 1 つ目. 件のファイルを使うなら None
    """
    partners = [] if bundle is None else used_partners(bundle)
    if bundle is None or not partners:
        return None
    first, *_ = partners
    sides = paired_sides(bundle.dataset.info)
    side = sides.get(first["column"], {}).get("name") or first["column"]
    partner = {**first, "side": side}

    return partner


def paired_sides(info: dict[str, Any]) -> dict[Optional[str], dict[str, Any]]:
    """
    学習したデータの組の, 側ごとの名前と種類を返す関数

    Parameters
    ----------
    info: dict[str, Any]
        データセットの説明 (dataset.yaml)

    Returns
    ----------
    sides: dict[Optional[str], dict[str, Any]]
        入力データの列の名前 (件の側は None) から, name と kind (記録に無ければ None). 名
        前か表の列で組にしたデータでなければ空
    """
    source = info.get("source") or {}
    files = [
        item for item in source.get("paired_files") or []
        if item["layout"] in (*NAMED_LAYOUTS, BESIDE_LAYOUT, TABLE_LAYOUT)
    ]
    arrays = source.get("paired_arrays") or []
    if not files and not arrays:
        return {}
    # 配列との組は, 件の側の名前と, 相手の種類が記録に無い. ファイルの組は, 件と相手の
    # 種類が違う (写真と音など) ときだけ, 件の種類を別に記録している
    first = files[0] if files else {}
    sides = {None: {
        "name": first.get("main") or None,
        "kind": first.get("main_kind", first.get("kind")),
    }, **{
        item["column"]: {
            "name": None if item["layout"] == BESIDE_LAYOUT else item["place"],
            "kind": item["kind"],
        } for item in files
    }, **{
        item["column"]: {"name": item["column"], "kind": "array"}
        for item in arrays
    }}

    return sides
