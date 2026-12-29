"""
2 つのファイルを組にして学習しても, 式が片方だけを使う推論パッケージ (片方の写真だけを
重ね直すもの, 写真から深度を求めるものなど) に, どちらのファイルを渡せばよいかを伝え
る仕組み

要る材料は ML-Inference の説明のとおりで, ここでは, その材料が組のどちらの側かを,
学習したデータの組の記録から引くだけにする
"""
from typing import Any, Optional

from ml_inference.formula_beside import NAMED_LAYOUTS

from ml_provide.cache import read_bundle
from ml_provide.given_tables import TABLE_KINDS

# 表の列に相手の場所を書いた組の置き方 (相手の名前は列の名前)
TABLE_LAYOUT = "table"

# ファイルではない材料の種類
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
        渡す側の名前 name (表の file_name の列の側は, 名前が無いので None) と種類
        kind, 要らない側の unneeded (name と kind の一覧). 組で学習し, 使うのが片
        方だけの式でなければ None
    """
    if not description or not description.get("formula"):
        return None
    needed = [item for item in description.get("materials") or []
              if item["kind"] not in CELL_KINDS]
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
        "unneeded": [item for key, item in sides.items()
                     if key != column and item["name"]],
    }

    return side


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
        材料の列の名前 (件の側は None) から, name と kind (記録に無ければ None). 名
        前か表の列で組にしたデータでなければ空
    """
    source = info.get("source") or {}
    files = [item for item in source.get("paired_files") or []
             if item["layout"] in (*NAMED_LAYOUTS, TABLE_LAYOUT)]
    arrays = source.get("paired_arrays") or []
    if not files and not arrays:
        return {}
    # 配列との組は, 件の側の名前と, 相手の種類が記録に無い
    first = files[0] if files else {}
    sides = {None: {
        "name": first.get("main") or None, "kind": first.get("kind")
    }, **{
        item["column"]: {"name": item["place"], "kind": item["kind"]}
        for item in files
    }, **{
        item["column"]: {"name": item["column"], "kind": "array"}
        for item in arrays
    }}

    return sides
