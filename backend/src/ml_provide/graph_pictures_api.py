"""
グラフの答えを図で見るための, 頂点の置き場所と値を渡す API

頂点の置き場所と辺の両端は, ML-Inference が推論のときに結果に残す. ここでは, 答えの
表の値を頂点か辺の順に並べて添える. 値を結果に二重に残さないので, 図と表の値がいつも
同じになる
"""
import math
import re
from typing import Any, Optional

import ml_inference
import pandas as pd
from fastapi import APIRouter, HTTPException, Request
from ml_inference.graph_pictures import MOST_EDGES, MOST_NODES

from ml_provide.api import find_result_meta, read_frame

router = APIRouter()

# 断る理由 (画面の文)
NO_PICTURES = (
    "この結果には、図にできるグラフの記録がありません。グラフをもう一度推論すると残ります。"
)


def answer_columns(name: str, columns: list[str]) -> list[str]:
    """
    答えの表から, 求めた値の列を選ぶ関数

    Parameters
    ----------
    name: str
        求めた値の名前
    columns: list[str]
        答えの表の列

    Returns
    ----------
    found: list[str]
        値の名前の列. 1 行に 2 つ以上の値があれば, 値の名前の後ろに番号の付いた列
    """
    # 渡した表の同じ名前の列は, ML-Inference が「(入力)」を付けている
    if name in columns:
        return [name]
    numbered = re.compile(re.escape(name) + r" \d+( 実部| 虚部)?")
    found = [column for column in columns if numbered.fullmatch(column)]

    return found


def values_at(values: pd.Series, rows: list[int]) -> list[Optional[float]]:
    """
    答えの表の列から, 選んだ行の値を並べる関数

    Parameters
    ----------
    values: pd.Series
        答えの表の列
    rows: list[int]
        行の番号

    Returns
    ----------
    picked: list[Optional[float]]
        行の順の値 (推論しなかった行と, 有限でない値は None)
    """
    picked = [
        value if math.isfinite(value) else None
        for value in values.reindex(rows).astype(float).tolist()
    ]

    return picked


@router.get("/results/{result_id}/graphs")
def get_result_graphs(request: Request, result_id: str) -> dict[str, Any]:
    """
    始めの何枚かのグラフの, 図と値を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id

    Returns
    ----------
    view: dict[str, Any]
        table (値が 1 行に 1 つある表. nodes, edges, graphs のどれか), count (渡し
        たグラフの枚数), most_nodes と most_edges (図にする頂点と辺の数の上限),
        columns (値の列), graphs (グラフごとの name, 推論しなかった理由 reason, 頂
        点と辺の数 nodes と edges, 頂点の置き場所と辺の両端 picture (大きすぎて図
        にしていなければ None), 列ごとの値 values (picture の頂点か辺の順. 図の無
        いグラフは空))

    Raises
    ----------
    HTTPException
        グラフの記録が無い結果は 404
    """
    place, meta = find_result_meta(request, result_id)
    pictures = ml_inference.read_graph_pictures(place)
    if pictures is None:
        raise HTTPException(404, NO_PICTURES)
    frame = read_frame(place, meta)
    columns = answer_columns(str((meta.get("formula") or {}).get("name")),
                             list(frame.columns))
    graphs = [{
        "name": graph["name"], "reason": graph["reason"],
        "nodes": graph["nodes"], "edges": graph["edges"],
        "picture": graph.get("picture"),
        "values": {column: values_at(frame[column], graph.get("rows", []))
                   for column in columns}
    } for graph in pictures["graphs"]]
    view = {
        "table": pictures["table"], "count": pictures["count"],
        "most_nodes": MOST_NODES, "most_edges": MOST_EDGES,
        "columns": columns, "graphs": graphs
    }

    return view
