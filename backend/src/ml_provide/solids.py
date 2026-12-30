"""
結果の 1 件から取り出した立体を, 画面で回して見る図の値にする部分

STL に書く面の三角形を渡す. 三角形が多すぎる細かい立体だけは, 近い頂点をまとめて減らす
"""
import math
from typing import Any

import numpy as np
from ml_modelcontrol.shapes import Surface

# 図に渡す三角形の数の上限. 超えたら, 近い頂点をまとめて減らす
MOST_FACES = 200_000


def corner_normals(surface: Surface) -> np.ndarray:
    """
    頂点ごとの, 外を向いた面の向きを返す関数

    Parameters
    ----------
    surface: Surface
        面

    Returns
    ----------
    normals: np.ndarray
        (頂点の数, 3) の, 周りの三角形の法線の合計 (広い三角形ほど重い)
    """
    faces, sides = surface.faces.ravel(), surface.normals().repeat(3, axis=0)
    normals = np.stack([
        np.bincount(faces, side, len(surface.points)) for side in sides.T
    ], axis=1)

    return normals


def grouped_corners(
    points: np.ndarray, normals: np.ndarray, size: float
) -> np.ndarray:
    """
    同じ区画にあり, 同じ側を向く頂点に, 同じ番号を付ける関数

    Parameters
    ----------
    points: np.ndarray
        (頂点の数, 3) の座標
    normals: np.ndarray
        (頂点の数, 3) の面の向き
    size: float
        区画の 1 辺

    Returns
    ----------
    groups: np.ndarray
        頂点ごとの, 0 から数えたまとまりの番号
    """
    # 薄い板の表と裏を 1 つにしないように, 一番向いている軸と側も分け方に入れる
    axes = np.abs(normals).argmax(axis=1)
    keys = 2 * axes + (normals[np.arange(len(axes)), axes] < 0)
    places = np.floor((points - points.min(axis=0)) / size).astype(np.int64)
    for place in places.T:
        keys = keys * (int(place.max()) + 1) + place
    groups = np.unique(keys, return_inverse=True)[1]

    return groups


def distinct_faces(faces: np.ndarray) -> np.ndarray:
    """
    頂点をまとめた後の三角形から, つぶれたものと, 重なった 2 枚目からを除く関数

    Parameters
    ----------
    faces: np.ndarray
        (三角形の数, 3) の頂点の番号

    Returns
    ----------
    faces: np.ndarray
        残した三角形
    """
    faces = faces[(faces != np.roll(faces, 1, axis=1)).all(axis=1)]

    # 向きを変えずに, 番号の一番小さい頂点から始まるようにそろえて比べる
    starts = (faces.argmin(axis=1)[:, None] + np.arange(3)) % 3
    faces = np.unique(np.take_along_axis(faces, starts, axis=1), axis=0)

    return faces


def coarser(surface: Surface, most: int) -> Surface:
    """
    近い頂点をまとめて, 三角形の数を減らした面を返す関数

    Parameters
    ----------
    surface: Surface
        面
    most: int
        三角形の数の上限

    Returns
    ----------
    coarse: Surface
        三角形を減らした面. 座標の範囲は元と同じ
    """
    points, normals = surface.points, corner_normals(surface)

    # 滑らかな面では, 1 つの頂点に三角形が 2 枚ずつ付く. 頂点 1 つが受け持つ広さから,
    # 隣の頂点までの間を見積もり, まだ多ければ区画を広げる
    size = math.sqrt(surface.area() / (most / 2))
    while True:
        groups = grouped_corners(points, normals, size)
        faces = distinct_faces(groups[surface.faces])
        if len(faces) <= most:
            break
        size *= max(1.1, math.sqrt(len(faces) / most))

    # まとまりの真ん中に置く. 丸い所の端は内側に寄るので, 端の座標は元に戻す
    counts = np.bincount(groups)
    middles = np.stack([
        np.bincount(groups, column) / counts for column in points.T
    ], axis=1)
    axes = np.arange(points.shape[1])
    for ends in (points.argmin(axis=0), points.argmax(axis=0)):
        middles[groups[ends], axes] = points[ends, axes]
    coarse = Surface(middles, faces)

    return coarse


def solid_view(surface: Surface) -> dict[str, Any]:
    """
    面を, 画面で回して見る図の値にする関数

    Parameters
    ----------
    surface: Surface
        STL に書く面

    Returns
    ----------
    view: dict[str, Any]
        points (頂点の座標), faces (三角形ごとの頂点の番号. 外から見て反時計回り),
        closed (閉じた面か. 閉じた面では裏側が見えない), coarse (三角形を減らしたか)
    """
    coarse = len(surface.faces) > MOST_FACES
    shown = coarser(surface, MOST_FACES) if coarse else surface

    # 送る量を減らすため, 図で見分けられない細かい桁は丸める
    width = float(np.ptp(shown.points, axis=0).max()) or 1.0
    digits = 5 - math.floor(math.log10(width))
    view = {
        "points": np.round(shown.points, digits).tolist(),
        "faces": shown.faces.tolist(), "closed": surface.is_closed(),
        "coarse": coarse
    }

    return view
