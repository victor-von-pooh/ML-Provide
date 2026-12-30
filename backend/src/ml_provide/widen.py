"""
取り分けた評価の行に, 列を足した新しいデータから, 足した列の値を入れる API

次の問題で列を足すと, 新しいモデルは取り分けた評価の行を予測できない. 新しい
データから同じ行を探して足した列の値を書けば, 前のモデルと同じ行で比べられる.
書き出す場所の決まりと守り方は, 行の取り分け (set_aside) と同じ
"""

from typing import Any, Optional

import ml_inference
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

from ml_provide.api import find_bundle
from ml_provide.measure import data_mark
from ml_provide.set_aside import (
    EXISTS,
    SET_ASIDE_LOCK,
    Watched,
    absolute_path,
    lacking_reason,
    opened_bundle,
    writable_directory,
    write_error,
    written_sides,
)

router = APIRouter()

# 断る理由 (画面の文)
NO_EVALUATION = "評価に使う行のファイルを指定してください。"
NO_SOURCE = "列を足したデータのファイルを指定してください。"
NO_COLUMNS = (
    "モデルが予測に使う列 ({names}) がデータに無いので、評価に使う行に、新しい"
    "列の値を入れられません。学習に使ったデータと同じ列があるデータを選んで"
    "ください。"
)
CHANGED = (
    "評価に使う行に新しい列の値を入れている間に、データが書き換わりました。"
    "もう一度試してください。"
)
REBUILT = (
    "評価に使う行に新しい列の値を入れている間に、推論パッケージが作り直された"
    "か、消されました。もう一度試してください。"
)


class WidenRequest(BaseModel):
    # 取り分けた評価の行 (取り分けの evaluation の path と options)
    evaluation: str
    evaluation_options: Optional[dict[str, Any]] = None
    # 列を足した新しいデータの場所と, 読み込みの設定
    source: str
    options: Optional[dict[str, Any]] = None
    # 新しいデータで学習した推論パッケージの id. 学習に使った行を評価から外す.
    # 省くと学習の前とみなし, 評価の行を除いた残りの行も書き出す
    learned_bundle: Optional[str] = None
    # CSV を書き出すフォルダ (まだ無い場所)
    directory: str


@router.post("/bundles/{bundle_id}/widen-evaluation")
def widen_evaluation(
    request: Request, bundle_id: str, body: WidenRequest
) -> dict[str, Any]:
    """
    取り分けた評価の行に, 列を足した新しいデータから足した列の値を入れて, CSV
    に書き出す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        評価の行を取り分けた, 前の問題の推論パッケージの id
    body: WidenRequest
        評価の行, 新しいデータ, 学習した推論パッケージ, 書き出す場所

    Returns
    ----------
    result: dict[str, Any]
        ml_inference.widen_evaluation の値. evaluation と rest (path, rows,
        options), 元の評価の行の数 total, 外した行の理由ごとの数 left_out,
        足した列の名前 columns, 入れられない理由の reason. 入れられないのは
        普通に起きるので, エラーにはしない

    Raises
    ----------
    HTTPException
        推論パッケージが無い場合は 404. データが無いか読めない場合, 書き出せ
        ない場合, 途中で推論パッケージかデータが変わった場合は 400
    """
    entries = [find_bundle(request, found) for found in (
        bundle_id, body.learned_bundle
    ) if found is not None]
    files = [absolute_path(body.evaluation, NO_EVALUATION),
             absolute_path(body.source, NO_SOURCE)]
    directory = writable_directory(request, body.directory)
    with SET_ASIDE_LOCK:
        opened = [opened_bundle(entry, REBUILT) for entry in entries]
        bundles = [bundle for bundle, _ in opened]
        learned = bundles[1] if len(bundles) > 1 else None
        # 順番を待つ間に, 前の書き出しが同じ場所に書いていることがある
        if directory.exists():
            raise HTTPException(400, EXISTS.format(directory=directory))
        try:
            # フォルダは必ず理由が返る. 印を取るために, 中の画像などを全て
            # 読まない
            watched = [one for _, one in opened] + [
                Watched(path, data_mark(bundles[0], path), CHANGED)
                for path in files if not path.is_dir()
            ]
            result = written_sides(
                lambda: ml_inference.widen_evaluation(
                    bundles[0], files[0], files[1], directory, learned,
                    body.evaluation_options, body.options
                ), directory, watched
            )
        except Exception as error:
            raise write_error(
                error, directory, files,
                lacking_reason(error, bundles[-1], NO_COLUMNS)
            ) from error

    return result
