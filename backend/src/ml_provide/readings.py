"""
推論するファイルの読み方を見せ, 変えた読み方で読めるかを確認する API

設計は docs/DESIGN.md の「15. 段に分けた問題の推論」の「ファイルの読み方」
"""
from pathlib import Path
from typing import Any, Optional

import ml_eda
import ml_inference
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from ml_provide.chains import chain_problem, needed_columns, part_bundles
from ml_provide.reasons import read_input
from ml_provide.sentences import inner

router = APIRouter()

# ML-EDA の表に整える設定のうち, 画面で見せて変える設定
SHAPE_KEYS = ("header_row", "data_start", "columns", "names", "headers")

# 生の行を見せる行の数
SHAPE_LINES = 15

# 値の例を見せる数
SHAPE_SAMPLES = 3


class ReadingCheck(BaseModel):
    # 段の名前から推論パッケージの id
    bundles: dict[str, str] = Field(default_factory=dict)
    source: Optional[str] = Field(default=None, max_length=4096)
    # 学習のときの読み方に重ねる設定 (画面の「読み方を決める」で決めたとき.
    # 無ければ段ごとの学習のときの読み方のまま)
    options: Optional[dict[str, Any]] = None


def recorded_shape(bundle: ml_inference.Bundle) -> dict[str, Any]:
    """
    推論パッケージに記録した学習のときの読み方から, 表に整える設定だけを
    返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Returns
    ----------
    shape: dict[str, Any]
        header_row, data_start, columns, names, headers のうち記録にある
        もの (無ければ空)
    """
    source = (bundle.dataset.info.get("source") or {}) if bundle.dataset \
        else {}
    options = source.get("options") or {}
    shape = {key: options[key] for key in SHAPE_KEYS if key in options}

    return shape


def file_needs(
    chain: dict[str, Any], bundles: list[tuple[dict[str, Any],
                                               ml_inference.Bundle]]
) -> list[dict[str, Any]]:
    """
    推論するファイルに要る列を, 段の順に返す関数

    前の段からつなぐ列は, ファイルに無くてもよいので除く

    Parameters
    ----------
    chain: dict[str, Any]
        ML-Quest の chain_of
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]]
        段の順の (推論パッケージの登録, 推論パッケージ)

    Returns
    ----------
    needs: list[dict[str, Any]]
        列ごとの {"column": 列の名前, "parts": 使う段の名前の並び}
    """
    # 段の順に, つなぎでない入力の列
    order: dict[str, list[str]] = {}
    for link, (_, bundle) in zip(chain["parts"], bundles, strict=True):
        linked = {str(item["column"]) for item in link["inputs"]}
        for column in needed_columns(bundle) or []:
            if column in linked:
                continue
            order.setdefault(column, [])
            if link["id"] not in order[column]:
                order[column].append(str(link["id"]))
    needs = [{"column": column, "parts": parts}
             for column, parts in order.items()]

    return needs


def file_answers(
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]]
) -> list[str]:
    """
    推論には使わないが, 答え合わせに使う列を返す関数

    段ごとの正解の列と, 学習のときの読み方で正解の列を作る元の列 (気象庁の
    CSV の降水量から傘の要否を作るなど). 読み方で作る列 (傘の要否) は,
    ファイルに無くてよいので除く. 読み方の案でモデルが使わない列を
    外すときも, これらの列は残す (外すと答え合わせができなくなるため)

    Parameters
    ----------
    bundles: list[tuple[dict[str, Any], ml_inference.Bundle]]
        段の順の (推論パッケージの登録, 推論パッケージ)

    Returns
    ----------
    answers: list[str]
        段の順の列の名前 (重なりは 1 回)
    """
    answers: list[str] = []
    for _, bundle in bundles:
        source = (bundle.dataset.info.get("source") or {}) \
            if bundle.dataset else {}
        derive = (source.get("options") or {}).get("derive") or []
        specs = [derive] if isinstance(derive, dict) else derive
        specs = [spec for spec in specs if isinstance(spec, dict)] \
            if isinstance(specs, list) else []
        # 作る列はファイルに無くてよいので除き, 元の列を入れる
        made = {spec.get("name") for spec in specs}
        sources = [spec.get("column") for spec in specs]
        for name in [*bundle.targets, *sources]:
            if isinstance(name, str) and name not in made \
                    and name not in answers:
                answers.append(name)

    return answers


def file_shape(path: Path) -> Optional[dict[str, Any]]:
    """
    ML-EDA の suggest_shape で, 生の行と読み方の案を返す関数

    Parameters
    ----------
    path: Path
        推論するファイル

    Returns
    ----------
    shape: Optional[dict[str, Any]]
        rows, options, columns, needed (表として読めないファイルは None)
    """
    try:
        found = ml_eda.suggest_shape(
            path, lines=SHAPE_LINES, samples=SHAPE_SAMPLES
        )
    except Exception:
        # CSV でないファイル (parquet など) は案を出さない
        return None
    shape = {key: found.get(key)
             for key in ("rows", "options", "columns", "needed")}

    return shape


@router.post("/chains/{problem_id}/reading")
def chain_reading(
    request: Request, problem_id: str, body: ReadingCheck
) -> dict[str, Any]:
    """
    推論するファイルを段ごとの読み方で読めるかと, 読み方の案を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    problem_id: str
        問題の識別子
    body: ReadingCheck
        段ごとの推論パッケージの id, 推論するファイル, 重ねる設定

    Returns
    ----------
    reading: dict[str, Any]
        次のもの. recorded (1 段目の学習のときの表に整える設定), shape
        (生の行と読み方の案. 表として読めなければ None), needs (ファイル
        に要る列), answers (答え合わせに使う列), error (読めない理由. 読めれば None), columns (1 段目の
        読み方で読んだ列の名前), rows (読んだ行の数), missing (要る列の
        うち, 読んだ列に無いもの)

    Raises
    ----------
    HTTPException
        ファイルが無い場合と, 段の推論パッケージを選んでいない場合は 400
    """
    # 問題, 段ごとの推論パッケージ, ファイル
    _, chain = chain_problem(request, problem_id)
    if not body.source:
        raise HTTPException(400, "推論するファイルを選んでください。")
    source = Path(body.source).expanduser().resolve()
    if not source.is_file():
        raise HTTPException(400, f"{source} がありません。")
    bundles = part_bundles(request, chain, body.bundles)
    needs = file_needs(chain, bundles)

    # 段ごとの読み方で読み, 最初に読めなかった理由と, 要る列のうち無い列
    error: Optional[str] = None
    columns: list[str] = []
    rows = 0
    given: set[str] = set()
    lengths: set[int] = set()
    for link, (_, bundle) in zip(chain["parts"], bundles, strict=True):
        try:
            frame = read_input(bundle, source, body.options)
        except ValueError as failed:
            error = (f"「{link['id']}」の段の読み方で読めません: "
                     f"{inner(failed)}。")
            break
        if not columns:
            columns = [str(column) for column in frame.columns]
            rows = len(frame)
        lengths.add(len(frame))
        given.update(str(column) for column in frame.columns)
    # 段ごとの読み方で読んだ行の数が違えば, 推論 (predict_chain) と同じく
    # 止まるので, 読めないとする
    if error is None and len(lengths) > 1:
        error = (
            "段ごとの読み方でファイルを読むと行の数が違います。"
            "各段の推論パッケージの読み込みの設定を確認してください。"
        )
    missing = [] if error else [
        need["column"] for need in needs if need["column"] not in given
    ]
    reading = {
        "recorded": recorded_shape(bundles[0][1]),
        "shape": file_shape(source),
        "needs": needs,
        "answers": file_answers(bundles),
        "error": error,
        "columns": columns,
        "rows": rows,
        "missing": missing,
    }

    return reading
