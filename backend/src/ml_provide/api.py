import contextlib
import copy
import datetime
import json
import logging
import math
import os
import shutil
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any, Literal, Optional, Union

import ml_eda
import ml_inference
import ml_quest
import numpy as np
import pandas as pd
import yaml
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi import Path as FastPath
from fastapi.responses import FileResponse, Response, StreamingResponse
from ml_quest.verdict import LEVEL_BADGES
from pydantic import BaseModel, Field, StrictInt
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from ml_provide import finder
from ml_provide.aheads import (
    ahead_rule,
    ahead_tally,
    newest_basis,
    with_actual,
    with_lag,
)
from ml_provide.array_items import (
    cell_text,
    input_view,
    item_name,
    output_view,
    sound_view,
    without_errors,
)
from ml_provide.array_view import parse_slice
from ml_provide.asked_texts import (
    NO_COLUMNS,
    WRONG_FIRST,
    asked_source,
    joined_columns,
    missing_library,
    written_rows,
)
from ml_provide.briefs import (
    ahead_of,
    aligned_brief,
    chain_ahead,
    chain_verdict,
    decision_counts,
    safe_brief,
    uncompared_reason,
)
from ml_provide.bundle_kinds import readable_bundle
from ml_provide.cache import (
    describe,
    forget,
    open_bundle,
    read_bundle,
    remember_warnings,
)
from ml_provide.checks import (
    acting_positive,
    action_check,
    learned_count,
    result_check,
)
from ml_provide.chosen_rows import (
    acting_flags,
    score_column,
    title_column,
    title_text,
)
from ml_provide.class_words import (
    CLASS_WORDS,
    MIXED_WORDS,
    TRUTH_CODES,
    TRUTH_UNREAD,
    Unread,
    WordedBundle,
    answered,
    class_words,
    mixed_words,
    rebuilt_truth,
    refused_truth,
    rewrites_classes,
    same_words,
    spoken,
    worded,
)
from ml_provide.devices import on_best_device, writes_language
from ml_provide.fair_lock import FairLock
from ml_provide.formula_values import formula_values
from ml_provide.given_sides import given_pair, given_side, used_partner
from ml_provide.given_tables import given_table
from ml_provide.letter_codes import encoding_of
from ml_provide.licenses import bundle_licenses
from ml_provide.member_ids import (
    restore_current,
    restore_ids,
    split_compares,
)
from ml_provide.metric_table import metric_directions, metric_notes
from ml_provide.point_views import point_shape, point_view
from ml_provide.previews import PREVIEW_LIMIT, array_preview, dtype_problem
from ml_provide.problem_files import (
    linked_guard,
    linked_info,
    linked_problem,
    linked_scope,
    linked_terms,
    stored_id,
    uses_problem,
)
from ml_provide.procedures import missing_procedure, registered
from ml_provide.qini_tests import measured_interval
from ml_provide.reasons import (
    read_input,
    read_reason,
    row_reason,
    screen_hint,
    unknown_columns,
    without_reading_hint,
)
from ml_provide.result_names import (
    MAX_TITLE,
    chain_order,
    changes_between,
    clean_title,
    data_text,
    fill_experiments,
    fill_trained,
    same_target,
    target_text,
    title_suggestions,
    trained_of,
)
from ml_provide.result_verdicts import (
    evaluation_time,
    result_origin,
    result_verdict,
    with_bundle_decision,
    with_split_state,
)
from ml_provide.rivals import CURRENT_COLUMN, linked_rule, rival_spec
from ml_provide.samples import write_samples
from ml_provide.segments import segments_meta
from ml_provide.sentences import inner
from ml_provide.shades import picture_channels, picture_view, result_shade
from ml_provide.skips import skip_reasons, skipped_graphs
from ml_provide.sounds import (
    AUDIO_TYPES,
    cut_part,
    input_audio,
    joined_sound,
    one_channel,
    part_label,
    sound_gain,
    wave_preview,
)
from ml_provide.splits import (
    SPLIT_CHANGED,
    find_test_split,
    result_source,
    split_key,
    split_source,
    split_state,
)
from ml_provide.step_values import (
    array_files,
    csv_parts,
    step_info,
    step_view,
    with_steps,
)
from ml_provide.store import Store
from ml_provide.trained_rows import DOUBT_SPLIT, mark_trained_rows
from ml_provide.unexpected import is_unexpected, mark_user_code, message_of
from ml_provide.units import unit_hint
from ml_provide.value_units import (
    NEEDLESS_SCALE,
    UNIT_NOTES,
    bundle_unit,
    inferred_unit,
    is_array,
    needless_scale,
    with_value_unit,
)
from ml_provide.verdict_names import (
    REASON_HEADINGS,
    REASON_HEADS,
    VERDICT_NAMES,
)
from ml_provide.writings import NothingWritten, Writing, stop_writing
from ml_provide.written_texts import given_talks, written_meta

router = APIRouter()

# 推論を 1 つずつにする鍵 (大きなモデルでメモリを使い切らないように. 裏で書かせて
# いる間に, ほかの推論が先に進めるように, 待っている順に渡す)
PREDICT_LOCK = FairLock()

# 結果の書き換えを 1 つずつにする鍵
RESULT_LOCK = threading.Lock()

# 推論が書いている途中の結果のディレクトリ (判定のコピーを書き直さない)
WRITING: set[Path] = set()

# 見本を作って登録する処理を 1 つずつにする鍵
SAMPLES_LOCK = threading.Lock()

# Finder のダイアログを 1 つずつにする鍵
FINDER_LOCK = threading.Lock()

# Finder のダイアログを使えないときに画面に出す文
FINDER_UNAVAILABLE = ("Finder のダイアログはこの環境では使えません。"
                      "一覧かパスで選んでください。")


# 画面に書いた文として受け付ける上限
MAX_TEXTS = 10000

# 表として一度に返す行の上限
MAX_ROWS = 500

# 一度に比べる結果の数の上限 (画面の列が読める幅に収まるように)
MAX_COMPARE = 6

# 比べる結果の id を並べた文字の長さの上限
MAX_COMPARE_IDS = 1000

# 名前に使える長さ
MAX_NAME = 80
LOGGER = logging.getLogger(__name__)
# つなぐ問題の識別子の長さの上限 (他の API の project と同じ)
MAX_PROBLEM_ID = 200

# 雑音だけの推論パッケージで一度に作る件数の上限
# (始まりの雑音を全ての件の分を一度に作り, 件ごとに配列を書くため)
MAX_SAMPLES = 1000

# 雑音だけの推論パッケージで一度に作る値 (件数 × 1 件の形の大きさ) の上限
# (float32 で 400 MB. 始まりの雑音と出力を記憶に持つため)
MAX_SAMPLE_VALUES = 100_000_000

# 画面で作る推論パッケージの手順の回数の上限 (拡散の学習の時刻の数の既定と同じ.
# 回数ごとにモデルを件数分呼ぶので, 作るときの確認が長く止まらないように)
MAX_PROCEDURE_STEPS = 1000

# 雑音だけの推論パッケージを作るときの形のエラーに添える案内
NOISE_SHAPE_HINT = (
    "「1 件の形」の欄を見直してください。"
    "モデルの定義の手順の中身の入力の形 (先頭の件数の次元を除く) と合う形にします。"
)

# 雑音だけの推論パッケージを作るときに ML-Inference が確認で作る件数
CHECK_SAMPLES = 2

# ランキングの推論パッケージで, ユーザーごとに並べる件数の上限
MAX_RANK_K = 1000

# ランキングの推論パッケージで, 一度に書く表の行 (ユーザーの数 × 並べる件数) の上限
# (結果の表を 1 つの CSV に書き, 画面で読み直すため)
MAX_RANK_ROWS = 1_000_000

# ランキングの推論パッケージで読む前の反応と正解の反応の表の行の上限 (書く表の行の上限と
# 同じ. ユーザーごとの品物の集合を記憶に持つため)
MAX_REACTION_ROWS = MAX_RANK_ROWS

# ランキングの推論パッケージで読む表のファイルの拡張子と区切り
RANK_TABLES = {".csv": ",", ".tsv": "\t", ".parquet": None}

# 群分けの結果で, 群ごとの代表の行を一度に求める件数の上限 (群の数 × 件数の
# 行を 1 度に返すため)
MAX_REPRESENTATIVES = 20

# 推論の後に表を読み直して結論を出し直さない出力の形 (表の出力, 並べる,
# 群分け, 効果, 時間の区間, 音声, 数値の配列. infer の結論のまま残す)
KEPT_CONCLUSIONS = frozenset(
    {"table", "ranking", "cluster", "effect", "segments", "audio", "array"}
)

# 同じく出し直さない推論パッケージの種類 (異常の度合いと需要. 出力の形が列の出力と
# 同じ value と distribution なので, 種類で見分ける)
KEPT_KINDS = frozenset({"anomaly", "demand"})

# 異常の度合いの推論パッケージで, 回せる件数の上限に書ける最大の値
# (確認の待ち行列を 1 度に返す件数の最大)
MAX_CAPACITY = 1000

# 効果の推論パッケージで, 配る数の上限の上限 (JSON の整数を丸めずに渡せる大きさ)
MAX_BUDGET = 100_000

# 値段の推論パッケージで, 値段の候補の数の上限 (候補ごとに全ての行を予測し直すため)
MAX_CANDIDATES = 20

# ランキングの推論パッケージだけに渡せる欄を, ほかのパッケージに渡したときの文
RANK_ONLY = (
    "ユーザーの並び、並べる件数、前に反応したアイテムの表、"
    "正解の反応の表は渡せません。"
    "ランキングの推論パッケージだけで使えます。"
)

# 予測と判断の列 (予測誤差を分ける列にしない. 画面の結果の表の右に寄せる列
# と同じ)
OWN_COLUMNS = frozenset({
    "index", "status", "reason", "step", "prediction", "confidence",
    "decision", "action", "level", "expected_cost", "point_expected_cost",
    "gain_if_acted", "expected_gain", CURRENT_COLUMN,
})

# 測り直す入力の無い結果の文
REMEASURE_INPUT = (
    "測り直すには、目的変数の列がある入力のファイルの結果が必要です。"
    "書いた文の結果と何期も先の予測の結果は測り直せません。"
)

# 分割の結果に列の重要度と 1 行の理由を求めたときの文
SPLIT_UNEXPLAINED = (
    "元のデータセットの分割の結果は前処理の前の列が無いので、"
    "列の重要度と行ごとの理由を求めません。"
)

# 推論のエラーとして画面に返す例外
USER_ERRORS = (
    ValueError, FileNotFoundError, KeyError, TypeError, yaml.YAMLError
)


class FinderRequest(BaseModel):
    kind: Literal["file", "folder"]


class BundleRegister(BaseModel):
    path: str
    name: Optional[str] = None
    problem: Optional[str] = None


class BundleCreate(BaseModel):
    name: str = Field(min_length=1, max_length=MAX_NAME)
    spec: str
    dataset: Optional[str] = None
    weights: str
    inputs: Optional[dict[str, Any]] = None
    output: Optional[str] = None
    kind: Optional[str] = None
    # 数 1 つか, チャンネルの順の並び (数値の配列)
    target_scale: Union[dict[str, Union[float, list[float]]], str, None] = None
    conclusion: Optional[dict[str, Any]] = None
    copy_weights: bool = True
    role: Optional[str] = None
    form: Optional[str] = None
    output_options: Optional[dict[str, Any]] = None
    procedure: Optional[dict[str, Any]] = None
    items: Optional[dict[str, Any]] = None
    problem: Optional[str] = Field(default=None, max_length=MAX_NAME)


class PredictRequest(BaseModel):
    source: Optional[str] = None
    # 書いた文. 2 つ以上の列をつなぐ言語モデルでは, 件ごとの, 列の名前と文の辞書
    texts: Optional[list[Union[str, dict[str, str]]]] = None
    # 件数と種は整数だけ (真偽値, 文字, 小数を整数にしないため)
    count: Optional[StrictInt] = None
    seed: Optional[StrictInt] = None
    # 言語モデルに渡すファイルの, 先頭だけを推論する件の数 (無ければ全て)
    first: Optional[StrictInt] = None
    options: Optional[dict[str, Any]] = None
    rules: Optional[dict[str, Any]] = None
    forecast: bool = False
    decision: Optional[dict[str, Any]] = None
    # ランキングの推論パッケージのユーザー (書いた値), 件数, 前に反応した品物の表と正解の
    # 反応の表のファイル
    users: Optional[list[str]] = None
    # 件数は整数だけ (型のエラーも 422 でなく理由付きの 400 で断るので, 受け
    # 取りでは型を決めない)
    k: Any = None
    seen: Optional[str] = None
    truth: Optional[str] = None
    # 推論パッケージの元のデータセットの分割の名前 (場所はサーバがパッケージの実験から
    # 見つけ直す)
    split: Optional[str] = Field(default=None, max_length=MAX_NAME)


class ConcludeRequest(BaseModel):
    rules: dict[str, Any] = Field(default_factory=dict)


class DecideRequest(BaseModel):
    decision: Optional[dict[str, Any]] = None


class TitleRequest(BaseModel):
    # 長さは整えた後の名前で見る (続いた空白を数えないため. 送る文字の
    # 上限は大きな本文を受け付けないため)
    title: str = Field(default="", max_length=1000)


class RemeasureRequest(BaseModel):
    write: bool = False
    horizon: Optional[int] = None
    time: Optional[str] = None
    groups: Optional[str] = None


def get_store(request: Request) -> Store:
    """
    アプリの保存場所を返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    store: Store
        保存場所
    """
    store: Store = request.app.state.store

    return store


def user_error(error: Exception) -> HTTPException:
    """
    推論や推論パッケージのエラーを, 画面に出す 400 の例外にする関数

    Parameters
    ----------
    error: Exception
        起きた例外

    Returns
    ----------
    exception: HTTPException
        400 の例外 (文は元のエラーメッセージ)
    """
    # SpecError などのエラーメッセージをそのまま (登録されていない部品は起動の
    # 設定の案内付き)
    message = unit_hint(error) or str(error) or type(error).__name__
    exception = HTTPException(400, message)

    return exception


def user_code_error(error: Exception) -> HTTPException:
    """
    推論パッケージのモデルと手順 (ユーザーのコード) を動かす所で起きた例外を,
    画面に出す 400 の例外にする関数

    ユーザーが自分のコードを直せるように, 想定外の例外でも固定の文に替えず,
    種類と文を出す

    Parameters
    ----------
    error: Exception
        起きた例外

    Returns
    ----------
    exception: HTTPException
        目印を付けた 400 の例外
    """
    exception = mark_user_code(user_error(error))
    if is_unexpected(error) and unit_hint(error) is None:
        exception.detail = f"{type(error).__name__}: {error}"

    return exception


def join_hints(*hints: Optional[str]) -> Optional[str]:
    """
    起動の設定の案内をつなぐ関数

    Parameters
    ----------
    *hints: Optional[str]
        案内 (無いものは None)

    Returns
    ----------
    message: Optional[str]
        つないだ案内 (全て無ければ None)
    """
    # 部品と手順の案内を 1 つの文に
    parts = [hint for hint in hints if hint]
    message = " / ".join(parts) if parts else None

    return message


def bundle_error(path: str, error: Exception) -> HTTPException:
    """
    推論パッケージを読めないエラーを, 登録簿に無い手順の案内を添えて 400 にする関数

    Parameters
    ----------
    path: str
        推論パッケージのディレクトリ
    error: Exception
        起きた例外

    Returns
    ----------
    exception: HTTPException
        400 の例外
    """
    # 自作の部品と手順は起動の設定での登録 (推論パッケージのコードは読まない. 両方
    # 無ければ両方の案内)
    message = join_hints(unit_hint(error), missing_procedure(path))
    if message is None:
        exception = user_code_error(error)
        return exception
    exception = mark_user_code(HTTPException(400, message))

    return exception


def find_bundle(request: Request, bundle_id: str) -> dict[str, Any]:
    """
    登録した推論パッケージを探す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id

    Returns
    ----------
    entry: dict[str, Any]
        登録

    Raises
    ----------
    HTTPException
        無い場合は 404
    """
    entry = get_store(request).find(bundle_id)
    if entry is None:
        raise HTTPException(404, f"推論パッケージ {bundle_id} が見つかりません。")

    return entry


# 写真 1 枚を受け付ける推論パッケージの種類 (学習した画像のパッケージと, 学習済みのモデル)
PHOTO_KINDS = ("image", "ready")


def accepts_photo(description: dict[str, Any]) -> bool:
    """
    推論パッケージが写真 1 枚を受け付けるか (画像の分類のパッケージか) を返す関数

    Parameters
    ----------
    description: dict[str, Any]
        推論パッケージの説明 (ML-Inference の describe_bundle)

    Returns
    ----------
    accepted: bool
        画像か学習済みのモデルの推論パッケージで, タスクが分類の列の出力か (学習済みの
        埋め込みのような列の出力でない推論パッケージと, 画像の領域の分割のような
        ファイルの組の推論パッケージは受け付けない)
    """
    accepted = (
        description.get("kind") in PHOTO_KINDS
        and description.get("task") == "classification"
        and description.get("column_output") is True
    )

    return accepted


def bundle_view(entry: dict[str, Any]) -> dict[str, Any]:
    """
    登録に推論パッケージの説明を足して返す関数

    Parameters
    ----------
    entry: dict[str, Any]
        登録

    Returns
    ----------
    view: dict[str, Any]
        登録, ok, error, 説明 (読めない場合は None), uses_problem (問題
        の設定の欄を出すか), accepts_photo (写真 1 枚を受け付けるか.
        読めない推論パッケージは偽), value_unit (数値の配列の予測の値の
        単位. 配列でなければ None), unit_note (予測を元の単位の値と言えない
        ときの注意と直し方. 他は None), missing_library (推論に要るのに入って
        いないライブラリの名前. 無ければ None)
    """
    # 消えた推論パッケージや壊れたパッケージは理由付き
    view: dict[str, Any] = {
        **entry, "ok": True, "error": None, "model_loaded": False,
        "uses_problem": True, "accepts_photo": False, "value_unit": None,
        "unit_note": None, "missing_library": None,
    }
    try:
        description, loaded = describe(str(entry["path"]))
        kind = description.get("kind")
        view.update(
            description=description, model_loaded=loaded,
            uses_problem=uses_problem(
                kind if isinstance(kind, str) else None
            ),
            accepts_photo=accepts_photo(description),
            missing_library=missing_library(description),
            # (他の出力では, 推論パッケージの説明を読み直さない)
            value_unit=(
                bundle_unit(entry) if is_array(description) else None
            ),
        )
        view["unit_note"] = UNIT_NOTES.get(str(view["value_unit"]))
    except Exception as error:
        message = join_hints(
            unit_hint(error), missing_procedure(str(entry["path"]))
        ) or str(error)
        view.update(ok=False, error=message, description=None)

    return view


@router.get("/info")
def get_info(request: Request) -> dict[str, Any]:
    """
    ML-Inference のバージョンと結論の決め方の項目を返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    info: dict[str, Any]
        version, rule_keys, result_version (読める結果の形のバージョンまで),
        procedures (繰り返しの手順の登録簿), procedure_modules (起動の
        設定で読んだ手順のモジュール), unit_modules (起動の設定で読んだ
        部品のモジュールと登録した部品の名前), max_samples (雑音だけの
        推論パッケージで一度に作る件数の上限), max_procedure_steps (画面で作るパッケージの
        手順の回数の上限), home (動かしているユーザーのホームの実パス)
    """
    info = {
        "version": ml_inference.__version__,
        "rule_keys": list(ml_inference.RULE_KEYS),
        "result_version": ml_inference.RESULT_FORMAT_VERSION,
        "procedures": registered(),
        "procedure_modules": list(
            getattr(request.app.state, "procedure_modules", [])
        ),
        "unit_modules": list(
            getattr(request.app.state, "unit_modules", [])
        ),
        "max_samples": MAX_SAMPLES,
        "max_procedure_steps": MAX_PROCEDURE_STEPS,
        # このアプリを動かしているユーザーのホームの実パス (画面が場所を ~ から書くため. 記録や表示の
        # 場所は expanduser().resolve() なので, リンクを通るホームでも合うように解決する)
        "home": str(Path.home().resolve()),
    }

    return info


@router.get("/names")
def get_names() -> dict[str, dict[str, Any]]:
    """
    画面に出す名前の表を返す関数

    名前は値を決めているライブラリが持つ (タスク, 指標, 役割, 学習の評価の
    判定, 意思決定の欄と型, 効果の見積もりと群の安定性の設定, 学習の評価の名前と
    列の名前は ML-Quest, データの種類, 項目の種類, 正解の出どころ, 安全上の
    制約の結果, 読み込みの設定, 前処理の引数は ML-EDA, 推論
    パッケージの出力の形と分割と種類, 異常の度合いの決め方, 方策の外れたときの
    動き, 群の割り当ての表は ML-Inference, この結果の判定はこのアプリの
    verdict_names). 画面は名前の表を持たず, ここから読む

    Parameters
    ----------
    None

    Returns
    ----------
    names: dict[str, dict[str, Any]]
        tasks (タスク), metrics (指標), kinds (データの種類), entries (項目の
        種類), roles (役割), forms (出力の形), origins (正解の出どころ),
        guards (安全上の制約の結果), splits (分割), bundle_kinds (推論
        パッケージの種類のうち, データの種類にもタスクにも無いもの), scores
        (異常の度合いの決め方), verdicts (この結果の判定のラベル),
        verdict_heads (理由の文の頭の判定の言葉), reason_headings (理由の
        箇条書きの見出し. この 3 つのキーは判定の色 level), level_badges (学習の評価の判定のバッジ),
        decision_fields (意思決定の欄), decision_options (意思決定の欄の
        選んで書く値), decision_types (意思決定の型), learners (効果の
        決め方), outcomes (効果の見積もりの結果の種類), effect_units (効果の単位), stabilities (群の安定性の
        数え方), fallbacks (方策の外れたときの動き), cluster_columns (群の
        割り当ての表の列), cluster_statuses (群の割り当ての表の状態),
        evaluation_titles (学習の評価の種類), options (読み込みの設定),
        params (前処理の引数) ごとの,
        キーから名前への辞書. metric_better (指標の向き) は, 指標から
        higher か lower への辞書. metric_notes (指標の意味の文) は, 指標
        から意味の文への辞書. decision_type_fields (意思決定の型ごとに名前の
        変わる欄), evaluation_columns (学習の評価の種類ごとの列),
        column_prefixes (名前がデータで決まる列の, 名前の始まり) だけは,
        型か種類から, 欄か列と名前の辞書への辞書. column_prefixes の名前の
        {name} には, 始まりの後ろの名前を入れる
    """
    names = {
        "tasks": dict(ml_quest.TASK_NAMES),
        "metrics": dict(ml_quest.METRIC_NAMES),
        "kinds": dict(ml_eda.KIND_NAMES),
        "entries": dict(ml_eda.ENTRY_KIND_NAMES),
        "roles": dict(ml_quest.ROLE_NAMES),
        "forms": dict(ml_inference.FORM_NAMES),
        "splits": dict(ml_inference.SPLIT_NAMES),
        "bundle_kinds": dict(ml_inference.BUNDLE_KIND_NAMES),
        "guards": dict(ml_eda.GUARD_NAMES),
        "origins": dict(ml_eda.ORIGIN_NAMES),
        "scores": dict(ml_inference.SCORE_NAMES),
        "verdicts": dict(VERDICT_NAMES),
        "verdict_heads": dict(REASON_HEADS),
        "reason_headings": dict(REASON_HEADINGS),
        "level_badges": dict(LEVEL_BADGES),
        "decision_fields": dict(ml_quest.DECISION_FIELD_NAMES),
        "decision_type_fields": {
            kind: dict(fields)
            for kind, fields in ml_quest.DECISION_TYPE_FIELD_NAMES.items()
        },
        "decision_options": dict(ml_quest.DECISION_OPTION_NAMES),
        "decision_types": dict(ml_quest.DECISION_TYPE_NAMES),
        "learners": dict(ml_quest.UPLIFT_LEARNER_NAMES),
        "outcomes": dict(ml_quest.UPLIFT_OUTCOME_NAMES),
        "effect_units": dict(ml_quest.EFFECT_UNIT_NAMES),
        "stabilities": dict(ml_quest.GROUP_STABILITY_NAMES),
        "fallbacks": dict(ml_inference.FALLBACK_NAMES),
        "cluster_columns": dict(ml_inference.CLUSTER_COLUMN_NAMES),
        "cluster_statuses": dict(ml_inference.CLUSTER_STATUS_NAMES),
        "evaluation_titles": dict(ml_quest.EVALUATION_TITLES),
        "evaluation_columns": {
            kind: dict(columns)
            for kind, columns in ml_quest.EVALUATION_COLUMN_NAMES.items()
        },
        "column_prefixes": {
            kind: dict(heads)
            for kind, heads in ml_quest.COLUMN_PREFIX_NAMES.items()
        },
        "options": dict(ml_eda.OPTION_NAMES),
        "params": dict(ml_eda.PARAM_NAMES),
        "metric_better": metric_directions(),
        "metric_notes": dict(metric_notes()),
    }

    return names


@router.get("/browse")
def browse(path: str = "~") -> dict[str, Any]:
    """
    ディレクトリの中身を返す関数 (ファイルとディレクトリを選ぶため)

    Parameters
    ----------
    path: str = "~"
        ディレクトリ (~ から書ける)

    Returns
    ----------
    listing: dict[str, Any]
        path, parent, home, entries (名前, 場所, ディレクトリか, 大きさ),
        truncated

    Raises
    ----------
    HTTPException
        無い場合とディレクトリでない場合は 404
    """
    # 隠しファイルを除いて, ディレクトリを先に名前の順で並べる
    target = Path(path).expanduser().resolve()
    if not target.exists():
        raise HTTPException(404, f"フォルダ {target} が見つかりません。")
    if not target.is_dir():
        raise HTTPException(404, f"{target} はフォルダではありません。")
    try:
        children = sorted(
            target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower())
        )
    except PermissionError as error:
        raise HTTPException(403, "読む権限がありません。") from error
    visible = [c for c in children if not c.name.startswith(".")]
    entries = []
    for child in visible[:1000]:
        try:
            size = child.stat().st_size if child.is_file() else None
        except OSError:
            continue
        entries.append({
            "name": child.name, "path": str(child),
            "is_dir": child.is_dir(), "size": size,
            "bundle": child.is_dir() and (child / "inference.yaml").is_file(),
        })
    listing = {
        "path": str(target),
        "parent": str(target.parent) if target.parent != target else None,
        "home": str(Path.home()),
        "entries": entries,
        "truncated": len(visible) > 1000,
    }

    return listing


def local_screen(request: Request) -> bool:
    """
    要求が手元の画面 (127.0.0.1 か ::1) から来たかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    local: bool
        手元から来ていれば True
    """
    # 接続の相手のアドレス (中継のヘッダーは見ない)
    local = request.client is not None and finder.is_local(
        request.client.host)

    return local


@router.get("/finder")
def finder_info(request: Request) -> dict[str, Any]:
    """
    Finder のダイアログを使えるかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    info: dict[str, Any]
        available (macOS で osascript があり, 手元の画面からの要求なら
        True)
    """
    # 画面は使えるときだけボタンを出す
    info = {"available": finder.available() and local_screen(request)}

    return info


@router.post("/finder")
def finder_choose(request: Request, body: FinderRequest) -> dict[str, Any]:
    """
    Finder のダイアログを開き, 選ばれた場所を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: FinderRequest
        選ぶ種類 (file か folder)

    Returns
    ----------
    result: dict[str, Any]
        path (選ばれた場所. 選ばずに閉じたか止めたら None)

    Raises
    ----------
    HTTPException
        使えない場合と手元の画面からでない場合は 501, 別のダイアログが開いて
        いれば 409, 時間内に選ばれなければ 504, 開けなければ 400
    """
    # ダイアログは 1 つずつ (待たずに断る)
    if not finder.available() or not local_screen(request):
        raise HTTPException(501, FINDER_UNAVAILABLE)
    if not FINDER_LOCK.acquire(blocking=False):
        raise HTTPException(409, ("Finder のダイアログがもう開いています。先に"
                                  "そちらで選ぶか閉じてください。"))
    try:
        path = finder.choose(body.kind)
    except finder.FinderTimeout as error:
        raise HTTPException(
            504, "時間内に選ばれなかったので、Finder のダイアログを閉じました。"
        ) from error
    except OSError as error:
        LOGGER.warning("Finder のダイアログを開けません", exc_info=error)
        raise HTTPException(400, finder.FAILED) from error
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    finally:
        FINDER_LOCK.release()
    result = {"path": path}

    return result


@router.delete("/finder")
def finder_stop(request: Request) -> dict[str, Any]:
    """
    開いている Finder のダイアログを閉じる関数 (待っている POST は path が
    None)

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    result: dict[str, Any]
        stopped (閉じたダイアログがあれば True)

    Raises
    ----------
    HTTPException
        手元の画面からでない場合は 501
    """
    # 手元の画面からでなければ断る. 開いていなければ何もしない
    if not local_screen(request):
        raise HTTPException(501, FINDER_UNAVAILABLE)
    result = {"stopped": finder.stop()}

    return result


@router.get("/bundles")
def list_bundles(request: Request) -> list[dict[str, Any]]:
    """
    登録した推論パッケージの一覧を返す関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    bundles: list[dict[str, Any]]
        登録と説明 (新しい順). problem_id はつないだ問題が保存場所の
        <識別子>/problem.yaml なら識別子, problem_ids は出どころ (登録の
        場所, コピー元, 作った重みの実験) を出力先に持つプロジェクトを記録した問題の設定の
        識別子 (ML-Studio で選んだ問題で絞るため)
    """
    # experiments はこの api を読むので, 関数の中で読む
    from ml_provide.experiments import known_projects, origin_ids
    entries = get_store(request).read()
    problems_dir = request.app.state.problems_dir
    projects = known_projects(problems_dir)
    bundles = [
        {**bundle_view(entry),
         "problem_id": stored_id(entry.get("problem"), problems_dir),
         "problem_ids": origin_ids(entry, projects)}
        for entry in reversed(entries)
    ]

    return bundles


def problem_extra(
    request: Request, origin: dict[str, str], problem: Optional[str]
) -> tuple[dict[str, str], Optional[str]]:
    """
    登録する推論パッケージに ML-Studio で選んだ問題をつなぐ登録の項目と, 理由の文を
    返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    origin: dict[str, str]
        推論パッケージの場所 (`path`) と出どころ (`made_from` など. 登録の項目と
        同じ形)
    problem: Optional[str]
        つなぐ問題の識別子 (省くか空ならつながない)

    Returns
    ----------
    linked: tuple[dict[str, str], Optional[str]]
        登録に足す項目 (つなげなければ空) と, つなげなかった理由
        (つないだか, 識別子が無ければ None). 登録と同じ書き込みでつなぐ
        ので, つなぎに失敗しても登録は残る
    """
    # problems はこの api を読むので, 関数の中で読む
    extra: dict[str, str] = {}
    note: Optional[str] = None
    if problem and len(problem) > MAX_PROBLEM_ID:
        # 長すぎる識別子も 422 にせず, つながずに登録して理由を返す
        note = f"問題の識別子が長すぎます ({MAX_PROBLEM_ID} 文字まで)。"
    elif problem:
        from ml_provide.experiments import known_projects, origin_ids
        from ml_provide.problems import project_link
        extra, note = project_link(
            Path(origin["path"]), problem, request.app.state.problems_dir,
            origin
        )
        # つながず, 出どころもその問題の実験でなければ, 絞った一覧に出ない
        # (保存場所を読めなくても登録は残し, 添える文だけを省く)
        try:
            projects = known_projects(request.app.state.problems_dir)
            listed = problem in origin_ids({**origin, **extra}, projects)
        except Exception as error:
            LOGGER.warning("問題の保存先を読めません: %s", type(error).__name__)
            listed = True
        if note is not None and not listed:
            # 理由の末尾の句点は 1 つにする
            note = (
                f"{note.rstrip('.。 ')}。出どころもこの問題の実験でないので、"
                "この問題で絞った推論パッケージの一覧には出ません。"
                "「全ての推論パッケージを出す」で出ます。"
            )

    return extra, note


@router.post("/bundles", status_code=201)
def register_bundle(
    request: Request, body: BundleRegister
) -> dict[str, Any]:
    """
    場所を指定して推論パッケージを登録する関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: BundleRegister
        推論パッケージのディレクトリと名前と, つなぐ問題の識別子 (problem. ML-Studio で
        選んだ問題の実験から登録するとき)

    Returns
    ----------
    view: dict[str, Any]
        登録と説明 (問題の識別子を渡したときは `problem_note` も)

    Raises
    ----------
    HTTPException
        読めない推論パッケージと, 既に登録した場所は 400
    """
    # 読めることを確かめてから登録
    path = Path(body.path).expanduser().resolve()
    try:
        bundle = read_bundle(str(path))
    except (OSError, *USER_ERRORS) as error:
        raise bundle_error(str(path), error) from error
    name = (body.name or str(bundle.info.get("name") or path.name))[:MAX_NAME]
    extra, note = problem_extra(
        request, {"path": str(path)}, body.problem
    )
    try:
        entry = get_store(request).add(path, name, managed=False, extra=extra)
    except ValueError as error:
        raise user_error(error) from error
    view = bundle_view(entry)
    if body.problem:
        view["problem_note"] = note

    return view


@router.post("/bundles/create", status_code=201)
def create_bundle(request: Request, body: BundleCreate) -> dict[str, Any]:
    """
    モデルの定義, データセット, 実験から保存場所に推論パッケージを作って登録する関数

    Parameters
    ----------
    request: Request
        リクエスト
    body: BundleCreate
        名前, 定義, データセット (省くか空なら雑音だけの推論パッケージ), 重みか実験,
        つなぎ方, 結論の既定値, バージョン 2 のデータセットの 1 件の扱い
        (items), つなぐ問題の識別子 (problem. ML-Studio で選んだ問題)

    Returns
    ----------
    view: dict[str, Any]
        登録と説明

    Raises
    ----------
    HTTPException
        推論パッケージを作れない場合は 400 (理由付き)
    """
    # 見本を推論できることまで ML-Inference が確かめる
    # (データセットを省くと雑音だけの推論パッケージ. 要る欄は ML-Inference が確かめる)
    # 雑音だけの推論パッケージは作るときの確認で 2 件を作るので, 推論と同じ上限を
    # 先に当てる (データセットのある推論パッケージの確認の件数は ML-Inference 次第)
    dataset = (body.dataset or "").strip()
    shape = (body.output_options or {}).get("shape")
    if not dataset and isinstance(shape, list) and shape and all(
        isinstance(v, int) and not isinstance(v, bool) and v > 0
        for v in shape
    ) and sample_limit(shape) < CHECK_SAMPLES:
        raise HTTPException(
            400, f"1 件の形 {shape} が大きすぎます (確認で作る "
            f"{CHECK_SAMPLES} 件が値の数の上限 {MAX_SAMPLE_VALUES:,} を"
            "超えます)。"
        )
    # 手順の回数の上限 (作るときの確認と推論が長く止まらないように)
    steps = (body.procedure or {}).get("steps")
    if isinstance(steps, int) and steps > MAX_PROCEDURE_STEPS:
        raise HTTPException(
            400, f"手順の回数は {MAX_PROCEDURE_STEPS:,} 回までです。"
        )
    # (数値の配列だけ. 標準化せずに学習したモデルの予測を戻すと, 元の単位と
    # 違う値になる)
    if needless_scale(body.form, body.target_scale, body.weights):
        raise HTTPException(400, NEEDLESS_SCALE)
    store = get_store(request)
    bundle_id, place = store.new_bundle_dir()
    try:
        ml_inference.make_bundle(
            place, Path(body.spec).expanduser(),
            Path(dataset).expanduser() if dataset else None,
            Path(body.weights).expanduser(),
            inputs=body.inputs, output=body.output or None,
            kind=body.kind or None, target_scale=body.target_scale,
            conclusion=body.conclusion, name=body.name,
            copy_weights=body.copy_weights, role=body.role or None,
            form=body.form or None, output_options=body.output_options,
            procedure=body.procedure, items=body.items
        )
    except Exception as error:
        exception = user_code_error(error)
        # 雑音だけの推論パッケージの 1 件の形のエラー (output.shape のエラーと, モデルの
        # 入力と形が合わない実行時のエラー) は, 画面の 1 件の形の欄へ案内
        # (重みが定義と合わないエラー (state_dict) は形の欄では直らないので
        # 除く)
        detail = str(exception.detail)
        shaped = "output.shape" in detail or (
            (isinstance(error, RuntimeError) or "RuntimeError" in detail)
            and "state_dict" not in detail
        )
        if not dataset and shaped:
            exception.detail = f"{exception.detail} ({NOISE_SHAPE_HINT})"
        raise exception from error
    # 重みの出どころ (学習の実験) を残す (ML-Studio で選んだ問題の一覧の絞りで,
    # その問題の実験から作った推論パッケージを出どころで合わせるため)
    # ML-Studio で選んだ問題のつなぎは登録と同じ書き込みで足す (つなぎに
    # 失敗しても登録は残り, 理由を返す)
    made = {"made_from": str(Path(body.weights).expanduser().resolve())}
    extra, note = problem_extra(
        request, {"path": str(place.resolve()), **made}, body.problem
    )
    entry = store.add(
        place, body.name, managed=True, bundle_id=bundle_id,
        extra={**made, **extra}
    )
    view = bundle_view(entry)
    if body.problem:
        view["problem_note"] = note

    return view


@router.get("/bundles/{bundle_id}/test-split")
def get_test_split(request: Request, bundle_id: str) -> dict[str, Any]:
    """
    学習の結果 (実験) から登録した推論パッケージの, 元のデータセットのテスト用の
    分割を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id

    Returns
    ----------
    found: dict[str, Any]
        split (選べる分割の名前. 無ければ None), dataset, rows, state (データ
        セットが学習のときのままか), experiment, reason (選べない理由)
    """
    # 推論パッケージから実験, config の data.dataset, dataset.yaml の順
    found = find_test_split(find_bundle(request, bundle_id))

    return found


@router.post("/samples")
def add_samples(request: Request) -> list[dict[str, Any]]:
    """
    操作を試すための見本の推論パッケージを, その場で学習して作り登録する関数

    Parameters
    ----------
    request: Request
        リクエスト

    Returns
    ----------
    bundles: list[dict[str, Any]]
        登録した見本 (登録済みの見本は登録し直さない)

    Raises
    ----------
    HTTPException
        見本を作れない場合は 500
    """
    # 2 つの要求が同時に来ても 2 重に登録しないように, 全体を 1 つずつ
    store = get_store(request)
    with SAMPLES_LOCK:
        try:
            samples = write_samples(store.home / "samples")
        except Exception as error:
            raise HTTPException(500, message_of(
                error, "見本の作成に失敗しました",
                f"見本を作れませんでした: {inner(error)}。"
            )) from error
        # 同じ場所か同じ名前の見本の登録は, 登録し直さない (保存場所を移した
        # 場合も重ねない)
        entries = store.read()
        registered = {item.get("path") for item in entries} | {
            item.get("name") for item in entries if item.get("sample_input")
        }
        bundles = []
        # 一覧は新しいものが先なので, 最初の見本が先頭に来るように後ろから
        # の登録
        for name, (place, fresh, past) in reversed(samples.items()):
            if str(place.resolve()) in registered or name in registered:
                continue
            # 過去のデータは列の見本だけ
            extra = {"sample_input": str(fresh.resolve())}
            if past is not None:
                extra["sample_past"] = str(past.resolve())
            try:
                entry = store.add(place, name, managed=False, extra=extra)
            except ValueError:
                continue
            bundles.append(bundle_view(entry))

    return bundles


@router.get("/bundles/{bundle_id}")
def get_bundle(request: Request, bundle_id: str) -> dict[str, Any]:
    """
    推論パッケージの登録と説明を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id

    Returns
    ----------
    view: dict[str, Any]
        登録と説明と, 同じ学習から値ごとに作った推論パッケージの一覧
        (formula_values. 値ごとに作ったものでなければ空), 表だけを渡せばよいとき
        の渡す表の説明 (given_table. 他は None), 組で学習しても片方だけを渡せば
        よいときの, 渡す側と要らない側 (given_side. 他は None), 組のどちらも渡す
        ときの, 渡す側と置き方 (given_pair. 他は None)
    """
    entry = find_bundle(request, bundle_id)
    view = bundle_view(entry)
    view.update(
        formula_values=formula_values(entry, get_store(request).read()),
        given_table=given_table(entry, view["description"]),
        given_side=given_side(entry, view["description"]),
        given_pair=given_pair(entry, view["description"]),
    )

    return view


@router.post("/bundles/{bundle_id}/restore-uncertainty")
def restore_uncertainty(request: Request, bundle_id: str) -> dict[str, Any]:
    """
    測り直した推論パッケージの予測誤差を, パッケージを作ったときの記録に戻す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id

    Returns
    ----------
    view: dict[str, Any]
        戻した後の登録と説明

    Raises
    ----------
    HTTPException
        戻せる記録が無い場合と, 書けない場合は 400
    """
    # 推論と同じ鍵の中での保存 (測り直しと重ならないように). 学習の
    # 実験の中の推論パッケージは, 保存と同じく保存場所にコピーした方への保存
    find_bundle(request, bundle_id)
    store = get_store(request)
    with PREDICT_LOCK:
        entry = find_bundle(request, bundle_id)
        copied = None
        target = Path(entry["path"])
        try:
            if in_experiment(target):
                copied = copy_into_store(store, entry)
                target = copied
            ml_inference.restore_uncertainty(str(target))
            if copied is not None:
                entry = store.relocate(entry["id"], copied)
        except (OSError, KeyError, *USER_ERRORS) as error:
            if copied is not None:
                shutil.rmtree(copied, ignore_errors=True)
            raise user_error(error) from error
    view = bundle_view(entry)

    return view


@router.delete("/bundles/{bundle_id}", status_code=204)
def delete_bundle(request: Request, bundle_id: str) -> Response:
    """
    推論パッケージの登録を消す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id

    Returns
    ----------
    response: Response
        204

    Raises
    ----------
    HTTPException
        無い場合は 404
    """
    entry = get_store(request).find(bundle_id)
    if not get_store(request).remove(bundle_id):
        raise HTTPException(404, f"推論パッケージ {bundle_id} が見つかりません。")
    # (裏で書かせていれば, 書けた分を結果に残して止める)
    stop_writing(get_store(request).home, bundle_id)
    # キャッシュした推論パッケージ (組み立てたモデル, 説明, 警告) の手放し
    forget(str((entry or {}).get("path")))
    response = Response(status_code=204)

    return response


def text_frame(
    bundle: ml_inference.Bundle, texts: list[Union[str, dict[str, str]]]
) -> pd.DataFrame:
    """
    画面に書いた文を, 文の列を持つ表にする関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    texts: list[Union[str, dict[str, str]]]
        文の並び (空の行は除く). 2 つ以上の列をつなぐ言語モデルでは, 件ごとの,
        列の名前と文の辞書

    Returns
    ----------
    frame: pd.DataFrame
        文の列だけの表

    Raises
    ----------
    HTTPException
        文の推論パッケージでない場合, 文の書き方がモデルの読む列と合わない場
        合, 文が無い場合と多すぎる場合は 400
    """
    # 文の推論パッケージだけ
    column = bundle.dataset.info.get("text_column")
    if bundle.kind != "text" or not column:
        raise HTTPException(400, "文を書いて推論できるのは文の推論パッケージだけです。")
    written = writes_language(bundle)
    joined = joined_columns(bundle) if written else []
    if joined:
        try:
            rows = written_rows(joined, texts)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
    else:
        # 言語モデルは, 前後の空白も読むので, 除くと違う返事になる
        plain = [text for text in texts if isinstance(text, str)]
        if len(plain) < len(texts):
            raise HTTPException(400, NO_COLUMNS)
        rows = [{column: text if written else text.strip()}
                for text in plain if text.strip()]
    if not rows:
        raise HTTPException(400, "文がありません。")
    if len(rows) > MAX_TEXTS:
        raise HTTPException(400, f"文は {MAX_TEXTS} 件までです。")
    frame: pd.DataFrame = pd.DataFrame(rows)

    return frame


def sample_limit(shape: list[int]) -> int:
    """
    1 件の形から, 一度に作れる件数の上限を求める関数

    Parameters
    ----------
    shape: list[int]
        1 件の形 (空なら 1 つの値)

    Returns
    ----------
    most: int
        件数の上限 (MAX_SAMPLES と, 値の数の上限に収まる件数の小さい方)

    Raises
    ----------
    HTTPException
        1 件だけで値の数の上限を超える場合は 400
    """
    # 大きな形でもあふれない Python の整数で数える
    size = math.prod(shape) if shape else 1
    if size > MAX_SAMPLE_VALUES:
        raise HTTPException(
            400, f"1 件の形 {shape} が大きすぎます (1 件の値の数 {size:,} "
            f"が上限の {MAX_SAMPLE_VALUES:,} を超えます)。"
        )
    most = min(MAX_SAMPLES, MAX_SAMPLE_VALUES // size)

    return most


def noise_source(
    bundle: ml_inference.Bundle, body: PredictRequest
) -> dict[str, int]:
    """
    雑音だけの推論パッケージに渡す件数と種を確かめる関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    body: PredictRequest
        件数と種 (種は省くと推論パッケージの手順の種)

    Returns
    ----------
    source: dict[str, int]
        ML-Inference の predict に渡す件数と種の辞書

    Raises
    ----------
    HTTPException
        雑音だけの推論パッケージでない場合, ファイルか文も渡した場合, 件数が無い
        場合と上限を超える場合は 400
    """
    # 件数と種は雑音だけの推論パッケージだけ (データの代わりに受け取るもの)
    if not bundle.from_noise:
        raise HTTPException(
            400, "件数と種で推論できるのはデータセットが無い"
            "ノイズだけの推論パッケージだけです。"
        )
    if body.source or body.texts is not None:
        raise HTTPException(
            400, "ノイズだけの推論パッケージはファイルや文を読みません。"
            "件数と種を指定してください。"
        )
    if body.count is None:
        raise HTTPException(400, "作る件数を指定してください。")

    # 件数の上限 (始まりの雑音を全ての件の分を一度に作るため)
    output = bundle.output_info
    shape = [int(v) for v in (
        output.get("shape") or output.get("target_shape") or []
    )]
    most = sample_limit(shape)
    if body.count > most:
        raise HTTPException(
            400, f"1 件の形 {shape} では、記憶に収まるように件数は "
            f"{most} 件までです。"
        )
    source = {"count": body.count}
    if body.seed is not None:
        source["seed"] = body.seed

    return source


def rank_table(
    text: str, what: str, most: Optional[int] = None
) -> tuple[Path, pd.DataFrame]:
    """
    ランキングの推論パッケージに渡す表 (ユーザー, 前の反応, 正解の反応) のファイルを読む
    関数

    Parameters
    ----------
    text: str
        ファイルの場所 (~ から書ける)
    what: str
        エラーメッセージに使う表の呼び名
    most: Optional[int] = None
        行の上限 (省くと決めない)

    Returns
    ----------
    table: tuple[Path, pd.DataFrame]
        読んだ場所と表 (CSV と TSV は全ての列を文字で読み, 空の欄だけを
        欠損にする)

    Raises
    ----------
    HTTPException
        無いファイル, ディレクトリ, 読めない形式, 行が上限を超える表は 400
    """
    # ユーザーと品物の値は文字のまま (番号の表と文字にして引くので, 007 を
    # 7 にしないように)
    path = Path(text).expanduser().resolve()
    if path.is_dir():
        raise HTTPException(
            400, f"{what}には、フォルダでなくファイルを指定してください "
            f"({path} はフォルダです)。"
        )
    if not path.is_file():
        raise HTTPException(400, f"{what}のファイル {path} がありません。")
    suffix = path.suffix.lower()
    if suffix not in RANK_TABLES:
        raise HTTPException(
            400, f"{what}は CSV、TSV、Parquet のファイルにしてください "
            f"(今は {path.name})。"
        )
    try:
        if suffix == ".parquet":
            frame = pd.read_parquet(path)
        else:
            frame = pd.read_csv(
                path, sep=RANK_TABLES[suffix], encoding=encoding_of(path),
                dtype=str, keep_default_na=False, na_values=[""]
            )
    except Exception as error:
        raise HTTPException(400, message_of(
            error, f"{what}のファイル {path.name} の読み込みに失敗しました",
            f"{what}のファイル {path.name} を読めません: {inner(error)}。"
        )) from error
    if most is not None and len(frame) > most:
        raise HTTPException(
            400, f"{what}は {most:,} 行までです (今は {len(frame):,} 行)。"
        )
    table = (path, frame)

    return table


def rank_request(
    bundle: ml_inference.Bundle, body: PredictRequest
) -> dict[str, Any]:
    """
    ランキングの推論パッケージに渡すユーザー, 件数, 前に反応した品物と正解の反応を確かめる
    関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    body: PredictRequest
        書いたユーザーかユーザーの列を持つ表のファイル, 件数 (省くと推論パッケージの
        rank.k), 前に反応した品物の表と正解の反応の表のファイル (任意)

    Returns
    ----------
    request: dict[str, Any]
        source (ML-Inference に渡すユーザーの並びか表), described (入力の
        文. 書いたユーザーは None), path (表のファイル), k, seen と truth
        (読んだ表と場所. 渡さなければ None)

    Raises
    ----------
    HTTPException
        ランキングの推論パッケージでないのにランキングの欄を渡した場合, ユーザーが無い場合,
        件数が範囲の外の場合, 表が多すぎる場合は 400
    """
    # ランキングの欄はランキングの推論パッケージだけ (他のパッケージの入力と混ぜない)
    given = (body.users is not None
             or (body.k is not None and not bundle.from_search)
             or body.seen is not None or body.truth is not None)
    if not bundle.from_rank:
        if given:
            raise HTTPException(400, RANK_ONLY)
        return {}
    if body.texts is not None or body.count is not None or (
        body.seed is not None
    ):
        raise HTTPException(
            400, "ランキングの推論パッケージには、ユーザーを書くか、"
            "ユーザーの列がある表のファイルを渡してください。"
            "文、件数、種は使いません。"
        )
    if body.options:
        raise HTTPException(
            400, "ランキングの推論パッケージでは読み込みの設定を使えません。"
        )

    # 書いたユーザー (空の行は除く) か, ユーザーの列を持つ表
    column = str(bundle.info["rank"]["columns"]["user"])
    path: Optional[Path] = None
    if body.users is not None and body.source:
        raise HTTPException(
            400, "ユーザーは書くか表のファイルかのどちらかで渡してください。"
        )
    if body.users is not None:
        source: Any = [user.strip() for user in body.users if user.strip()]
        if not source:
            raise HTTPException(400, "ユーザーがありません。")
        count = len(source)
    elif body.source:
        path, source = rank_table(body.source, "ユーザーの表")
        if column not in source.columns:
            raise HTTPException(
                400, f"ユーザーの表に {column} 列がありません (列: "
                f"{'、'.join(map(str, source.columns))})。"
            )
        count = len(source)
    else:
        raise HTTPException(
            400, "ユーザーを書くか、ユーザーの表のファイルを指定してください。"
        )
    if count > MAX_TEXTS:
        raise HTTPException(400, f"ユーザーは 1 回に {MAX_TEXTS:,} 人までです。")

    # 件数 (省くと推論パッケージの rank.k) と, 書く表の行の上限
    k = int(bundle.info["rank"]["k"]) if body.k is None else body.k
    if isinstance(k, bool) or not isinstance(k, int) or not (
        1 <= k <= MAX_RANK_K
    ):
        raise HTTPException(
            400, f"並べる件数は 1 から {MAX_RANK_K} の整数にしてください。"
        )
    rows = count * min(k, int(bundle.info["rank"]["items"]))
    if rows > MAX_RANK_ROWS:
        raise HTTPException(
            400, f"ユーザー {count:,} 人に {k} 件ずつでは、表が "
            f"{MAX_RANK_ROWS:,} 行を超えます。ユーザーか件数を減らしてください。"
        )
    seen = rank_table(
        body.seen, "前に反応したアイテムの表", MAX_REACTION_ROWS
    ) if body.seen else None
    truth = rank_table(
        body.truth, "正解の反応の表", MAX_REACTION_ROWS
    ) if body.truth else None
    request = {
        "source": source, "path": path, "k": k, "seen": seen,
        "truth": truth,
        "described": None if path is None else f"{path} (ユーザー {count:,} 人)",
    }

    return request


def ranking_meta(
    bundle: ml_inference.Bundle, result: dict[str, Any],
    ranked: dict[str, Any]
) -> dict[str, Any]:
    """
    ランキングの結果に残す, 件数, 除いたか, 使った表と Recall@K と NDCG を
    まとめる関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        ランキングの推論パッケージ
    result: dict[str, Any]
        ML-Inference の infer の結果 (frame は attrs に k を持つ)
    ranked: dict[str, Any]
        rank_request の返り値

    Returns
    ----------
    ranking: dict[str, Any]
        k, excluded, columns (反応の表の列の名前), seen と truth (読んだ
        ファイルの場所), metrics (正解の反応の表を渡した場合の users, k,
        recall_at_k, ndcg. 渡さなければ None)
    """
    # 正解の反応があれば, 前に反応した品物を正解から除いて数える
    seen, truth = ranked["seen"], ranked["truth"]
    metrics = None
    if truth is not None:
        metrics = ml_inference.rank_metrics(
            bundle, result["frame"], truth[1],
            seen=None if seen is None else seen[1], k=ranked["k"]
        )
    summary = result.get("summary") or {}
    ranking = {
        "k": ranked["k"],
        "excluded": bool(summary.get("excluded")),
        "columns": dict(bundle.info["rank"]["columns"]),
        "seen": None if seen is None else str(seen[0]),
        "truth": None if truth is None else str(truth[0]),
        "metrics": metrics,
    }

    return ranking


# 1 枚の写真の結果に残す, 確率の上位の種類の数
TOP_CLASSES = 5


def top_classes(
    bundle: ml_inference.Bundle, frame: pd.DataFrame
) -> Optional[list[dict[str, Any]]]:
    """
    画像の分類の 1 件の結果の, 確率の大きい順の種類を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    frame: pd.DataFrame
        推論の表

    Returns
    ----------
    found: Optional[list[dict[str, Any]]]
        種類の名前 (name) と確率 (probability) の並び (大きい順に
        TOP_CLASSES まで. 同じ値は推論パッケージの種類の順). 画像か学習済みのモデルの
        分類の推論パッケージで, 1 行を予測でき, 種類ごとの確率の列がある結果だけ
        (他は None)
    """
    if bundle.kind not in ("image", "ready") or (
        bundle.task != "classification"
    ) or not bundle.column_output or len(frame) != 1 or (
        frame["status"].iloc[0] != "ok"
    ):
        return None
    row = frame.iloc[0]
    pairs = [
        (str(name), float(row[f"p:{name}"])) for name in bundle.classes
        if f"p:{name}" in frame.columns
    ]
    if not pairs:
        # 種類ごとの確率の列が無い結果は, 上位を決められない
        return None
    pairs.sort(key=lambda pair: -pair[1])
    found = [
        {"name": name, "probability": probability}
        for name, probability in pairs[:TOP_CLASSES]
    ]

    return found


@router.post("/bundles/{bundle_id}/predict", status_code=201)
def predict(
    request: Request, bundle_id: str, body: PredictRequest
) -> dict[str, Any]:
    """
    ファイルか文を推論し, 結論を出して結果を保存する関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id
    body: PredictRequest
        ファイルの場所か文の並び (雑音だけの推論パッケージは件数と種), 読み込みの
        設定, 結論の決め方

    Returns
    ----------
    view: dict[str, Any]
        保存した結果のまとめ
    """
    view = run_predict(request, bundle_id, body)

    return view


def give_way(bundle: ml_inference.Bundle, device: str) -> None:
    """
    次の件を書く前に, 待っているほかの推論を先に通す関数

    PREDICT_LOCK を持って呼ぶ. 同じ推論パッケージをほかの推論が使うと, モデルが
    CPU に戻っているので, 計算するデバイスに移し直す

    Parameters
    ----------
    bundle: ml_inference.Bundle
        書いている言語モデルの推論パッケージ
    device: str
        計算しているデバイス

    Returns
    ----------
    None
    """
    PREDICT_LOCK.release()
    PREDICT_LOCK.acquire()
    bundle.model().to(device)


def run_predict(
    request: Request, bundle_id: str, body: PredictRequest,
    job: Optional[Writing] = None
) -> dict[str, Any]:
    """
    ファイルか文を推論し, 結論を出して結果を保存する関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id
    body: PredictRequest
        predict の body
    job: Optional[Writing] = None
        言語モデルに裏で書かせるときの, 進みを書く所

    Returns
    ----------
    view: dict[str, Any]
        保存した結果のまとめ

    Raises
    ----------
    HTTPException
        入力が無い場合と, 推論できない場合は 400
    NothingWritten
        裏で書かせて, 1 件も書かないうちに止められた場合
    """
    # 推論パッケージと入力
    entry = find_bundle(request, bundle_id)
    try:
        bundle = worded(open_bundle(str(entry["path"])))
    except (OSError, *USER_ERRORS) as error:
        raise bundle_error(str(entry["path"]), error) from error
    rules, decision = body.rules, body.decision
    if bundle.from_anomaly:
        # 異常の度合いの推論パッケージは振り分けだけ (省くとパッケージの既定)
        decision = anomaly_decision(bundle, body)
        rules = None
    elif bundle.from_uplift:
        # 効果の推論パッケージは配る判断だけ (省くとパッケージの既定)
        decision = uplift_decision(bundle, body)
        rules = None
    elif bundle.from_price:
        # 値段の推論パッケージは値段の判断だけ (省くとパッケージの既定)
        decision = price_decision(bundle, body)
        rules = None
    elif bundle.from_demand:
        # 需要の推論パッケージは発注の判断だけ (省くとパッケージの既定)
        decision = demand_decision(body)
        rules = None
    elif bundle.from_search:
        # 検索の推論パッケージは返す件数の検索の判断だけ (省くとパッケージの search.k)
        decision = search_decision(bundle, body)
        rules = None
    elif not bundle.column_output:
        # 列の出力でない推論パッケージは件数だけ (決め方と意思決定は使えないもの)
        given = any(v is not None for v in (rules or {}).values())
        if given or decision or body.forecast:
            raise HTTPException(400, column_only(bundle.form))
        rules, decision = None, None
    # 分割の名前だけを受け付け, 場所は推論パッケージの実験から見つけ直す (他の入力と
    # 一緒には受け付けない)
    noise = body.count is not None or body.seed is not None
    others = (body.source, body.texts, body.users, body.seen, body.truth)
    if body.split is not None and (
        noise or body.k is not None or any(v is not None for v in others)
    ):
        raise HTTPException(
            400, "分割と、ファイル、文、件数、ユーザーは一緒に渡せません。"
        )
    ranked: dict[str, Any] = (
        {} if body.split is not None else rank_request(bundle, body)
    )
    if body.split is not None:
        try:
            source: Any = split_source(entry, body.split)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        described = (
            f"元のデータセットのテスト用の分割 ({source['dataset']} の "
            f"{source['split']})"
        )
    elif ranked:
        source = ranked["source"]
        described = ranked["described"]
    elif bundle.from_noise or noise:
        source = noise_source(bundle, body)
        described = None
    elif body.texts is not None:
        source = text_frame(bundle, body.texts)
        described = f"書いた文 {len(source)} 件"
    elif body.source:
        source = Path(body.source).expanduser().resolve()
        if not source.exists():
            raise HTTPException(400, f"{source} がありません。")
        described = str(source)
    else:
        raise HTTPException(400, "推論するファイルか文を指定してください。")

    # 言語モデルは, 文として読む列を決めてから渡す. 1 件に時間がかかるので, 先頭
    # の数件だけも渡せる
    given, options, asked = source, body.options, {}
    if writes_language(bundle) and isinstance(source, Path) and (
        body.first is None or body.first > 0
    ):
        try:
            given, column, total = asked_source(
                bundle, source, (options or {}).get("text_column"), body.first
            )
        except (OSError, ValueError) as error:
            raise HTTPException(
                400, without_reading_hint(str(error))
            ) from error
        options = {"text_column": column}
        asked = {"first": body.first, "total": total}
    elif body.first is not None:
        raise HTTPException(400, WRONG_FIRST)

    # 手元の値で出せる一番先の答えまで出すため, 先の行を足して推論する
    # (段をつないだ推論と同じ判定. 何期も先の予測とは一緒に使えない)
    lag, _ = newest_basis([(bundle, [])])
    extend = bool(lag) and not body.forecast

    # 言語モデルは, 1 件ごとに進みと秒を数える
    writing = job or (Writing("") if writes_language(bundle) else None)

    # 推論と結論 (1 つずつ)
    with PREDICT_LOCK:
        try:
            # (ランキングの推論パッケージだけに件数と前に反応した品物の表を渡す)
            extra: dict[str, Any] = {} if not ranked else {
                "k": ranked["k"],
                "seen": None if ranked["seen"] is None else ranked["seen"][1],
            }
            if bundle.from_search and decision:
                extra = {"k": decision["k"]}
            ran = on_best_device(bundle, lambda place: answered(
                bundle, lambda chosen: ml_inference.infer(
                    chosen, given, rules=spoken(chosen, rules),
                    options=options, device=place, forecast=body.forecast,
                    decision=spoken(chosen, decision), extend=extend,
                    progress=None if writing is None else (
                        lambda count, total: writing.told(
                            count, total, None if job is None else (
                                lambda: give_way(chosen, place)
                            )
                        )
                    ), **extra
                ), settled=body.split is not None
            ))
            bundle, result, unread = ran.found
            ranking = ranking_meta(bundle, result, ranked) if ranked else None
        except NothingWritten:
            raise
        except Exception as error:
            # 画面で読み方を決められる推論パッケージは, 読めないファイルの
            # 理由を読み方を決める欄と同じ文で出す (ほかの種類は, ML-Inference
            # の原因の文を残すため置き換えない)
            reason = read_reason(error, source) if isinstance(
                error, ValueError
            ) and isinstance(source, Path) and readable_bundle(
                bundle
            ) else None
            if reason is not None:
                raise HTTPException(400, reason) from error
            failed = user_code_error(error)
            if not readable_bundle(bundle):
                # 読み方を決める欄の無い画面なので, 欄への案内は出さない
                failed.detail = without_reading_hint(str(failed.detail))
            else:
                failed.detail = screen_hint(str(failed.detail))
            raise failed from error
        # 元のデータセットの分割は, 前処理で落ちた ID の列と, 今のやり方の
        # 値を戻す
        ids, split = (
            split_columns(entry, bundle, source["dataset"], result)
            if body.split is not None else (None, None)
        )
        warned = list(bundle.cache.get("pretrained_warnings") or [])
        remember_warnings(str(entry["path"]), bundle)
    # 推論に使わなかった列は, 学習のデータにも無かった列だけを残す
    result["unused_columns"] = unknown_columns(
        result.get("unused_columns"), [bundle]
    )
    # (照らし合わせたことを残し, 画面が使わなかった理由を書き分ける)
    result["unused_checked"] = True
    view = save_result(
        request, bundle_id, bundle, result, described=described,
        source=source, forecast=body.forecast, options=options,
        ranked=ranked, ranking=ranking, ids=ids, warned=warned,
        extra=with_trained(bundle, with_terms(
            entry, undecided_guard(entry, result),
            request.app.state.problems_dir,
        )),
        unread=unread, split=split, how={
            "device": ran.device, "switched": ran.switched,
            "seconds": None if writing is None else writing.each(), **asked,
        },
    )

    return view


def split_judges(
    store: Store, bundle_id: str, bundle: ml_inference.Bundle, origin: Any,
    target: str
) -> bool:
    """
    渡した表の結果で, テスト用の分割を推論し直せば今のやり方より良いかを判定
    できるかを返す関数

    Parameters
    ----------
    store: Store
        登録の保存場所
    bundle_id: str
        推論パッケージの id
    bundle: ml_inference.Bundle
        推論パッケージ
    origin: Any
        推論の結果の bundle (元の実験をたどる場所)
    target: str
        比べる正解の列

    Returns
    ----------
    judges: bool
        学習のときの判定が無い実験で, 分割の行の今のやり方の値を作れれば
        True (判定があれば, 分割で比べても結論を良い方へ変えないので False)
    """
    entry = store.find(bundle_id)
    verdict = result_verdict({"bundle": origin, "bundle_id": bundle_id}, store)
    if entry is None or verdict.get("level") in ("good", "unclear", "bad"):
        return False
    judges = split_compares(
        entry, bundle, linked_rule(linked_problem(entry), bundle, target),
        target
    )

    return judges


def split_columns(
    entry: dict[str, Any], bundle: ml_inference.Bundle, dataset: str,
    result: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    テスト用の分割の結果の表に, 元のデータの ID と今のやり方の値を足す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    bundle: ml_inference.Bundle
        推論した推論パッケージ
    dataset: str
        見つけた学習のデータセットの場所
    result: dict[str, Any]
        ML-Inference の infer の結果 (frame に列を足す)

    Returns
    ----------
    ids: dict[str, Any]
        戻した ID の列 (restore_ids)
    split: dict[str, Any]
        今のやり方の値を読む決まり (restore_current) と, state (データ
        セットが学習のときのままか. splits.split_state)
    """
    target = str(bundle.dataset.info.get("target"))
    # (何期先の答えは同じ行の正解と比べないので, 今のやり方の値も要らない)
    rule = (
        linked_rule(linked_problem(entry), bundle, target)
        if not result.get("horizon") else None
    )
    ids = restore_ids(entry, dataset, result["frame"], rule, target)
    split = restore_current(
        entry, bundle.dataset.recipe, dataset, result["frame"], rule, target
    )
    split["state"] = split_state(Path(dataset), bundle.dataset.path)

    return ids, split


def with_trained(
    bundle: ml_inference.Bundle, extra: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    結果に残す追加の値に, 推論パッケージの意思決定の決め方を足す関数

    元の実験の損の差の判定は, この決め方 (学習のときの問題の設定の損得)
    で数えたもの. 結果の意思決定の損得がこれと違えば, 結論の判定に元の実験
    の判定を使わない (briefs.decision_changed)

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    extra: Optional[dict[str, Any]]
        他の追加の値 (無ければ None)

    Returns
    ----------
    extra: Optional[dict[str, Any]]
        trained_decision を足した辞書 (推論パッケージが決め方を持たなければ
        元のまま)
    """
    trained = bundle.info.get("decision")
    if not isinstance(trained, dict):
        return extra

    return {**(extra or {}), "trained_decision": dict(trained)}


def with_terms(
    entry: dict[str, Any], extra: Optional[dict[str, Any]],
    problems_dir: Path,
) -> Optional[dict[str, Any]]:
    """
    結果に残す追加の値に, つないだ問題の言葉と名前を足す関数

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    extra: Optional[dict[str, Any]]
        他の追加の値 (無ければ None)
    problems_dir: Path
        ML-Pathfinder の問題の設定の保存場所

    Returns
    ----------
    extra: Optional[dict[str, Any]]
        problem_terms (action, unit, loss_unit, verb, negative),
        problem_info (id, name, kind, pain, what),
        conclusion_scope (結論の型) を
        足した辞書 (読めなければ足さない)
    """
    added: dict[str, Any] = {}
    terms = linked_terms(entry)
    if terms is not None:
        added["problem_terms"] = terms
    info = linked_info(entry, problems_dir)
    if info is not None:
        added["problem_info"] = info
    scope = linked_scope(entry)
    if scope is not None:
        added["conclusion_scope"] = scope
    if not added:
        return extra

    return {**(extra or {}), **added}


def undecided_guard(
    entry: dict[str, Any], result: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    意思決定の無い結果に, つないだ問題のガードレール指標を添える関数

    意思決定が無ければバックテストで数えないので, 数えていないことを
    画面で言うために残す

    Parameters
    ----------
    entry: dict[str, Any]
        推論パッケージの登録
    result: dict[str, Any]
        ML-Inference の infer の結果

    Returns
    ----------
    extra: Optional[dict[str, Any]]
        problem_guard (name, unit, better, line) を持つ辞書 (意思決定が
        あるか, ガードレール指標が無いか読めなければ None)
    """
    if result.get("decision"):
        return None
    try:
        guard, _ = linked_guard(entry)
    except HTTPException:
        return None
    if not guard:
        return None
    extra = {"problem_guard": {
        key: guard.get(key) for key in ("name", "unit", "better", "line")
    }}

    return extra


# ML-Inference が, アプリが足す列と同じ名前の入力の列に付ける印
INPUT_MARK = " (入力)"


def input_columns_of(
    bundle: ml_inference.Bundle, frame: pd.DataFrame, unused: Any, ids: Any
) -> list[str]:
    """
    予測の表の列のうち, ユーザーが入れたデータの列を返す関数

    画面はアプリが足した列の見出しと状態の値だけを日本語にし, 入力の列は
    元の名前と値のまま出す (ユーザーの CSV の status 列などを書き換えて
    見せないため)

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論した推論パッケージ
    frame: pd.DataFrame
        予測の表
    unused: Any
        推論に使わなかった列 (ML-Inference の unused_columns)
    ids: Any
        元のデータセットの分割で戻した ID の列 (他は None)

    Returns
    ----------
    columns: list[str]
        入力の列 (予測の表の列の順). 「(入力)」付きの列と, 学習に使う列,
        学習のデータの元の列, 推論に使わなかった列, ID の列のうち,
        アプリが同じ名前の列を足していないもの
    """
    names = [str(name) for name in frame.columns]
    known: set[str] = set()
    dataset = getattr(bundle, "dataset", None)
    info = dataset.info if dataset is not None else {}
    # 学習に使う列と学習のデータの元の列は, 表と時系列の推論パッケージだけ
    # (画像と文の推論パッケージの列は, アプリが画像と文を読んで足した列)
    if info.get("kind") in ("table", "timeseries"):
        known.update(
            str(item["name"]) for item in info.get("features") or []
            if isinstance(item, dict) and "name" in item
        )
        source_columns = (info.get("source") or {}).get("columns")
        if isinstance(source_columns, list):
            known.update(str(name) for name in source_columns)
    if isinstance(unused, list):
        known.update(str(name) for name in unused)
    if isinstance(ids, dict) and isinstance(ids.get("columns"), list):
        known.update(str(name) for name in ids["columns"])
    columns = [
        name for name in names
        if name.endswith(INPUT_MARK)
        or (name in known and f"{name}{INPUT_MARK}" not in names)
    ]

    return columns


def save_result(
    request: Request, bundle_id: str, bundle: ml_inference.Bundle,
    result: dict[str, Any], described: Optional[str], source: Any,
    forecast: bool, options: Optional[dict[str, Any]],
    ranked: dict[str, Any], ranking: Optional[dict[str, Any]], ids: Any,
    warned: list[Any], extra: Optional[dict[str, Any]] = None,
    unread: Optional[Unread] = None, split: Optional[dict[str, Any]] = None,
    how: Optional[dict[str, Any]] = None,
    finish: Optional[Callable[[Path], None]] = None
) -> dict[str, Any]:
    """
    推論の結果に推論パッケージの値を添え, 結論を出し直して保存する関数

    全て書き終えるまで, 一覧に出ない場所 (writing) に書く

    Parameters
    ----------
    request: Request
        リクエスト
    bundle_id: str
        推論パッケージの id
    bundle: ml_inference.Bundle
        推論した推論パッケージ
    result: dict[str, Any]
        ML-Inference の infer の結果 (frame を持つ)
    described: Optional[str]
        入力の文 (None なら ML-Inference の文のまま)
    source: Any
        推論した入力 (ファイルの場所なら source_path に残す)
    forecast: bool
        何期も先まで予測したか
    options: Optional[dict[str, Any]]
        読み込みの設定
    ranked: dict[str, Any]
        ランキングの要求 (他の推論パッケージは空)
    ranking: Optional[dict[str, Any]]
        ランキングの数え方 (他の推論パッケージは None)
    ids: Any
        元のデータセットの分割で戻した ID の列 (他は None)
    warned: list[Any]
        学習済みの重みの警告
    extra: Optional[dict[str, Any]] = None
        結果に足して残す値 (段をつないだ結果の chain など)
    unread: Optional[Unread] = None
        正解の列を予測と比べられない理由 (class_words.answered の値)
    split: Optional[dict[str, Any]] = None
        テスト用の分割の結果の, 今のやり方の値を読む決まりと, データセットが
        学習のときのままか (split_columns)
    how: Optional[dict[str, Any]] = None
        言語モデルの動かし方 (written_meta の how)
    finish: Optional[Callable[[Path], None]] = None
        結果を一覧に出す前に, 書いた場所にファイルや値を足す関数

    Returns
    ----------
    view: dict[str, Any]
        保存した結果のまとめ

    Raises
    ----------
    HTTPException
        書き出しか結論の出し直しか finish に失敗した場合は 400
    """
    # 何期先の答えは, 何期先の行の正解と比べる (答え合わせ. 段をつないだ
    # 結果は, 何期先を当てる段のずらし方を extra で受け取る)
    extra = dict(extra or {})
    target = str(bundle.dataset.info.get("target"))
    if "chain" in extra:
        rule = extra.pop("ahead", None)
    else:
        # (単独の結果も, 段が 1 つだけの推論とみなして, 段をつないだ推論と
        # 同じように何期前かを数える)
        rule = with_lag(
            ahead_rule(bundle) if result.get("horizon") and not forecast
            else None, *newest_basis([(bundle, [])]),
            int(result.get("added_rows") or 0)
        )
    # (比べる列と, 比べない他の正解の列を画面の文のために残す)
    if rule is not None:
        targets = bundle.dataset.info.get("targets") or []
        rule = {
            **rule, "target": target,
            "others": [str(name) for name in targets if str(name) != target],
        }
    result["frame"], rule = with_actual(result["frame"], target, rule)
    # 今のやり方の値を後から入れた行にも, 学習に使った行の目印を付ける.
    # テスト用の分割は, 学習の後に書き出し直していれば, 学習に使った行が
    # 混ざっているかもしれない
    doubt = mark_trained_rows(
        get_store(request), bundle_id, bundle,
        {"bundle": result.get("bundle")}, result["frame"]
    ) if split is None else (
        DOUBT_SPLIT if split["state"] == SPLIT_CHANGED else None
    )
    # 同じ行の正解と比べるか (何期先の答えは, 同じ行の正解と比べても意味が
    # 無いので数えない. 前の段が何期先を当てる段のつなぎも同じ)
    compared = not (
        forecast or result.get("horizon") or chain_ahead(extra or {})
    )
    # 比べる相手は学習・評価の判定と同じ相手 (数え直しでも使うので残す)
    rivals = rival_spec(
        get_store(request), bundle_id, bundle,
        {"bundle": result.get("bundle")}, target,
        frame=result["frame"] if compared else None, split=split
    )
    # 渡した表の結果で, テスト用の分割なら今のやり方と比べられるか
    compares = compared and split is None and "chain" not in extra and (
        split_judges(
            get_store(request), bundle_id, bundle, result.get("bundle"), target
        )
    )
    # 雑音だけの推論パッケージの入力の文 (「件数 n, 種 s」) は ML-Inference のまま
    result.update(
        ahead=rule,
        source=described or result.get("source"),
        bundle_id=bundle_id, task=bundle.task,
        classes=bundle.classes, kind=bundle.kind, forecast=forecast,
        has_target=bool(
            str(bundle.dataset.info.get("target")) in result["frame"].columns
            and result["frame"][str(bundle.dataset.info.get("target"))]
            .notna().any()
        ),
        options=options,
        check=(
            result_check(
                result["frame"], str(bundle.dataset.info.get("target")),
                bundle.task, result.get("decision"), rivals,
            ) if compared else None
        ),
        rivals=rivals,
        check_target=str(bundle.dataset.info.get("target")),
        # 学習に使った件を見分けられたか (予測の表に learned の列があり, 今の
        # やり方の列を除いても見分けられる. 画面が「学習に使っていない n 件で
        # 測った」と言えるかを決める)
        learned_checked="learned" in result["frame"].columns and (
            doubt is None
        ),
        learned_doubt=doubt, split_compares=compares,
        # テスト用の分割のデータセットが学習のときのままか
        split_state=None if split is None else split["state"],
        # 学習に使った件で, 正解と比べなかった行の数
        learned_rows=learned_count(
            result["frame"], str(bundle.dataset.info.get("target")),
            bundle.task,
        ),
        # 推論しなかった件の理由と件の数 (結果の先頭に出す)
        skip_reasons=skip_reasons(result["frame"]),
        # 推論しなかった頂点や辺のあるグラフの名前 (どれを直すかが分かるように)
        skipped_graphs=skipped_graphs(
            result["frame"], result.get("formula") or {}
        ),
        source_path=(
            str(source) if isinstance(source, Path)
            else str(ranked["path"]) if ranked.get("path") else None
        ),
        role=bundle.role, output_form=bundle.form,
        # (点群の 1 点ずつの値を求めた結果の, 1 点の値の形. 他は None)
        point_shape=point_shape(bundle),
        # (数値の配列の予測が, 元の単位の値か. 配列でなければ None)
        value_unit=inferred_unit(
            bundle.info, get_store(request), result, bundle_id
        ),
        column_output=bundle.column_output,
        target_info=ml_inference.target_of(bundle),
        # (正解の列の並び. 複数なら要約の平均は最初の列だけの値. 正解の列
        # の無い推論パッケージは空)
        targets=[str(name) for name in (
            bundle.dataset.info.get("targets")
            or [bundle.dataset.info.get("target")]
        ) if name is not None],
        origin_note=ml_inference.origin_sentence(
            ml_inference.target_of(bundle)
        ),
        pretrained_warnings=warned,
        # (番号と元の値の対応. 元の値で答えた結果と, 番号の表を番号で答えた
        # 結果で鍵を分ける)
        **({CLASS_WORDS: bundle.words} if isinstance(bundle, WordedBundle)
           else {TRUTH_CODES: class_words(bundle)} if class_words(bundle)
           else {}),
        # (学習済みの重みのライセンス. 段をつないだ結果は extra で全ての段の重み)
        licenses=(
            extra.pop("licenses") if "licenses" in extra
            else bundle_licenses([bundle])
        ),
        table_columns=table_columns(bundle),
        # (何歩分かの操作を, 数の列に並べるときの歩数と名前. 他は None)
        step_values=step_info(bundle),
        ranking=ranking,
        ids=ids,
        grouping=grouping_meta(bundle, result["frame"]),
        uplift=uplift_meta(
            bundle, result["frame"], result.get("summary")
        ),
        price=price_meta(bundle, result["frame"]),
        demand=demand_meta(bundle, result["frame"]),
        search=search_meta(bundle, result),
        segments=segments_meta(bundle),
        written=written_meta(bundle, result, options, how),
        top_classes=top_classes(bundle, result["frame"]),
        input_columns=input_columns_of(
            bundle, result["frame"], result.get("unused_columns"), ids
        ),
        **(extra or {}),
    )
    if unread is not None:
        result = without_truth(result, unread)
    result["frame"] = without_errors(result["frame"], result)
    # 書いた表を読み直して結論を出し直す (出し直しと同じ型の値でまとめ,
    # 日時のような列のまとめの名前が, 後の出し直しで変わらないように)
    result_id, place = get_store(request).new_result_dir()
    # 推論パッケージの目的の列も残す (画面が既定の名前かを見分けるため)
    if isinstance(result.get("bundle"), dict) and target != "None":
        result["bundle"] = {**result["bundle"], "target": target}
    meta = {k: v for k, v in result.items() if k != "frame"}
    # (表の出力, 並べる, 群分け, 異常の度合い, 効果, 値段, 需要, 時間の区間,
    # 音声, 数値の配列の結果は infer の結論のまま. 表の出力の件数は数え直しても同じ件数.
    # ランキングのユーザーごとの数え方, 群分けの群の要約と群の安定性, 異常の
    # 度合いと効果の分布と上位の行, 値段の弾力性と実験の評価, 需要の分位点の
    # 要約と実験の評価, 区間の数とクラスごとの秒の合計, 出力の音声の秒の
    # 合計, 数値の配列の値の範囲は件数だけの結論に無い中身. 時間の区間の表は 1 行が 1 つの区間
    # なので, 件数だけの結論で数え直すと区間の行を件と数えてしまう)
    # (出し直しは書いた result.yaml を読んで渡す. 予測の表を読む列の型
    # column_types は write_result が書くときに決めるため)
    # (書いている間は, 判定のコピーの書き直しから外す)
    try:
        with writing(place) as hidden:
            ml_inference.write_result(result, hidden)
            kept = meta.get("output_form") in KEPT_CONCLUSIONS or (
                meta.get("kind") in KEPT_KINDS
            )
            if not kept:
                with RESULT_LOCK:
                    conclude_into(
                        hidden, read_meta(hidden), meta.get("rules") or {},
                        get_store(request),
                    )
            if finish is not None:
                finish(hidden)
    except Exception as error:
        raise user_error(error) from error
    view = result_view(result_id, place, store=get_store(request))

    return view


def anomaly_decision(
    bundle: ml_inference.Bundle, body: PredictRequest
) -> Optional[dict[str, Any]]:
    """
    異常の度合いの推論パッケージに渡す振り分けを確かめる関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        異常の度合いの推論パッケージ
    body: PredictRequest
        推論の要求

    Returns
    ----------
    decision: Optional[dict[str, Any]]
        渡す振り分け (None は推論パッケージの既定, 空の辞書は振り分けない. 型と
        項目は ML-Inference が確かめる)

    Raises
    ----------
    HTTPException
        結論の決め方か何期も先の予測を渡した場合と, 件数の上限が
        MAX_CAPACITY を超える場合は 400
    """
    # 結論の決め方と何期も先の予測は使えないもの
    given = any(v is not None for v in (body.rules or {}).values())
    if given or body.forecast:
        raise HTTPException(
            400, "異常スコアの推論パッケージには、結論の決め方と何期も先の予測を"
            "使えません。意思決定は振り分け ({type: triage, capacity}) だけ"
            "です。"
        )
    decision = body.decision
    found = bundle.info.get("decision") if decision is None else decision
    capacity = (found or {}).get("capacity") if isinstance(
        found, dict
    ) else None
    if isinstance(capacity, int) and not isinstance(capacity, bool) and (
        capacity > MAX_CAPACITY
    ):
        raise HTTPException(
            400, f"{ml_quest.DECISION_FIELD_NAMES['capacity']}は "
            f"{MAX_CAPACITY} 件までに"
            f"してください (今は {capacity} 件)。"
        )

    return decision


def uplift_decision(
    bundle: ml_inference.Bundle, body: PredictRequest
) -> Optional[dict[str, Any]]:
    """
    効果の推論パッケージに渡す配る判断を確かめる関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        効果の推論パッケージ
    body: PredictRequest
        推論の要求

    Returns
    ----------
    decision: Optional[dict[str, Any]]
        渡す配る判断 (None は推論パッケージの既定, 空の辞書は配らない. 型と項目は
        ML-Inference が確かめる)

    Raises
    ----------
    HTTPException
        結論の決め方か何期も先の予測を渡した場合と, 配る数の上限が
        MAX_BUDGET を超える場合は 400
    """
    # 結論の決め方と何期も先の予測は使えないもの
    given = any(v is not None for v in (body.rules or {}).values())
    if given or body.forecast:
        raise HTTPException(
            400, "効果の推論パッケージには、結論の決め方と何期も先の予測を使えません。"
            "意思決定は効果の上位から配る判断 ({type: treat, budget}) だけ"
            "です。"
        )
    decision = body.decision
    found = bundle.info.get("decision") if decision is None else decision
    budget = (found or {}).get("budget") if isinstance(found, dict) else None
    if isinstance(budget, (int, float)) and not isinstance(budget, bool) and (
        budget > MAX_BUDGET
    ):
        raise HTTPException(
            400, f"配る数の上限は {MAX_BUDGET:,} 件までにしてください (今は "
            f"{budget:,} 件)。"
        )

    return decision


def price_decision(
    bundle: ml_inference.Bundle, body: PredictRequest
) -> Optional[dict[str, Any]]:
    """
    値段の推論パッケージに渡す値段の判断を確かめる関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        値段の推論パッケージ
    body: PredictRequest
        推論の要求

    Returns
    ----------
    decision: Optional[dict[str, Any]]
        渡す値段の判断 (None は推論パッケージの既定, 空の辞書は値段を決めない. 型と
        項目, 候補と上限の形は ML-Inference が確かめる)

    Raises
    ----------
    HTTPException
        結論の決め方か何期も先の予測を渡した場合と, 値段の候補が
        MAX_CANDIDATES 個を超える場合は 400
    """
    # 結論の決め方と何期も先の予測は使えないもの
    given = any(v is not None for v in (body.rules or {}).values())
    if given or body.forecast:
        raise HTTPException(
            400, "値段の推論パッケージには、結論の決め方と何期も先の予測を使えません。"
            "意思決定は値段を選ぶ判断だけです。"
            "上限の中で利益が最も大きい値段を選びます。"
        )
    decision = body.decision
    found = bundle.info.get("decision") if decision is None else decision
    candidates = (
        (found or {}).get("candidates") if isinstance(found, dict) else None
    )
    if isinstance(candidates, list) and len(candidates) > MAX_CANDIDATES:
        raise HTTPException(
            400, f"値段の候補は {MAX_CANDIDATES} 個までにしてください (今は "
            f"{len(candidates):,} 個)。"
        )

    return decision


def price_meta(
    bundle: ml_inference.Bundle, frame: pd.DataFrame
) -> Optional[dict[str, Any]]:
    """
    値段の結果に残す, 予測した行の弾力性の分布と弾力性の上げ幅を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        読んだ推論パッケージ
    frame: pd.DataFrame
        推論の直後の予測の表

    Returns
    ----------
    price: Optional[dict[str, Any]]
        step (弾力性を数える値段の上げ幅), elasticity (予測した行の弾力性の
        counted, mean, min, p10, p50, p90, max, negative. 数えた行が無ければ
        None). 値段の推論パッケージでなければ None
    """
    # 弾力性の分布 (ML-Inference の結論は平均だけなので予測の表から数える)
    if not bundle.from_price:
        return None
    values = pd.to_numeric(
        frame.loc[frame["status"] == ml_inference.OK, "elasticity"],
        errors="coerce"
    ).to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    elasticity = None
    if len(values):
        elasticity = {
            "counted": int(len(values)),
            "mean": float(values.mean()),
            "min": float(values.min()),
            "p10": float(np.percentile(values, 10)),
            "p50": float(np.percentile(values, 50)),
            "p90": float(np.percentile(values, 90)),
            "max": float(values.max()),
            "negative": float((values < 0).mean()),
        }
    price = {
        "step": float(bundle.info["price"]["elasticity_step"]),
        "elasticity": elasticity,
    }

    return price


def search_decision(
    bundle: ml_inference.Bundle, body: PredictRequest
) -> dict[str, Any]:
    """
    検索の推論パッケージに渡す検索の判断 (返す件数) を確かめる関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        検索の推論パッケージ
    body: PredictRequest
        推論の要求 (問いの写真のファイルかディレクトリと, 件数)

    Returns
    ----------
    decision: dict[str, Any]
        {type: search, k} (件数を省くと推論パッケージの search.k)

    Raises
    ----------
    HTTPException
        写真の他の入力, 結論の決め方, 意思決定, 何期も先の予測を渡した
        場合と, 件数が範囲の外の場合, 写真か表が多すぎる場合は 400
    """
    # 問いの写真だけ (文, 件数と種, 読み込みの設定と決め方は使えない)
    given = any(v is not None for v in (body.rules or {}).values())
    if (body.texts is not None or body.count is not None
            or body.seed is not None or body.options or given
            or body.decision or body.forecast):
        raise HTTPException(
            400, "検索の推論パッケージには、クエリの写真のファイルかフォルダと"
            "返す件数だけを渡してください。"
            "文、件数と種、読み込みの設定、結論の決め方、意思決定、"
            "何期も先の予測は使いません。"
        )
    if not body.source:
        raise HTTPException(
            400, "クエリの写真のファイルかフォルダを指定してください。"
        )

    # 件数 (省くと推論パッケージの search.k) と, 書く表の行の上限
    search = bundle.info["search"]
    k = int(search["k"]) if body.k is None else body.k
    if isinstance(k, bool) or not isinstance(k, int) or not (
        1 <= k <= MAX_RANK_K
    ):
        raise HTTPException(
            400, f"返す件数は 1 から {MAX_RANK_K} の整数にしてください。"
        )
    # (ディレクトリのファイルは上限を 1 つ超えたところで数えるのをやめる)
    place = Path(body.source).expanduser()
    count = sum(1 for _ in islice(
        (item for item in place.rglob("*") if item.is_file()), MAX_TEXTS + 1
    )) if place.is_dir() else 1
    if count > MAX_TEXTS:
        raise HTTPException(
            400, f"クエリの写真は 1 回に {MAX_TEXTS:,} 枚までです (今は "
            f"{count:,} 個のファイル)。"
        )
    if count * min(k, int(search["items"])) > MAX_RANK_ROWS:
        raise HTTPException(
            400, f"クエリの写真 {count:,} 枚に {k} 件ずつでは、表が "
            f"{MAX_RANK_ROWS:,} 行を超えます。写真か件数を減らしてください。"
        )
    decision = {"type": "search", "k": k}

    return decision


def search_meta(
    bundle: ml_inference.Bundle, result: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    検索の結果に残す, 件数, 索引, 待ち時間, 評価をまとめる関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ
    result: dict[str, Any]
        ML-Inference の infer の結果

    Returns
    ----------
    search: Optional[dict[str, Any]]
        k, items, max_latency_ms, labeled, evaluation, latency (median と
        max), over_latency (検索の推論パッケージでなければ None)
    """
    # 推論パッケージの search の欄と, 結論の待ち時間の要約
    if not bundle.from_search:
        return None
    info = bundle.info["search"]
    summary = result.get("summary") or {}
    search = {
        "k": int(summary.get("k") or info["k"]),
        "items": int(info["items"]),
        "max_latency_ms": info["max_latency_ms"],
        "labeled": bool(info["labeled"]),
        "evaluation": copy.deepcopy(info["evaluation"]),
        "latency": summary.get("latency"),
        "over_latency": summary.get("over_latency"),
    }

    return search


def demand_decision(body: PredictRequest) -> Optional[dict[str, Any]]:
    """
    需要の推論パッケージに渡す発注の判断を確かめる関数

    Parameters
    ----------
    body: PredictRequest
        推論の要求

    Returns
    ----------
    decision: Optional[dict[str, Any]]
        渡す発注の判断 (None は推論パッケージの既定, 空の辞書は発注の数を決めない.
        型と項目, 損と上限の形は ML-Inference が確かめる)

    Raises
    ----------
    HTTPException
        結論の決め方か何期も先の予測を渡した場合は 400
    """
    # 結論の決め方と何期も先の予測は使えないもの (先の期間は推論パッケージの
    # horizon で決まる)
    given = any(v is not None for v in (body.rules or {}).values())
    if given or body.forecast:
        raise HTTPException(
            400, "需要の推論パッケージには、結論の決め方と何期も先の予測を使えません。"
            "意思決定は発注する判断だけです。"
            "水準 τ の分位点から在庫を引いて発注します。"
        )

    return body.decision


def demand_meta(
    bundle: ml_inference.Bundle, frame: pd.DataFrame
) -> Optional[dict[str, Any]]:
    """
    需要の結果に残す, 予測した行の水準ごとの分位点の平均と, 最も小さい
    水準から最も大きい水準までの分位点の幅の分布を返す関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        読んだ推論パッケージ
    frame: pd.DataFrame
        推論の直後の予測の表

    Returns
    ----------
    demand: Optional[dict[str, Any]]
        horizon (先の期間の日数), levels (学んだ水準), quantiles (水準ごと
        の予測した行の分位点の平均. 予測した行が無ければ None), low と
        high (幅を数える水準), width (幅の counted, mean, min, p10, p50,
        p90, max. 予測した行が無ければ None). 需要の推論パッケージでなければ None
    """
    # 分位点の要約 (ML-Inference の結論は 0.5 の点の平均と和だけなので,
    # 予測の表の q:<水準> の列から数える)
    if not bundle.from_demand:
        return None
    levels = [float(level) for level in bundle.info["output"]["quantiles"]]
    ok = frame[frame["status"] == ml_inference.OK]
    values = np.column_stack([
        pd.to_numeric(ok[f"q:{level:g}"], errors="coerce").to_numpy(
            dtype=float
        )
        for level in levels
    ]) if len(ok) else np.zeros((0, len(levels)))
    values = values[np.isfinite(values).all(axis=1)]
    quantiles, width = None, None
    if len(values):
        quantiles = [float(value) for value in values.mean(axis=0)]
        spread = values[:, -1] - values[:, 0]
        width = {
            "counted": int(len(spread)),
            "mean": float(spread.mean()),
            "min": float(np.min(spread)),
            "p10": float(np.percentile(spread, 10)),
            "p50": float(np.percentile(spread, 50)),
            "p90": float(np.percentile(spread, 90)),
            "max": float(np.max(spread)),
        }
    demand = {
        "horizon": int(bundle.info["demand"]["horizon"]),
        "levels": levels,
        "quantiles": quantiles,
        "low": levels[0],
        "high": levels[-1],
        "width": width,
    }

    return demand


def uplift_meta(
    bundle: Any, frame: pd.DataFrame, summary: Any
) -> Optional[dict[str, Any]]:
    """
    効果の結果に残す, 実験の Qini 曲線, 結果の種類, K, 効果の決め方と,
    渡した表で数え直した Qini 係数の信頼区間を返す関数

    Parameters
    ----------
    bundle: Any
        読んだ推論パッケージ (ML-Inference の Bundle)
    frame: pd.DataFrame
        推論した予測の表
    summary: Any
        効果の結論の要約 (数え直しの measured があるときだけ信頼区間を数える)

    Returns
    ----------
    uplift: Optional[dict[str, Any]]
        curves (分割ごとの rows, fraction, qini, random の並び), outcome
        (binary か amount), k, learner (t_learner か s_learner),
        measured_interval (qini_tests.measured_interval の信頼区間. 数え直しが
        無ければ None). 効果の推論パッケージでなければ None
    """
    # 推論パッケージの登録を消した後も結果の画面に曲線と決め方を出すためのコピー
    if not bundle.from_uplift:
        return None
    found = bundle.info["uplift"]
    uplift = {
        "curves": copy.deepcopy(found.get("curves") or {}),
        "outcome": str(found["outcome"]),
        "k": float(found["k"]),
        "learner": str(found["learner"]),
        # 渡した表の Qini 係数が偶然の範囲かを, 結論の判定で読むために残す
        "measured_interval": measured_interval(bundle, frame, summary),
    }

    return uplift


def grouping_meta(
    bundle: Any, frame: pd.DataFrame
) -> Optional[dict[str, Any]]:
    """
    群分けの結果に残す, 群を作る列と学習のときの群の要約を返す関数

    Parameters
    ----------
    bundle: Any
        読んだ推論パッケージ (ML-Inference の Bundle)
    frame: pd.DataFrame
        推論した予測の表

    Returns
    ----------
    grouping: Optional[dict[str, Any]]
        k, columns (群を作る列), learned (学習のときの群の要約の行. 最後は
        全体), texts (値が全て文字の元の列. 読み直すときに文字で読む) と,
        群の中心から遠い行の上限を持つ推論パッケージ (バージョン 16 と 17) は far (上限の
        コピー), 学習済みの埋め込みの群分けの推論パッケージ (バージョン 10 と 17) は photos
        (写真の縮小画像を読める目印. true). 群分けの推論パッケージでなければ None
    """
    # 推論パッケージを消した後も学習のときの群の大きさと比べるためのコピー
    if not bundle.from_group:
        return None
    group = bundle.info["group"]
    grouping = {
        "k": int(group["k"]),
        "columns": [str(name) for name in group["columns"]],
        "learned": copy.deepcopy(list(group.get("summary") or [])),
        "texts": text_columns(frame),
    }
    # 上限を持たない推論パッケージ (バージョン 9 と 10) の結果は今までの形のまま
    if group.get("far") is not None:
        grouping["far"] = copy.deepcopy(group["far"])
    # 写真を群に分けた結果だけが, 推論した写真の縮小画像を読める
    if bundle.from_ready:
        grouping["photos"] = True

    return grouping


def text_columns(frame: pd.DataFrame) -> list[str]:
    """
    予測の表の, 値が全て文字の元の列の名前を返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        推論した予測の表

    Returns
    ----------
    names: list[str]
        欠けを除いた値が全て文字の列 (予測と判断の列は除く)
    """
    # 書き出した CSV を読み直すと, 数に見える文字 ("001") が数になるため
    # (数と文字の混ざる列は, 数を文字にしないように除く)
    names = []
    for name in frame.columns:
        if name in OWN_COLUMNS or name in ("group", "distance"):
            continue
        values = frame[name].dropna()
        if len(values) and all(isinstance(v, str) for v in values):
            names.append(str(name))

    return names


def table_columns(bundle: Any) -> Optional[list[dict[str, Any]]]:
    """
    表の出力の推論パッケージの列の名前と型を返す関数

    Parameters
    ----------
    bundle: Any
        読んだ推論パッケージ (ML-Inference の Bundle)

    Returns
    ----------
    columns: Optional[list[dict[str, Any]]]
        列の符号化の順の name, type (number か category), integer (数の
        列の整数か), categories (種類の列の値の種類の数). 表の出力でない
        推論パッケージは None
    """
    # 結果に残し, 推論パッケージを消しても表の列の順と型が分かるように
    if bundle.form != "table":
        return None
    columns: list[dict[str, Any]] = []
    for entry in bundle.output_info.get("columns") or []:
        column: dict[str, Any] = {
            "name": str(entry["name"]), "type": str(entry["type"])
        }
        if column["type"] == "category":
            column["categories"] = len(entry.get("categories") or [])
        else:
            column["integer"] = bool(entry.get("integer"))
        columns.append(column)

    return columns


def conclude_into(
    place: Path, meta: dict[str, Any], rules: dict[str, Any],
    store: Optional[Store] = None
) -> None:
    """
    保存した予測から結論を出し直し, 結果を書き換える関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身
    rules: dict[str, Any]
        結論の決め方
    store: Optional[Store] = None
        登録の保存場所 (段をつないだ結果に判定をコピーするとき, 元の実験をたどる.
        省くと, 推論したときの推論パッケージの場所だけでたどる)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        決め方にエラーがある場合
    """
    # 列の出力でない結果は件数だけ (conclude をかけず, 配列は持ち越し).
    # 書いた式で求めた値の結果は, 値の名前と式の文が消えないようにそのまま
    if not is_column(meta):
        if not meta.get("formula"):
            count_into(place, meta)
        return

    # 判断の列を除いた予測からの出し直し (正解の出どころの文は結論の文に
    # 混ぜず origin_note に. まとめる列ごとの文と分けるため)
    frame = read_frame(place, meta).drop(columns=["decision"], errors="ignore")
    conclusion = ml_inference.conclude(
        frame, str(meta.get("task")), list(meta.get("classes") or []), rules
    )
    meta = {
        **meta, "summary": conclusion["summary"],
        "sentences": conclusion["sentences"], "rules": conclusion["rules"],
        "frame": conclusion["frame"],
    }
    # 保留の行は決め方で変わるので, 数えていた確認も数え直す
    meta = rechecked(meta, conclusion["frame"])
    meta = with_tally(meta, conclusion["frame"])
    # 段をつないだ結果の, 数え直した結論の判定をコピーしたもの
    meta = with_chain_verdict(meta, store)

    # 隣に書いてから置き換え (読んでいる途中で壊れた表を見せないように)
    temporary = place / f".writing-{uuid.uuid4().hex[:8]}"
    try:
        ml_inference.write_result(meta, temporary)
        for name in ("predictions.csv", "result.yaml"):
            os.replace(temporary / name, place / name)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def count_into(place: Path, meta: dict[str, Any]) -> None:
    """
    列の出力でない結果の件数だけの結論を, 書いた表から数え直す関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身 (正解の出どころ)

    Returns
    ----------
    None
    """
    # read_result の結果をそのまま write_result へ (同じ場所なので
    # artifacts/ はそのまま)
    result = ml_inference.read_result(place)
    frame = result["frame"].drop(columns=["decision"], errors="ignore")
    conclusion = ml_inference.conclude_outputs(frame)
    result.update(conclusion)
    ml_inference.write_result(result, place)


def is_column(meta: dict[str, Any]) -> bool:
    """
    結果が列の出力の推論パッケージの結果かを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    column: bool
        列の出力か (記録の無い前の結果は列の出力)
    """
    column = meta.get("column_output") is not False

    return column


def refuse_chain(meta: dict[str, Any]) -> None:
    """
    段をつないだ結果を, 入力のファイルを最後の段の推論パッケージで読み直す操作で
    断る関数

    入力のファイルには前の段の予測でなく観測の値が入っているので, 読み直すと
    推論のときと違う入力で計算してしまうため

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        段をつないだ結果なら 400
    """
    # 結果の chain があれば段をつないだ結果
    if meta.get("chain"):
        raise HTTPException(
            400, "段をつないだ結果には使えません。"
            "入力のファイルを最後の段の推論パッケージで読み直すためです。"
            "前の段の予測ではなく、観測の値で計算してしまいます。"
        )


def column_only(form: Any) -> str:
    """
    列の出力でない推論パッケージに, 列の出力だけの機能を断る文を返す関数

    Parameters
    ----------
    form: Any
        出力の形

    Returns
    ----------
    message: str
        断る文
    """
    message = (
        f"出力の形が {form} の推論パッケージは、列の出力でない推論パッケージです。"
        "その結果には、結論の決め方、意思決定、何期も先の予測を使えません。"
        "列の重要度、バックテスト、予測誤差の測り直しも使えません。"
        "結論は件数だけです。"
    )

    return message


def require_column(meta: dict[str, Any]) -> None:
    """
    列の出力の結果でなければ 400 で断る関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        列の出力でない推論パッケージの結果の場合は 400
    """
    if not is_column(meta):
        raise HTTPException(400, column_only(meta.get("output_form")))


# 意思決定の型ごとに, 予測の表に足す列 (決め直すときに, この列だけを除く)
TYPE_COLUMNS = {
    "quantity": ["action", "level", "expected_cost", "point_expected_cost"],
    "select": ["action", "gain_if_acted", "expected_gain"],
    "triage": ["action", "expected_cost"],
}


def decision_columns(meta: dict[str, Any]) -> list[str]:
    """
    結果の意思決定が予測の表に足した列を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    columns: list[str]
        足した列 (意思決定の無い結果は空. 入力の同じ名前の列は残す)
    """
    # 前の決め方の型の列だけ
    decided = (meta.get("decision") or {}).get("decision") or {}
    columns = list(TYPE_COLUMNS.get(str(decided.get("type")), []))

    return columns


def write_meta(place: Path, meta: dict[str, Any]) -> None:
    """
    結果の result.yaml を, 隣に書いてから置き換える関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    None
    """
    # 読んでいる途中で壊れた中身を見せないように
    temporary = place / f".result-{uuid.uuid4().hex[:8]}.yaml"
    temporary.write_text(
        yaml.safe_dump(meta, allow_unicode=True, sort_keys=False),
        encoding="utf-8"
    )
    os.replace(temporary, place / "result.yaml")


def with_tally(meta: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    """
    先の日の答え合わせを数え直した結果の中身を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    frame: pd.DataFrame
        今の結論の判断と意思決定の行動を持つ予測の表

    Returns
    ----------
    meta: dict[str, Any]
        ahead_tally と, 実際の値で数えた check を入れた中身 (答え合わせ
        ができない結果はそのまま)
    """
    found = ahead_tally(frame, meta)
    if found is None:
        return meta
    tally, check = found
    meta = {**meta, "ahead_tally": tally, "check": check}

    return meta


def current_chain_verdict(
    meta: dict[str, Any], store: Optional[Store] = None,
    origins: Optional[dict[str, tuple[dict[str, Any], Optional[str]]]] = None,
    decisions: Optional[dict[str, Optional[dict[str, Any]]]] = None
) -> Optional[dict[str, Any]]:
    """
    段をつないだ結果の結論の判定を, 今の決め方で決めてコピーの形で返す関数

    元の実験は, 結果の画面と同じく登録 (copied_from, made_from) からも
    たどる (学習の結果から作った推論パッケージなどで, 画面と食い違わない
    ため)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (予測の表 frame を持っていてもよい)
    store: Optional[Store] = None
        登録の保存場所 (省くと, 推論したときの推論パッケージの場所だけで
        たどる)
    origins: Optional[dict[str, tuple[dict[str, Any], Optional[str]]]] = None
        実験の場所ごとの判定と識別子 (result_origin. 一覧で同じ実験を何度も
        読まないため)
    decisions: Optional[dict[str, Optional[dict[str, Any]]]] = None
        推論パッケージごとの決め方 (with_bundle_decision. 一覧で同じ推論
        パッケージを何度も読まないため)

    Returns
    ----------
    found: Optional[dict[str, Any]]
        書いた時刻 (written_at) を除いたコピー. 段をつないだ結果でないか,
        要約を決められなければ None
    """
    if not isinstance(meta.get("chain"), dict):
        return None
    plain = {
        key: value for key, value in meta.items()
        if key not in ("frame", "chain_verdict")
    }
    verdict, _ = result_origin(plain, store, origins)
    found = chain_verdict(
        with_bundle_decision(plain, store, decisions), verdict
    )

    return found


def with_chain_verdict(
    meta: dict[str, Any], store: Optional[Store] = None
) -> dict[str, Any]:
    """
    段をつないだ結果の中身に, 結論の判定のコピー (chain_verdict) を入れる関数

    結果を書き換える場面で使うので, 判定が前と同じでも確かめた時刻
    (written_at) を新しくする. 時刻は判定を決め始める前の時刻 (決める間に
    元の実験の評価が書き換わっても, 新しい評価で確かめたことにしないため)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (予測の表 frame を持っていてもよい)
    store: Optional[Store] = None
        登録の保存場所 (省くと, 推論したときの推論パッケージの場所だけで
        たどる)

    Returns
    ----------
    meta: dict[str, Any]
        chain_verdict を入れた中身. 決められなければ chain_verdict を
        除いた中身. 段をつないだ結果でなければそのまま
    """
    if not isinstance(meta.get("chain"), dict):
        return meta
    started = checked_time()
    meta = replaced_verdict(
        meta, current_chain_verdict(meta, store), started
    )

    return meta


def checked_time() -> str:
    """
    判定を決め始める前の時刻を, written_at の形で返す関数

    Parameters
    ----------
    None

    Returns
    ----------
    text: str
        時刻帯の付いた ISO 8601 の文字列 (created_at と同じ形)
    """
    text = datetime.datetime.now().astimezone().isoformat()

    return text


def replaced_verdict(
    meta: dict[str, Any], found: Optional[dict[str, Any]], started: str
) -> dict[str, Any]:
    """
    中身の chain_verdict だけを, 確かめた時刻を添えたコピーに入れ替える関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    found: Optional[dict[str, Any]]
        書いた時刻を除いたコピー (None なら chain_verdict を消す)
    started: str
        判定を決め始める前の時刻 (checked_time. written_at に入れる)

    Returns
    ----------
    meta: dict[str, Any]
        chain_verdict だけを入れ替えた中身 (他の値と並びはそのまま)
    """
    # (時刻は created_at と同じ形. 学習・評価の段階が元の実験の評価の
    # ファイルの時刻と比べる)
    if found is None:
        return {k: v for k, v in meta.items() if k != "chain_verdict"}
    stamped = {**found, "written_at": started}
    if "chain_verdict" in meta:
        return {
            k: stamped if k == "chain_verdict" else v
            for k, v in meta.items()
        }
    meta = {**meta, "chain_verdict": stamped}

    return meta


def same_verdict(stored: Any, found: Optional[dict[str, Any]]) -> bool:
    """
    result.yaml のコピーが, 今の判定と同じかを返す関数

    Parameters
    ----------
    stored: Any
        result.yaml の chain_verdict (無ければ None)
    found: Optional[dict[str, Any]]
        今の判定のコピー (current_chain_verdict)

    Returns
    ----------
    same: bool
        書いた時刻 (written_at) を除いて同じか. どちらも無ければ真
    """
    if found is None or not isinstance(stored, dict):
        return found is None and stored is None
    same = {
        k: v for k, v in stored.items() if k != "written_at"
    } == found

    return same


@contextlib.contextmanager
def writing(place: Path) -> Iterator[Path]:
    """
    新しい結果を一覧に出ない場所に書かせ, 書き終えたら一覧に出す関数

    書いている間に一覧を開いた人に, 中身の足りない結果を見せないため. 途中で
    失敗すれば, 書いた分を消す. 書いている間は, 結果を書いている印
    (WRITING) を付ける. 印を付けるときは結果の書き換えの鍵を取るので, 書き直
    しの途中なら終わるまで待つ

    Parameters
    ----------
    place: Path
        結果のディレクトリ (まだ無い)

    Returns
    ----------
    iterator: Iterator[Path]
        書いている間. 値は, 書く場所 (名前の頭に点を付けた隣のディレクトリ)
    """
    hidden = place.with_name(f".{place.name}")
    with RESULT_LOCK:
        WRITING.add(place)
    try:
        yield hidden
        hidden.rename(place)
    except BaseException:
        shutil.rmtree(hidden, ignore_errors=True)
        raise
    finally:
        WRITING.discard(place)


def keep_chain_verdict(
    place: Path, store: Optional[Store] = None,
    meta: Optional[dict[str, Any]] = None,
    decisions: Optional[dict[str, Optional[dict[str, Any]]]] = None
) -> bool:
    """
    段をつないだ結果のコピーが古ければ, chain_verdict だけを書き直す関数

    古いのは, 今の判定と違うときと, 判定が同じでも元の実験の評価のファイル
    が書いた時刻より新しいとき (stale_copy). 判定はまず鍵の外で決め (画面
    を待たせないため), 古いときだけ鍵の中で result.yaml を読み直して書く.
    推論が書いている途中の結果は飛ばす. 元の実験の判定は, 決め始めた後に
    毎回読む (前に読んだ判定を使うと, 確かめた時刻より古い評価になるため)

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    store: Optional[Store] = None
        登録の保存場所 (元の実験と推論パッケージの決め方をたどる)
    meta: Optional[dict[str, Any]] = None
        読んだ result.yaml の中身 (省くと読む)
    decisions: Optional[dict[str, Optional[dict[str, Any]]]] = None
        推論パッケージごとの決め方 (current_chain_verdict)

    Returns
    ----------
    written: bool
        書き直したか
    """
    if place in WRITING:
        return False
    if meta is None:
        meta = read_meta(place)
    if not is_chain(meta):
        return False
    # (確かめた時刻は決め始める前の時刻. 鍵を待つ間に元の実験の評価が
    # 書き換わっても, 古い評価で決めた判定に新しい時刻を付けないため)
    started = checked_time()
    found = current_chain_verdict(meta, store, None, decisions)
    if not stale_copy(meta, store, found):
        return False
    with RESULT_LOCK:
        # (鍵を待つ間に推論が書き始めたか, 結果を消されたなら書かない)
        if place in WRITING or not (place / "result.yaml").is_file():
            return False
        now = read_meta(place)
        if now != meta:
            # 鍵を待つ間に他の書き換えがあれば, その中身で決め直す (元の
            # 実験の判定は読み直す)
            started = checked_time()
            found = current_chain_verdict(now, store, None, decisions)
            if not stale_copy(now, store, found):
                return False
        write_meta(place, replaced_verdict(now, found, started))

    return True


def stale_copy(
    meta: dict[str, Any], store: Optional[Store],
    found: Optional[dict[str, Any]]
) -> bool:
    """
    result.yaml のコピーを書き直すかを返す関数

    判定が違うときと, 判定が同じでも元の実験の評価のファイルが書いた時刻
    (written_at) より新しいときに書き直す. written_at は「この時点の元の
    実験の評価で判定を確かめた時刻」なので, 確かめ直した時刻にするため

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の保存場所 (元の実験をたどる)
    found: Optional[dict[str, Any]]
        今の判定のコピー (current_chain_verdict)

    Returns
    ----------
    stale: bool
        書き直すか (判定が同じで評価も変わっていなければ偽)
    """
    stored = meta.get("chain_verdict")
    if not same_verdict(stored, found):
        return True
    if found is None or not isinstance(stored, dict):
        return False
    newest = evaluation_time(meta, store)
    if newest is None:
        return False
    # (時刻が無いか読めないコピーは, 確かめた時刻が分からないので書き直す)
    try:
        written = datetime.datetime.fromisoformat(str(stored["written_at"]))
    except (KeyError, ValueError):
        return True
    if written.tzinfo is None:
        written = written.astimezone()
    stale = newest > written.timestamp()

    return stale


def keep_on_read(
    place: Path, store: Optional[Store], meta: dict[str, Any],
    decisions: Optional[dict[str, Optional[dict[str, Any]]]] = None
) -> None:
    """
    結果を読んだときに, コピーを今の判定に保つ関数 (失敗しても止めない)

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    store: Optional[Store]
        登録の保存場所
    meta: dict[str, Any]
        読んだ result.yaml の中身
    decisions: Optional[dict[str, Optional[dict[str, Any]]]] = None
        推論パッケージごとの決め方 (current_chain_verdict)

    Returns
    ----------
    None
    """
    # 画面の応答はコピーを読まないので, 書けなくても今までどおり返す
    if not is_chain(meta):
        return
    try:
        keep_chain_verdict(place, store, meta, decisions)
    except Exception as error:
        LOGGER.warning(
            "結果 %s の判定のコピーを書き直せません: %s", place.name,
            type(error).__name__,
        )


def keep_chain_verdicts(store: Store) -> int:
    """
    全ての段をつないだ結果のコピーを, 今の判定に保つ関数

    起動の後に裏で呼ぶ. 決め直しに失敗した結果はログに残して飛ばす

    Parameters
    ----------
    store: Store
        保存場所

    Returns
    ----------
    written: int
        書き直した結果の数
    """
    decisions: dict[str, Optional[dict[str, Any]]] = {}
    written = 0
    for result_id in store.result_ids():
        try:
            written += keep_chain_verdict(
                store.results_dir / result_id, store,
                decisions=decisions,
            )
        except Exception as error:
            LOGGER.warning(
                "結果 %s の判定を決め直せません: %s", result_id,
                type(error).__name__,
            )
        # 結果ごとに他のスレッドへ譲る (画面の応答を待たせないため)
        time.sleep(0)

    return written


def start_chain_verdicts(store: Store) -> threading.Thread:
    """
    段をつないだ結果のコピーを今の判定に保つ処理を, 裏で始める関数

    Parameters
    ----------
    store: Store
        保存場所

    Returns
    ----------
    thread: threading.Thread
        始めたスレッド (起動を待たせないため, 終わりを待たないデーモン)
    """
    thread = threading.Thread(
        target=keep_chain_verdicts, args=(store,),
        name="chain-verdicts", daemon=True,
    )
    thread.start()

    return thread


def without_truth(
    meta: dict[str, Any], unread: Unread
) -> dict[str, Any]:
    """
    正解の列を予測と比べない結果にする関数

    正解と比べる所 (確認, 答え合わせ, 行動の数) は全て check_target の列を
    読むので, その列を空にして止める

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    unread: Unread
        比べられない理由

    Returns
    ----------
    meta: dict[str, Any]
        比べない理由を持つ中身
    """
    meta = {
        **meta, "check": None, "check_target": None, "has_target": False,
        "ahead_tally": None, TRUTH_UNREAD: unread._asdict(),
    }

    return meta


def refused_result(
    meta: dict[str, Any], place: Path, bundle: ml_inference.Bundle
) -> dict[str, Any]:
    """
    保存した結果を数え直す前に, 予測と正解の列が同じ書き方かを確かめる関数

    クラスの番号で保存した結果に元の値の列があると, 1 件も合わない. 元の値に
    戻せない量の予測も, 元の値の列とは単位が違う. 数え直しても同じ誤りになる
    ので, 比べない結果にする

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    place: Path
        結果のディレクトリ
    bundle: ml_inference.Bundle
        結果と同じ名前で答える推論パッケージ

    Returns
    ----------
    meta: dict[str, Any]
        比べられればそのまま. 比べられなければ without_truth の値
    """
    target = meta.get("check_target")
    if not target or not (meta.get("check") or meta.get("ahead_tally")):
        return meta
    if not rewrites_classes(bundle):
        # (書き出した分割の正解は, 予測と同じ単位)
        refused = None if meta.get("split") else rebuilt_truth(bundle)
        return meta if refused is None else without_truth(meta, refused)
    frame = read_frame(place, meta)
    if target not in frame.columns:
        return meta
    unread = refused_truth(bundle, frame[target])
    if unread is not None:
        meta = without_truth(meta, unread)

    return meta


def check_source_truth(
    meta: dict[str, Any], bundle: ml_inference.Bundle, source: Any
) -> None:
    """
    入力を読み直して正解と比べる前に, 予測と同じ書き方かを確かめる関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    bundle: ml_inference.Bundle
        結果と同じ名前で答える推論パッケージ
    source: Any
        読み直す入力 (書き出した分割は ML-Inference がクラスの名前に戻す
        ので, 確かめない)

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        正解の列を予測と比べられない場合は 400
    """
    if not rewrites_classes(bundle) or isinstance(source, dict):
        return
    frame = ml_inference.read_source(
        bundle, source, meta.get("options")
    ).frame
    target = bundle.dataset.info.get("target")
    if target not in frame.columns:
        return
    unread = refused_truth(bundle, frame[target])
    if unread is not None:
        raise HTTPException(400, f"{unread.reason}{unread.next}")


def result_words(
    bundle: ml_inference.Bundle, settings: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    保存した結果の画面で選んだ陽性クラスを, 結果の予測の名前にする関数

    Parameters
    ----------
    bundle: ml_inference.Bundle
        結果と同じ名前で答える推論パッケージ
    settings: Optional[dict[str, Any]]
        結論の決め方か意思決定

    Returns
    ----------
    settings: Optional[dict[str, Any]]
        元の値で答えた結果なら spoken の値. 番号で保存した結果の画面では番号
        から選ぶので, 値として読まずにそのまま返す
    """
    if isinstance(bundle, WordedBundle):
        settings = spoken(bundle, settings)

    return settings


def kept_bundle(
    store: Store, meta: dict[str, Any]
) -> Optional[ml_inference.Bundle]:
    """
    分類か量の結果の推論パッケージを, 登録に残っていれば読む関数

    Parameters
    ----------
    store: Store
        登録の保存場所
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    bundle: Optional[ml_inference.Bundle]
        結果と同じ名前で答える推論パッケージ (分類でも量でもない結果と,
        消したか読めない推論パッケージは None. 結論は保存した予測だけで出し
        直せる)
    """
    entry = store.find(str(meta.get("bundle_id")))
    if entry is None or meta.get("task") not in (
        "classification", "regression", "forecasting"
    ):
        return None
    try:
        bundle = same_words(read_bundle(str(entry["path"])), meta)
    except (OSError, *USER_ERRORS):
        return None

    return bundle


def same_row_check(meta: dict[str, Any]) -> bool:
    """
    結果が, 同じ行の正解の列と予測を比べる確認を持つかを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    same: bool
        確認を数えた結果で, 何期も先や何期先の予測でないか (何期先の
        答えは同じ行の正解と比べない)
    """
    same = bool(
        "check" in meta and meta.get("check_target")
        and not meta.get("forecast") and not ahead_of(meta)
        and not chain_ahead(meta)
    )

    return same


def rechecked(meta: dict[str, Any], frame: pd.DataFrame) -> dict[str, Any]:
    """
    正解の列と比べた確認を, 今の判断と行動で数え直した中身を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (decision は今の意思決定)
    frame: pd.DataFrame
        今の結論の判断と意思決定の行動を持つ予測の表

    Returns
    ----------
    meta: dict[str, Any]
        check を数え直した中身 (同じ行の正解と比べない結果はそのまま)
    """
    if not same_row_check(meta):
        return meta
    meta = {**meta, "check": result_check(
        frame, str(meta["check_target"]), str(meta.get("task")),
        meta.get("decision"), meta.get("rivals"),
    )}

    return meta


def trial_actions(
    meta: dict[str, Any], decided: dict[str, Any], frame: pd.DataFrame
) -> Optional[dict[str, int]]:
    """
    試した決め方の行動を, 正解の列と比べて数える関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    decided: dict[str, Any]
        試した意思決定の結果
    frame: pd.DataFrame
        試した決め方の行動を持つ予測の表

    Returns
    ----------
    actions: Optional[dict[str, int]]
        check の actions と同じ形の数 (分類でないか, 比べられなければ
        None)
    """
    if not same_row_check(meta) or meta.get("task") != "classification":
        return None
    positive = acting_positive(decided)
    if positive is None:
        return None
    actions = action_check(frame, str(meta["check_target"]), positive)

    return actions


def decide_into(
    place: Path, meta: dict[str, Any], bundle: ml_inference.Bundle,
    decision: Optional[dict[str, Any]], store: Optional[Store] = None
) -> None:
    """
    保存した予測から意思決定をし直し, 結果を書き換える関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身
    bundle: ml_inference.Bundle
        結果の推論パッケージ (予測誤差を使う)
    decision: Optional[dict[str, Any]]
        意思決定の決め方 (None で意思決定を外す)
    store: Optional[Store] = None
        登録の保存場所 (段をつないだ結果に判定をコピーするとき, 元の実験をたどる.
        省くと, 推論したときの推論パッケージの場所だけでたどる)

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        決め方にエラーがある場合
    """
    # 前の意思決定が足した列を除いた予測から決め直す (たどり直しの結果は
    # 古くなる)
    frame = read_frame(place, meta).drop(
        columns=decision_columns(meta), errors="ignore"
    )
    meta = {**meta, "backtest": None}
    if decision:
        decided = ml_inference.decide(bundle, frame, decision)
        frame = decided.pop("frame")
        meta["decision"] = decided
    else:
        meta["decision"] = None
    # 行動が変わるので, 正解の列と比べた行動の数も数え直す
    meta = with_chain_verdict(
        with_tally(rechecked(meta, frame), frame), store
    )
    temporary = place / f".writing-{uuid.uuid4().hex[:8]}"
    try:
        ml_inference.write_result({**meta, "frame": frame}, temporary)
        for name in ("predictions.csv", "result.yaml"):
            os.replace(temporary / name, place / name)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def trial_decision(
    place: Path, meta: dict[str, Any], bundle: ml_inference.Bundle,
    decision: dict[str, Any]
) -> tuple[dict[str, Any], pd.DataFrame, Optional[dict[str, Any]]]:
    """
    決め方を変えたときの意思決定を, 結果を書き換えずに求める関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身
    bundle: ml_inference.Bundle
        結果の推論パッケージ (予測誤差を使う)
    decision: dict[str, Any]
        意思決定の決め方

    Returns
    ----------
    found: tuple[dict[str, Any], pd.DataFrame, Optional[dict[str, Any]]]
        意思決定の結果 (decision, summary, sentences, notes. 行ごとの表は
        含めない), 試した決め方の行動を持つ予測の表, 試した前提の行動で
        数え直した答え合わせ (できなければ None)

    Raises
    ----------
    ValueError
        決め方にエラーがある場合
    """
    # decide_into と同じく, 前の意思決定が足した列を除いた予測から決める
    frame = read_frame(place, meta).drop(
        columns=decision_columns(meta), errors="ignore"
    )
    decided: dict[str, Any] = ml_inference.decide(bundle, frame, decision)
    tried: pd.DataFrame = decided.pop("frame")

    # 答え合わせは decide_into と同じ数え方で, 試した前提の行動で数え直す
    # (損の重さを替えても, 見逃しと空振りに数える日は変わらない)
    counted = ahead_tally(tried, {**meta, "decision": decided})
    found = (decided, tried, counted[0] if counted else None)

    return found


class NewerResult(ValueError):
    """
    知らない新しいバージョンの結果を読んだ場合のエラー
    """


def read_meta(place: Path) -> dict[str, Any]:
    """
    結果の result.yaml を読む関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ

    Returns
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    """
    meta = yaml.safe_load((place / "result.yaml").read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError(f"{place.name} の result.yaml が壊れています。")
    # 知らない新しいバージョンの結果は読み違えずに停止
    version = meta.get("format_version")
    version = 1 if version is None else version
    newest = ml_inference.RESULT_FORMAT_VERSION
    if not isinstance(version, int) or version > newest:
        raise NewerResult(
            f"format_version {version} の結果は推論の段階の ML-Inference "
            f"(結果の形のバージョン {newest} まで) では読めません。"
            "推論の段階の ML-Inference を新しくしてください。"
        )

    return meta


def read_frame(place: Path, meta: dict[str, Any]) -> pd.DataFrame:
    """
    結果の予測の表を読む関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身 (タスク, 出力の形, 残した列の型で, 型を渡す列を
        決める)

    Returns
    ----------
    frame: pd.DataFrame
        予測と判断の表 (状態, 理由と判断の空は空の文字. 文の出力の予測
        した行の空の文と番号も空の文字)
    """
    # column_types より強く当てる型. 画面の都合: 状態, 理由, 判断は文字
    # (空を空の文字で出すため), 表の出力の種類の列は文字 (欠けた行の有無に
    # 依らず種類の値を文字で出すため), 群分けの文字の元の列は文字 (推論した
    # ときの値のまま出すため). 引く都合: ランキングのユーザーと品物は文字 (番号の
    # 表と同じく文字にして引くため). 結論の都合: 分類の予測は文字 (数字の
    # クラスも, 決め方のクラスの名前と合わせるため. 文の出力は下)
    text = meta.get("output_form") == "text"
    override: dict[str, str] = {
        "status": "text", "reason": "text", "decision": "text"
    }
    if meta.get("task") == "classification" and not text:
        override["prediction"] = "text"
    if meta.get("output_form") == "ranking":
        override.update(user="text", item="text")
    columns = meta.get("table_columns") or []
    for column in columns:
        if column.get("type") == "category":
            override[str(column["name"])] = "text"
    if meta.get("output_form") == "cluster":
        for name in (meta.get("grouping") or {}).get("texts") or []:
            override[str(name)] = "text"

    # バージョン 1 と 2 の補い: column_types に無い列だけに, このアプリが結果に
    # 残した型を当てる (バージョン 1 と 2 の結果は列の型を持たないため)
    fallback: dict[str, str] = {}
    for column in columns:
        if column.get("type") != "category" and column.get("integer"):
            fallback[str(column["name"])] = "integer"
    if meta.get("output_form") == "ranking":
        fallback["rank"] = "integer"
    if meta.get("output_form") == "cluster":
        fallback["group"] = "integer"

    # バージョンの補い: 文の出力の予測は文字 (古い文の結果は tokens の列を
    # 持たないので, 出力の形で補う. 全ての行が番号 1 つでも数にしないように)
    if text:
        override["prediction"] = "text"

    # 表は read_result で 1 回だけ読む (読み方の決まりを 2 か所に持たない
    # ため)
    frame: pd.DataFrame = ml_inference.read_result(
        place, override_types=override, fallback_types=fallback
    )["frame"]

    # バージョンの補い: 古い文の結果の予測した行の空の文は, 欠損と分けて空の
    # 文字に
    if (text and "tokens" not in frame.columns
            and "prediction" in frame.columns and "status" in frame.columns):
        frame["prediction"] = frame["prediction"].astype(object)
        done = frame["status"] == ml_inference.OK
        frame.loc[done & frame["prediction"].isna(), "prediction"] = ""
    for name in ("status", "reason", "decision"):
        if name in frame.columns:
            frame[name] = frame[name].astype(object).fillna("").astype(str)

    return frame


def readable_result_bundle(
    meta: dict[str, Any], store: Optional[Store]
) -> Optional[ml_inference.Bundle]:
    """
    結果の推論に使った推論パッケージを, 読めるときだけ読む関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (bundle_id は推論パッケージの id)
    store: Optional[Store]
        登録の保存場所

    Returns
    ----------
    bundle: Optional[ml_inference.Bundle]
        推論パッケージ (登録から外したか, 読めなければ None)
    """
    entry = None if store is None else store.find(str(meta.get("bundle_id")))
    try:
        bundle = None if entry is None else read_bundle(str(entry["path"]))
    except (OSError, *USER_ERRORS):
        bundle = None

    return bundle


def input_dtype(
    meta: dict[str, Any], store: Optional[Store]
) -> Optional[str]:
    """
    数値の配列の結果の, 入力の配列の値の型を返す関数

    結果の表の入力の最小, 最大, 平均は, 複素数の配列では大きさの値なので,
    画面の見出しで分かるようにするため

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    store: Optional[Store]
        登録の保存場所

    Returns
    ----------
    dtype: Optional[str]
        複素数の配列なら complex64. 実数の配列, 他の結果, 推論パッケージを
        読めない結果は None
    """
    if meta.get("output_form") != "array":
        return None
    bundle = readable_result_bundle(meta, store)
    arrays = {} if bundle is None else bundle.dataset.info.get("arrays") or {}
    dtype: Optional[str] = (arrays.get("input") or {}).get("dtype")

    return dtype


def result_view(
    result_id: str, place: Path, meta: Optional[dict[str, Any]] = None,
    store: Optional[Store] = None
) -> dict[str, Any]:
    """
    結果のまとめを返す関数

    Parameters
    ----------
    result_id: str
        結果の id
    place: Path
        結果のディレクトリ
    meta: Optional[dict[str, Any]] = None
        読んだ result.yaml の中身 (省くと読む)
    store: Optional[Store] = None
        登録の保存場所 (推論パッケージの元の実験をたどる. 省くと推論したときのパッケージの
        場所だけでたどる)

    Returns
    ----------
    view: dict[str, Any]
        id, 推論パッケージ, 入力, 時刻, タスク, クラス, 決め方, まとめ, 文, 列,
        学習に使った件で正解と比べなかった行の数 (learned_rows),
        点群の 1 点ずつの値の結果なら 1 点の値の形 (point_shape. 他は None),
        意思決定の無い結果のつないだ問題のガードレール指標
        (problem_guard), つないだ問題の言葉 (problem_terms. action, unit,
        verb, negative), つないだ問題の名前 (problem_info. id, name, pain),
        元の実験の判定 (experiment_verdict) と, それにそろえた要約 (brief),
        元の実験を作ったジョブの識別子 (job), 推論に使わなかった列を学習の
        データの列と照らし合わせたか (unused_checked)
    """
    # 表の列は先頭の行だけ読んで決める (`latest` はこのモジュールを読み
    # 込むので, 循環を避けるために関数の中で読み込む)
    from ml_provide.latest import given_told, result_brief, threshold_of
    if meta is None:
        meta = read_meta(place)
    meta = with_value_unit(meta, store)
    verdict, job = result_origin(meta, store)
    columns = list(without_errors(
        pd.read_csv(place / "predictions.csv", encoding="utf-8-sig", nrows=0),
        meta
    ))
    view = {
        "id": result_id,
        "bundle": meta.get("bundle"),
        "bundle_id": meta.get("bundle_id"),
        "source": meta.get("source"),
        "split": meta.get("split"),
        "created_at": meta.get("created_at"),
        "task": meta.get("task"),
        "classes": meta.get("classes") or [],
        "rules": meta.get("rules") or {},
        "summary": meta.get("summary"),
        "sentences": meta.get("sentences") or [],
        "overall_count": overall_count(meta),
        "origin_note": (
            meta.get("origin_note")
            or ml_inference.origin_sentence(meta.get("target_info"))
        ),
        "columns": columns,
        "kind": meta.get("kind"),
        "forecast": bool(meta.get("forecast")),
        "decision": meta.get("decision"),
        "backtest": meta.get("backtest"),
        "has_target": bool(meta.get("has_target")),
        "check": meta.get("check"),
        "check_counted": "check" in meta,
        "learned_rows": int(meta.get("learned_rows") or 0),
        "ahead": meta.get("ahead"),
        "ahead_tally": meta.get("ahead_tally"),
        "problem_guard": meta.get("problem_guard"),
        "problem_terms": meta.get("problem_terms"),
        "problem_info": meta.get("problem_info"),
        "brief": result_brief(
            place, meta, aligned_brief(
                safe_brief(meta), verdict,
                with_split_state(with_bundle_decision(meta, store), store)
            )
        ),
        "given_note": given_told(meta) or None,
        "name_note": meta.get("name_note") or None,
        "conclusion_scope": meta.get("conclusion_scope"),
        "decision_threshold": threshold_of(meta.get("decision")),
        "experiment_verdict": verdict,
        "job": job,
        "explanation": meta.get("explanation"),
        "format_version": meta.get("format_version", 1),
        "role": meta.get("role", "predict"),
        "output_form": meta.get("output_form"),
        "output_array": meta.get("output_array"),
        "point_shape": meta.get("point_shape"),
        "output_runs": meta.get("output_runs"),
        "input_dtype": input_dtype(meta, store),
        "truth_metric": truth_view(meta),
        "value_unit": meta.get("value_unit"),
        "unit_note": UNIT_NOTES.get(str(meta.get("value_unit"))),
        "column_output": is_column(meta),
        "target_info": meta.get("target_info"),
        "pretrained_warnings": meta.get("pretrained_warnings") or [],
        "licenses": meta.get("licenses") or [],
        "unused_columns": meta.get("unused_columns"),
        "copied_rows": meta.get("copied_rows"),
        "input_columns": meta.get("input_columns"),
        "unused_checked": bool(meta.get("unused_checked")),
        "horizon": meta.get("horizon"),
        "artifacts": meta.get("artifacts"),
        "table_columns": meta.get("table_columns"),
        "step_values": step_view(meta.get("step_values")),
        "ranking": meta.get("ranking"),
        "ids": meta.get("ids"),
        "grouping": meta.get("grouping"),
        "uplift": meta.get("uplift"),
        "price": meta.get("price"),
        "demand": meta.get("demand"),
        "search": meta.get("search"),
        "formula": meta.get("formula"),
        "graph_pictures": bool(meta.get("graphs")),
        "segments": meta.get("segments"),
        "written": meta.get("written"),
        "top_classes": meta.get("top_classes"),
        "chain": meta.get("chain"),
        "title": meta.get("title") or None,
        "title_hint": None,
        "title_hint_source": None,
        "options": meta.get("options"),
    }

    return view


def truth_view(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    数値の配列の結果の, 渡したデータの正解と比べたかを画面に返す形にする関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    truth: Optional[dict[str, Any]]
        ML-Inference の truth_metric のうち, 比べた件の数 (rows), 値
        (value), 比べなかった理由 (reason). 数値の配列でない結果と, 記録の
        無い結果は None
    """
    found = meta.get("truth_metric")
    if meta.get("output_form") != "array" or not isinstance(found, dict):
        return None
    truth = {
        "rows": found.get("rows"), "value": found.get("value"),
        "reason": uncompared_reason(meta),
    }

    return truth


def overall_count(meta: dict[str, Any]) -> int:
    """
    結論の文のうち, 全体の文 (まとめる列ごとの文の前まで) の数を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    count: int
        全体の文の数 (まとめる列の無い結果は全ての文)
    """
    # まとめる列を除いたまとめから作り直した文の数 (文の数での推し量りはしないこと)
    sentences = list(meta.get("sentences") or [])
    summary = meta.get("summary") or {}
    count = len(sentences)
    if not summary.get("groups"):
        return count
    try:
        head = ml_inference.summary_sentences(
            {**summary, "groups": []}, str(meta.get("task"))
        )
    except (KeyError, TypeError, ValueError):
        return count
    if sentences[:len(head)] == head:
        count = len(head)

    return count


def find_result(request: Request, result_id: str) -> Path:
    """
    結果のディレクトリを探す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id

    Returns
    ----------
    place: Path
        結果のディレクトリ

    Raises
    ----------
    HTTPException
        無い場合は 404
    """
    place, _ = find_result_meta(request, result_id)

    return place


def find_result_meta(
    request: Request, result_id: str
) -> tuple[Path, dict[str, Any]]:
    """
    結果のディレクトリを探し, result.yaml の中身と一緒に返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id

    Returns
    ----------
    place: Path
        結果のディレクトリ
    meta: dict[str, Any]
        result.yaml の中身

    Raises
    ----------
    HTTPException
        無い場合は 404, 新しいバージョンの結果は 400, 読めない場合は 500
    """
    place = get_store(request).result_dir(result_id)
    if place is None:
        raise HTTPException(404, f"結果 {result_id} が見つかりません。")
    try:
        meta = read_meta(place)
    except NewerResult as error:
        raise HTTPException(400, str(error)) from error
    except (ValueError, yaml.YAMLError) as error:
        raise HTTPException(500, str(error)) from error

    return place, meta


@router.get("/results")
def list_results(
    request: Request, bundle: Optional[str] = None,
    problem: Optional[str] = None
) -> list[dict[str, Any]]:
    """
    結果の一覧を新しい順に返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    bundle: Optional[str] = None
        推論パッケージの id で絞る
    problem: Optional[str] = None
        問題の識別子で絞る (問題の推論パッケージを単独で使った結果と,
        その問題の段をつないだ結果)

    Returns
    ----------
    results: list[dict[str, Any]]
        結果のまとめ (表の列を除く. brief は結果の画面の頭の 3 行の要約,
        decision_counts は意思決定の後の答えの数 (rows と acting. 意思決定
        が無ければ None. 結論の良し悪しは brief の verdict),
        experiment_verdict は推論パッケージの元の実験の判定. job は元の実験を作った
        ジョブの識別子. chain は段をつないだ結果の記録で, 他の結果は None.
        kind は推論パッケージの種類 (GET /bundles の description.kind.
        推論パッケージを消したか読めなければ None). `part` は推論パッケージ
        を作った段の名前. `problem` を渡さないときと, 段をつないだ結果の
        ときは None)

    Raises
    ----------
    HTTPException
        形の違う問題の識別子は 404
    """
    # 問題の推論パッケージと段の名前 (`chains` はこのモジュールを読み込む
    # ので, 循環を避けるために関数の中で読み込む)
    from ml_provide.latest import result_brief
    owned: Optional[set[str]] = None
    parts: dict[str, str] = {}
    if problem is not None:
        from ml_provide.chains import result_scope
        from ml_provide.progress import ID_PATTERN
        if not ID_PATTERN.fullmatch(problem):
            raise HTTPException(404, f"問題 {problem} が見つかりません。")
        owned, parts = result_scope(request, problem)

    # 読めない結果は飛ばす (同じ実験の判定と識別子は 1 度だけ読む. 名前の
    # 案は絞る前の全ての結果から作る)
    store = get_store(request)
    results = []
    origins: dict[str, tuple[dict[str, Any], Optional[str]]] = {}
    decisions: dict[str, Optional[dict[str, Any]]] = {}
    value_units: dict[str, Optional[str]] = {}
    entries = all_metas(store)
    hints = title_suggestions(entries, store)
    registered = {
        str(entry.get("id")): entry for entry in store.read(quarantine=False)
    }
    kinds: dict[str, Optional[str]] = {}
    for result_id, meta in entries:
        if bundle is not None and meta.get("bundle_id") != bundle:
            continue
        # 段をつないだ結果は, 記録した問題で決める (最後の段の推論パッケージ
        # が別の問題のものでもあるため). 他の結果は推論パッケージで決める
        chain = meta.get("chain")
        if owned is not None and not (
            chain.get("problem_id") == problem if isinstance(chain, dict)
            else meta.get("bundle_id") in owned
        ):
            continue
        meta = with_value_unit(meta, store, value_units)
        verdict, job = result_origin(meta, store, origins)
        bundle_id = str(meta.get("bundle_id"))
        if bundle_id not in kinds:
            kinds[bundle_id] = bundle_kind(registered.get(bundle_id))
        results.append({
            "id": result_id,
            "bundle": meta.get("bundle"),
            "bundle_id": meta.get("bundle_id"),
            "source": meta.get("source"),
            "created_at": meta.get("created_at"),
            "task": meta.get("task"),
            "summary": meta.get("summary"),
            "sentences": meta.get("sentences") or [],
            "brief": result_brief(
                store.results_dir / result_id, meta,
                aligned_brief(
                    safe_brief(meta), verdict, with_split_state(
                        with_bundle_decision(meta, store, decisions), store
                    ),
                ),
            ),
            "decision_counts": decision_counts(meta),
            "experiment_verdict": verdict,
            "job": job,
            "kind": kinds[bundle_id],
            "chain": chain,
            "part": None if chain else parts.get(bundle_id),
            "title": meta.get("title") or None,
            **hint_fields(hints.get(result_id)),
        })
        # 段をつないだ結果の判定のコピーを, 今の判定に保つ
        keep_on_read(store.results_dir / result_id, store, meta, decisions)

    return results


def bundle_kind(entry: Optional[dict[str, Any]]) -> Optional[str]:
    """
    推論パッケージの種類を返す関数

    Parameters
    ----------
    entry: Optional[dict[str, Any]]
        推論パッケージの登録 (消していれば None)

    Returns
    ----------
    kind: Optional[str]
        説明の kind (GET /bundles の description.kind と同じ値). 登録が
        無いか, 説明を読めないか, kind が文字でなければ None
    """
    # 一覧と同じ説明の読み方 (消えた推論パッケージや壊れた推論パッケージ
    # は None)
    if entry is None:
        return None
    try:
        description, _ = describe(str(entry["path"]))
    except Exception:
        return None
    kind = description.get("kind")

    return kind if isinstance(kind, str) else None


def all_metas(store: Store) -> list[tuple[str, dict[str, Any]]]:
    """
    全ての結果の result.yaml を読む関数

    Parameters
    ----------
    store: Store
        保存場所

    Returns
    ----------
    entries: list[tuple[str, dict[str, Any]]]
        結果の id と result.yaml の中身 (result_ids の順. 読めない結果は
        飛ばす)
    """
    entries = []
    for result_id in store.result_ids():
        try:
            meta = read_meta(store.results_dir / result_id)
        except (OSError, ValueError, yaml.YAMLError):
            continue
        entries.append((result_id, meta))

    return entries


def is_chain(meta: dict[str, Any]) -> bool:
    """
    結果が段をつないだ結果かを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    chained: bool
        chain の記録があるか
    """
    chained = bool(meta.get("chain"))

    return chained


def same_value(values: list[Any]) -> bool:
    """
    全ての値が同じで, 空でないかを返す関数

    Parameters
    ----------
    values: list[Any]
        値の並び

    Returns
    ----------
    same: bool
        全てが同じ空でない値か
    """
    same = values[0] is not None and all(v == values[0] for v in values)

    return same


def is_cluster(meta: dict[str, Any]) -> bool:
    """
    結果が群分けの推論パッケージの結果かを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    cluster: bool
        出力の形が群 (cluster) か
    """
    cluster = meta.get("output_form") == "cluster"

    return cluster


def has_grouping(meta: dict[str, Any]) -> bool:
    """
    群分けの結果が群の情報 (群の数) を残しているかを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    kept: bool
        grouping に群の数があるか
    """
    kept = (meta.get("grouping") or {}).get("k") is not None

    return kept


def has_far(meta: dict[str, Any]) -> bool:
    """
    結果が群の中心から遠い行の目印を持つかを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    found: bool
        群分けの結果で, 結論に遠い行の件数 (summary.far) があるか (バージョン
        16 と 17 の推論パッケージの結果)
    """
    # 予測の表の far の列は, 上限を持つ推論パッケージの結果だけが目印の列
    found = is_cluster(meta) and (
        (meta.get("summary") or {}).get("far") is not None
    )

    return found


def same_grouping(metas: list[dict[str, Any]]) -> bool:
    """
    群分けの結果の群の数, 群を作る列, 学習のときの群の要約が全て同じかを
    返す関数

    Parameters
    ----------
    metas: list[dict[str, Any]]
        result.yaml の中身の並び

    Returns
    ----------
    same: bool
        全ての結果の grouping (k, columns, learned) が同じか (群の情報を
        持たない結果は has_grouping で先に除く)
    """
    # 推論した表で文字だった列 (texts) は入力で変わるので見ない
    keys = [
        (
            (m.get("grouping") or {}).get("k"),
            (m.get("grouping") or {}).get("columns"),
            (m.get("grouping") or {}).get("learned"),
        )
        for m in metas
    ]
    same = all(key == keys[0] for key in keys)

    return same


def comparison(metas: list[dict[str, Any]]) -> dict[str, Any]:
    """
    結果どうしを比べられるかと, 何が同じかを返す関数

    Parameters
    ----------
    metas: list[dict[str, Any]]
        result.yaml の中身の並び

    Returns
    ----------
    found: dict[str, Any]
        同じもの (`basis`. `bundle` は推論パッケージ, `source` は入力のファイル),
        比べられない理由 (`reasons`), 群分けの結果どうしか (`grouping`)
    """
    # 推論パッケージは id (パッケージの id が無い古い結果はパッケージの場所), 入力は読んだ
    # ファイルの場所 (書いた文は同じ件数でも中身が違いうるので同じ入力と
    # しない. ファイルの中身が後から変わっても同じ場所なら同じ入力)
    bundles = [
        m.get("bundle_id") or (m.get("bundle") or {}).get("path")
        for m in metas
    ]
    sources = [m.get("source_path") or split_key(m) for m in metas]
    basis = [
        name for name, values in (("bundle", bundles), ("source", sources))
        if same_value(values)
    ]
    chains = [is_chain(m) for m in metas]
    if any(chains):
        return chain_comparison(metas, all(chains))
    clusters = [is_cluster(m) for m in metas]
    grouping = all(clusters)
    reasons = []
    if any(clusters) and not grouping:
        reasons.append(
            "グループ分けの結果と他の結果は比べられません。"
            "グループの要約と判断の内訳で、結論の形が違うためです。"
        )
    if not all(is_column(m) or is_cluster(m) for m in metas):
        reasons.append(
            "列の出力でない推論パッケージの結果は比べられません。"
            "判断の内訳と意思決定が無いためです。"
        )
    if len({str(m.get("task")) for m in metas}) > 1:
        reasons.append(
            "タスクの違う結果は比べられません。"
            "判断の内訳と得の意味が違うためです。"
        )
    if mixed_words(metas):
        reasons.append(MIXED_WORDS)
    if grouping:
        # 群の情報 (grouping) を残す前の結果は, 群の数, 群を作る列,
        # 学習のときの群の要約を持たないので比べない. 群の番号の意味は
        # 推論パッケージごとに違うので, 同じ入力でも違うパッケージは比べない (同じ場所に
        # 登録し直した推論パッケージは残した群で見分ける)
        if not all(has_grouping(m) for m in metas):
            reasons.append(
                "グループの情報が無い古いグループ分けの結果は比べられません "
                "(推論し直すと比べられます)。"
            )
        elif "bundle" not in basis or not same_grouping(metas):
            reasons.append(
                "違うグループ分けの推論パッケージの結果は比べられません。"
                "グループの番号とグループを作る列の意味が、"
                "推論パッケージごとに違うためです。"
                "同じグループ分けの推論パッケージの結果を選んでください。"
            )
    elif not basis:
        reasons.append(
            "推論パッケージも入力も違う結果は比べられません。"
            "違いが推論パッケージによるものか、"
            "入力によるものかを分けられないためです。"
            "同じ推論パッケージか同じ入力のファイルの結果を選んでください。"
        )
    found = {
        "basis": basis, "reasons": reasons, "grouping": grouping,
        "chain": False,
    }

    return found


def chain_comparison(
    metas: list[dict[str, Any]], every: bool
) -> dict[str, Any]:
    """
    段をつないだ結果どうしを比べられるかを返す関数

    同じ問題なら, 推論パッケージも入力も違ってよい (条件を変えて比べたい
    のが推論パッケージと入力のため. 答え合わせは結果ごとの入力の中で数える)

    Parameters
    ----------
    metas: list[dict[str, Any]]
        result.yaml の中身の並び (1 つ以上が段をつないだ結果)
    every: bool
        全てが段をつないだ結果か

    Returns
    ----------
    found: dict[str, Any]
        comparison と同じ形 (同じものは問題 `problem`)
    """
    reasons = []
    if not every:
        reasons.append(
            "段をつないだ結果と、推論パッケージだけの結果は比べられません。"
            "最終の答えと答え合わせの形が違うためです。"
        )
    elif not same_value([
        (m.get("chain") or {}).get("problem_id") for m in metas
    ]):
        reasons.append(
            "違う問題の段をつないだ結果は比べられません。"
            "同じ問題の結果を選んでください。"
        )
    if mixed_words(metas):
        reasons.append(MIXED_WORDS)
    found = {
        "basis": [] if reasons else ["problem"], "reasons": reasons,
        "grouping": False, "chain": every,
    }

    return found


@router.get("/results/compare")
def compare_results(
    request: Request, ids: str
) -> dict[str, Any]:
    """
    選んだ結果のまとめを並べ, 比べられるかを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    ids: str
        カンマで区切った結果の id

    Returns
    ----------
    view: dict[str, Any]
        結果のまとめの並び (`results`), 比べられるか (`comparable`),
        同じもの (`basis`), 比べられない理由 (`reasons`), 群分けの
        結果どうしか (`grouping`)

    Raises
    ----------
    HTTPException
        ids が長すぎるか, 選んだ数が範囲の外か, 同じ結果を 2 度選んだ
        場合は 400, 無い結果は 404
    """
    # 結果の読み込みは 1 つの結果の画面と同じ (表は読まない. result.yaml
    # は 1 つにつき 1 回)
    if len(ids) > MAX_COMPARE_IDS:
        raise HTTPException(400, "選んだ結果の id が長すぎます。")
    chosen = [part.strip() for part in ids.split(",") if part.strip()]
    if len(chosen) < 2:
        raise HTTPException(400, "比べる結果を 2 つ以上選んでください。")
    if len(chosen) > MAX_COMPARE:
        raise HTTPException(
            400, f"一度に比べられる結果は {MAX_COMPARE} つまでです。"
        )
    if len(set(chosen)) < len(chosen):
        raise HTTPException(400, "同じ結果を 2 度選んでいます。")
    found_metas = [
        find_result_meta(request, result_id) for result_id in chosen
    ]
    found = comparison([meta for _, meta in found_metas])
    store = get_store(request)
    views = [
        result_view(result_id, place, meta, store)
        for result_id, (place, meta) in zip(chosen, found_metas, strict=True)
    ]
    changes: list[dict[str, Any]] = []
    target: Optional[bool] = None
    # 段をつないだ結果の名前の案は同じ問題の全ての結果から (前の結果は
    # 選んでいないことがある). 他の結果は選んだ結果の記録だけで作る
    # (全ての結果を読まないため)
    entries = (
        all_metas(store) if found["chain"] else [
            (result_id, meta)
            for result_id, (_, meta) in zip(chosen, found_metas, strict=True)
        ]
    )
    hints = title_suggestions(entries, store, set(chosen))
    for view in views:
        view.update(hint_fields(hints.get(view["id"])))
    if found["chain"]:
        # 元の実験を残していない前の結果は, 今の登録からたどる
        for view in views:
            fill_experiments(view, store)
            fill_trained(view, lambda found: registered_trained(
                store, found
            ))
        if not found["reasons"]:
            # 学習のときの記録を残していない前の結果は, 足した記録で比べる
            changes = chain_changes(chosen, views)
            target = same_target(views)
        for view in views:
            # 表に出す目的変数と学習のデータの説明 (段ごと)
            for part in (view.get("chain") or {}).get("parts") or []:
                trained = part.get("trained")
                part["target_text"] = target_text(trained)
                part["data_text"] = data_text(trained)
    view = {
        "results": views,
        "comparable": not found["reasons"],
        "changes": changes,
        "same_target": target,
        **found,
    }

    return view


def registered_trained(
    store: Store, bundle_id: str
) -> Optional[dict[str, Any]]:
    """
    今の登録の推論パッケージから, 学習のときの記録を返す関数

    Parameters
    ----------
    store: Store
        登録の保存場所
    bundle_id: str
        推論パッケージの id

    Returns
    ----------
    trained: Optional[dict[str, Any]]
        result_names の trained_of の記録 (消したか読めない推論パッケージ
        は None)
    """
    entry = store.find(bundle_id)
    if entry is None:
        return None
    try:
        bundle = read_bundle(str(entry["path"]))
    except (OSError, *USER_ERRORS):
        return None
    trained = trained_of(
        bundle.dataset.info if bundle.dataset is not None else None
    )

    return trained


def chain_changes(
    ids: list[str], metas: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """
    選んだ段をつないだ結果を推論した順に並べ, 隣どうしの違いを返す関数

    Parameters
    ----------
    ids: list[str]
        結果の id
    metas: list[dict[str, Any]]
        result.yaml の中身 (ids と同じ順)

    Returns
    ----------
    changes: list[dict[str, Any]]
        from (前の結果の id), to (結果の id), items (違いの文)
    """
    ordered = [
        item for items in chain_order(
            list(zip(ids, metas, strict=True))
        ).values() for item in items
    ]
    changes = [
        {
            "from": before[0], "to": after[0],
            "items": changes_between(before[1], after[1]),
        }
        for before, after in zip(ordered, ordered[1:], strict=False)
    ]

    return changes


@router.get("/results/{result_id}")
def get_result(request: Request, result_id: str) -> dict[str, Any]:
    """
    結果のまとめを返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id

    Returns
    ----------
    view: dict[str, Any]
        結果のまとめ
    """
    store = get_store(request)
    place, meta = find_result_meta(request, result_id)
    view = result_view(result_id, place, meta, store)
    # 段をつないだ結果の判定のコピーを, 今の判定に保つ
    keep_on_read(place, store, meta)
    if not meta.get("title"):
        # 前の結果との違いは段をつないだ結果だけなので, 他の結果は自分の
        # 記録だけで案を作る (全ての結果を読まないため)
        entries = (
            all_metas(store) if is_chain(meta) else [(result_id, meta)]
        )
        hint = title_suggestions(entries, store, {result_id}).get(result_id)
        view.update(hint_fields(hint))

    return view


def hint_fields(hint: Optional[dict[str, str]]) -> dict[str, Optional[str]]:
    """
    名前の案を結果のまとめの項目にする関数

    Parameters
    ----------
    hint: Optional[dict[str, str]]
        title_suggestions の 1 つの結果の案 (無ければ None)

    Returns
    ----------
    fields: dict[str, Optional[str]]
        名前の案 title_hint と, 案の出どころ title_hint_source (学習・評価の
        段階で実験に付けた名前なら experiment, 前の結果との違いなら
        changes). 案が無ければどちらも None
    """
    fields = {
        "title_hint": None if hint is None else hint["text"],
        "title_hint_source": None if hint is None else hint["source"],
    }

    return fields


@router.put("/results/{result_id}/title")
def put_title(
    request: Request, result_id: str, body: TitleRequest
) -> dict[str, Any]:
    """
    結果に名前を付ける関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    body: TitleRequest
        名前 (空なら名前を消す)

    Returns
    ----------
    saved: dict[str, Any]
        id と整えた名前 (title. 消したら None)

    Raises
    ----------
    HTTPException
        整えた名前が長すぎる場合は 400
    """
    # 名前は結果と同じ記録 (result.yaml) に置く
    title = clean_title(body.title)
    if len(title) > MAX_TITLE:
        raise HTTPException(
            400, f"名前は {MAX_TITLE} 文字までにしてください。"
        )
    place = find_result(request, result_id)
    with RESULT_LOCK:
        # (鍵を待つ間に結果を消された場合は, 見つからない結果と同じ 404)
        try:
            meta = read_meta(place)
            if title:
                meta["title"] = title
            else:
                meta.pop("title", None)
            write_meta(place, meta)
        except FileNotFoundError as error:
            raise HTTPException(
                404, f"結果 {result_id} が見つかりません。"
            ) from error
    saved = {"id": result_id, "title": title or None}

    return saved


def sorted_rows(
    frame: pd.DataFrame, key: str, descending: bool
) -> pd.DataFrame:
    """
    予測の表を 1 つの列で並べ替える関数

    同じ値の行は行の位置の順のまま. 欠けた値は最後に置く

    Parameters
    ----------
    frame: pd.DataFrame
        予測の表
    key: str
        並べ替える列の名前
    descending: bool
        大きい順か

    Returns
    ----------
    ordered: pd.DataFrame
        並べ替えた表

    Raises
    ----------
    HTTPException
        表に無い列か, 数と文字が混ざって並べられない列の場合は 400
    """
    # 安定な並べ替えで, 同じ値の行の順を保つ
    if key not in frame.columns:
        raise HTTPException(400, f"並べ替える列「{key}」が結果にありません。")
    try:
        ordered = frame.sort_values(
            key, ascending=not descending, na_position="last",
            kind="mergesort"
        )
    except TypeError as error:
        raise HTTPException(
            400, f"列「{key}」は数と文字が混ざっているので並べ替えられません。"
        ) from error

    return ordered


@router.get("/results/{result_id}/rows")
def get_rows(
    request: Request, result_id: str,
    offset: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=MAX_ROWS),
    status: Optional[str] = None, decision: Optional[str] = None,
    group: Optional[int] = Query(None, ge=0),
    far: Optional[bool] = None,
    row: Optional[int] = Query(None, ge=0),
    action: Optional[bool] = None, sort: Optional[str] = None,
    descending: bool = True, steps: bool = False
) -> dict[str, Any]:
    """
    予測の表の一部を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    offset: int = Query(0, ge=0)
        先頭から飛ばす行の数
    limit: int = Query(50, ge=1, le=MAX_ROWS)
        返す行の数
    status: Optional[str] = None
        ok か skipped で絞る
    decision: Optional[str] = None
        判断で絞る
    group: Optional[int] = Query(None, ge=0)
        群の番号で絞る (群分けの結果だけ)
    far: Optional[bool] = None
        群の中心から遠い行 (True) か遠くない行 (False) に絞る (群の中心
        から遠い行の上限を持つ群分けの結果だけ)
    row: Optional[int] = Query(None, ge=0)
        行の位置 (index) で 1 行だけに絞る
    action: Optional[bool] = None
        結論が行動すると決めた行 (True) か, 決めて行動しない行 (False) に
        絞る (意思決定のある結果だけ)
    sort: Optional[str] = None
        並べ替える列の名前. 渡さないときは, action を渡したら結論の判断に
        使った値の列 (score_column), action を渡さなければ行の位置の順
    descending: bool = True
        大きい順に並べるか (欠けた値は最後)
    steps: bool = False
        何歩分かの操作の結果で, 1 歩ずつの操作の列も返すか

    Returns
    ----------
    rows: dict[str, Any]
        total (絞った後の行の数), offset, columns, rows (行の位置 index
        付き), sort (並べ替えた列. 行の位置の順なら None), descending
        (大きい順か. 行の位置の順なら None), title_column (行の題に使う列.
        無ければ None), titles (rows と同じ順の題), talks (rows と同じ順の,
        言語モデルに渡した会話. given_talks)

    Raises
    ----------
    HTTPException
        群分けでない結果に群の番号を渡した場合, 遠い行の上限を持たない
        結果に遠さを渡した場合, 意思決定の無い結果に行動を渡した場合, 表に
        無い列か並べられない列で並べ替える場合と, 何歩分かの操作の配列を読
        めない場合は 400
    """
    # 絞ってから切り出す
    # 行の位置の列 (同じ名前の元の列は名前を変えて残す)
    place, meta = find_result_meta(request, result_id)
    meta = with_value_unit(meta, get_store(request))
    if group is not None and meta.get("output_form") != "cluster":
        raise HTTPException(400, "グループで絞れるのはグループ分けの結果だけです。")
    if far is not None and not has_far(meta):
        raise HTTPException(
            400, "遠さで絞れるのはグループの中心から遠い行の上限があるグループ分けの"
            "結果だけです。"
        )
    frame = without_errors(read_frame(place, meta), meta)
    if action is not None and "action" not in frame.columns:
        raise HTTPException(
            400, "行動で絞れるのは、何をするかを決めた結果だけです。"
        )
    if "index" in frame.columns:
        frame = frame.rename(columns={"index": "index (入力)"})
    # (列の多い表 (種類ごとの確率) は, 読んだ表が断片なのでまとめてから)
    frame = frame.copy()
    frame.insert(0, "index", range(len(frame)))
    # 題の列は絞る前の表の先頭の行で決める (ページや絞り方で題が変わらない
    # ように)
    titled = title_column(
        frame, meta, OWN_COLUMNS | {"index (入力)"}
    )
    if status:
        frame = frame[frame["status"] == status]
    if decision is not None and "decision" in frame.columns:
        frame = frame[frame["decision"] == decision]
    if group is not None:
        frame = frame[frame["group"] == group]
    if far is not None:
        frame = frame[frame["far"].fillna(False).astype(bool) == far]
    if row is not None:
        frame = frame[frame["index"] == row]
    if action is not None:
        flags = acting_flags(frame["action"])
        frame = frame[flags if action else ~flags & frame["action"].notna()]
    key = sort if sort is not None else (
        score_column(meta, frame.columns) if action is not None else None
    )
    if key is not None:
        frame = sorted_rows(frame, key, descending)
    part = frame.iloc[offset:offset + limit]
    if steps and meta.get("step_values"):
        try:
            part = with_steps(place, part, meta["step_values"])
        except ValueError as error:
            raise user_error(error) from error
    records = json.loads(part.to_json(orient="records", force_ascii=False))
    titles = (
        [title_text(value) for value in part[titled]]
        if titled is not None else [None] * len(part)
    )
    rows = {
        "total": int(len(frame)),
        "offset": offset,
        "columns": list(part.columns),
        "rows": records,
        "sort": key,
        "descending": descending if key is not None else None,
        "title_column": titled,
        "titles": titles,
        "talks": given_talks(meta, part),
    }

    return rows


@router.get("/results/{result_id}/representatives")
def get_representatives(
    request: Request, result_id: str,
    count: int = Query(ge=1, le=MAX_REPRESENTATIVES)
) -> dict[str, Any]:
    """
    群分けの結果の, 群ごとの代表の行を件数を変えて求める関数 (結果には
    残さない)

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    count: int = Query(ge=1, le=MAX_REPRESENTATIVES)
        群ごとの代表の行の件数の上限

    Returns
    ----------
    representatives: dict[str, Any]
        count と groups (ML-Inference の group_representatives の並び)

    Raises
    ----------
    HTTPException
        群分けでない結果の場合と, 推論パッケージが登録されていないか読めない場合は
        400
    """
    # 群を作る列は推論パッケージから読むので, 登録したパッケージで求める
    place = find_result(request, result_id)
    meta = read_meta(place)
    if meta.get("output_form") != "cluster":
        raise HTTPException(400, "代表の行はグループ分けの結果だけで求めます。")
    entry = get_store(request).find(str(meta.get("bundle_id")))
    if entry is None:
        raise HTTPException(
            400, "推論パッケージが登録されていないので、代表の行の件数を変えられません。"
        )
    try:
        bundle = open_bundle(str(entry["path"]))
    except (OSError, *USER_ERRORS) as error:
        raise bundle_error(str(entry["path"]), error) from error
    frame = read_frame(place, meta)
    try:
        groups = ml_inference.group_representatives(bundle, frame, count)
    except USER_ERRORS as error:
        raise user_error(error) from error
    representatives = {"count": count, "groups": groups}

    return representatives


# 配列の見本を同時に作る数 (大きな配列でメモリを使い切らないための上限)
PREVIEW_SLOTS = threading.Semaphore(2)


def artifact_file(place: Path, row: int) -> Path:
    """
    結果の行の位置の配列か音声のファイルを返す関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    row: int
        行の位置

    Returns
    ----------
    path: Path
        配列 (.npy) か音声 (.wav) のファイル (結果のディレクトリの中)

    Raises
    ----------
    HTTPException
        配列か音声の出力の結果でない場合, 行が無い場合, 推論しなかった
        行の場合は 404
    """
    # 配列の記録の無い結果 (バージョン 1) は読まずに断り, 他は read_result で
    # バージョンを確かめ, artifact_path で結果の中に解決
    meta = read_meta(place)
    artifacts = meta.get("artifacts") or {}
    if not artifacts.get("form"):
        raise HTTPException(404, "この結果には配列の出力がありません。")
    # 数値の配列の結果の画面では, 1 行を「件」と呼ぶ
    word = "件" if meta.get("output_form") == "array" else "行"
    try:
        result = ml_inference.read_result(place)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise HTTPException(400, str(error)) from error
    frame = result["frame"]
    if "artifact" not in frame.columns:
        raise HTTPException(404, "この結果には配列の出力がありません。")
    if row >= len(frame):
        raise HTTPException(404, f"{word} {row} が見つかりません。")
    relative = str(frame["artifact"].iloc[row] or "")
    if not relative:
        what = "音声" if artifacts.get("format") == "wav" else "配列"
        raise HTTPException(
            404, f"この{word}は推論していないので{what}がありません。"
        )
    try:
        path: Path = ml_inference.artifact_path(place, relative)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    if not path.is_file():
        raise HTTPException(404, f"ファイル {relative} が見つかりません。")

    return path


def open_artifact(path: Path) -> np.ndarray:
    """
    結果の配列を, 画面で見せるために開く関数

    pickle を読まずに mmap で開く. 大きすぎる配列と数でない型は断る (ファイルは受け取
    れる)

    Parameters
    ----------
    path: Path
        配列のファイル (.npy)

    Returns
    ----------
    array: np.ndarray
        配列

    Raises
    ----------
    HTTPException
        読めない場合と, 見せられない配列の場合は 400
    """
    try:
        array: np.ndarray = np.load(path, mmap_mode="r", allow_pickle=False)
    except OSError as error:
        # 無いファイルや権限は OS の文のまま
        raise HTTPException(
            400, f"配列を読めません: {inner(error)}。"
        ) from error
    except ValueError as error:
        # numpy の英語の文は出さず, 考えられる理由を挙げる
        raise HTTPException(
            400, "配列を読めません。ファイルが壊れているか、pickle を使う"
            "オブジェクトの配列である可能性があります。ファイルを手元で"
            "開いて中身を確認してください。"
        ) from error
    problem = dtype_problem(array)
    if problem is not None:
        raise HTTPException(400, problem)
    if array.size > PREVIEW_LIMIT:
        raise HTTPException(
            400, f"配列が大きい ({array.size:,} 個の値) ので見せません。"
            ".npy を落として見てください。"
        )

    return array


@router.get("/results/{result_id}/artifacts/{row}")
def get_artifact(
    request: Request, result_id: str, row: int = FastPath(ge=0)
) -> dict[str, Any]:
    """
    配列の出力の結果の, 行の位置の配列の見本を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    row: int = FastPath(ge=0)
        行の位置

    Returns
    ----------
    preview: dict[str, Any]
        row, file (配列のファイルの名前), name (件の場所か名前. 無ければ
        None) と配列の見本. 音声の結果は, wav の頭から読んだ形と秒と, 1 つず
        つ聞くチャンネル (wave_preview), 計算に使った入力の音声の場所 input
        (聞けなければ None) と聞けない理由 input_note と, 割れないように小さく
        した倍率 gain (そのままなら None)
    """
    # 音声の結果は wav の頭だけの読み込み (numpy の配列としては開かず, 画面
    # が wav をそのまま鳴らす). 入力の音声は推論したデータの場所の中だけ
    place, meta = find_result_meta(request, result_id)
    path = artifact_file(place, row)
    artifacts = meta.get("artifacts") or {}
    try:
        frame = ml_inference.read_result(place)["frame"]
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise HTTPException(400, str(error)) from error
    named = {"row": row, "file": path.name, "name": item_name(frame, row)}
    if artifacts.get("format") == "wav":
        try:
            shown_audio = wave_preview(path, artifacts.get("tracks"))
        except (OSError, ValueError) as error:
            raise HTTPException(
                400, f"音声を読めません: {inner(error)}。"
            ) from error
        partner = used_partner(readable_result_bundle(
            meta, get_store(request)
        ))
        found, note = input_audio(meta, frame, row, partner)
        audio_preview = {
            **named, **shown_audio,
            "input": None if found is None else part_label(cell_text(
                frame, (partner or {}).get("column", "path"), row
            )),
            "input_note": note, "gain": sound_gain(meta, frame, row),
        }
        return audio_preview
    # 間引いた分だけの読み込み. 画像は, 結果のほかの件と比べられる明るさにする
    form = str(artifacts.get("form"))
    shade = result_shade(place, meta, get_store(request))
    with PREVIEW_SLOTS:
        array = open_artifact(path)
        try:
            shown = array_preview(array, form)
            if shade is not None and picture_channels(array.shape):
                shown.update(picture_view(array, shade))
        except (ValueError, TypeError) as error:
            raise HTTPException(
                400, f"配列を見せる形にできません: {inner(error)}。"
            ) from error
    preview = {**named, **shown}

    return preview


@router.get("/results/{result_id}/arrays/{row}")
def get_result_arrays(
    request: Request, result_id: str, row: int = FastPath(ge=0),
    side: Literal["input", "output"] = "output",
    channel: int = Query(0, ge=0),
    picked: Optional[str] = Query(None, alias="slice")
) -> dict[str, Any]:
    """
    数値の配列か音声の結果の, 行の位置の入力か, 正解と予測と差を返す関数

    入力と出力は, チャンネルと空間の軸が違うことがあるので, 切り口を別々に
    選べるように分けて返す

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    row: int = FastPath(ge=0)
        行の位置
    side: Literal["input", "output"] = "output"
        入力か, 出力 (正解, 予測, 差)
    channel: int = Query(0, ge=0)
        見せるチャンネルの番号
    picked: Optional[str] = Query(None, alias="slice")
        空間が 3 次元以上のとき, 見せる 2 軸より前の軸の位置 (3,0 など)

    Returns
    ----------
    view: dict[str, Any]
        row, name (件の場所か名前. 無ければ None) と, input_view か
        output_view (音声の結果では sound_view) の値

    Raises
    ----------
    HTTPException
        数値の配列か音声の結果でない場合, 行が無い場合, 推論しなかった行の場合
        は 404. チャンネルか切り口が配列に合わない場合は 400
    """
    place, meta = find_result_meta(request, result_id)
    if meta.get("output_form") not in ("array", "audio"):
        raise HTTPException(
            404, "この結果は、数値の配列か音声の結果ではありません。"
        )
    path = artifact_file(place, row)
    store = get_store(request)
    meta = with_value_unit(meta, store)
    bundle = readable_result_bundle(meta, store)
    with PREVIEW_SLOTS:
        try:
            frame = ml_inference.read_result(place)["frame"]
            cut = parse_slice(picked)
            if side == "input":
                shown = input_view(meta, frame, row, bundle, channel, cut)
            elif meta["output_form"] == "audio":
                shown = sound_view(path, meta, channel)
            else:
                raw = np.load(path, allow_pickle=False)
                shown = output_view(
                    meta, frame, row, bundle, raw, channel, cut
                )
        except (OSError, ValueError, yaml.YAMLError) as error:
            raise HTTPException(
                400, f"配列を見せられません: {inner(error)}"
            ) from error
    view = {"row": row, "name": item_name(frame, row), **shown}

    return view


@router.get("/results/{result_id}/points/{row}")
def get_result_points(
    request: Request, result_id: str, row: int = FastPath(ge=0),
    part: Optional[int] = Query(None, ge=0),
    side: Literal["prediction", "target", "diff"] = "prediction"
) -> dict[str, Any]:
    """
    点群の 1 点ずつの値を求めた結果の, 行の位置の点の位置と値を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    row: int = FastPath(ge=0)
        行の位置
    part: Optional[int] = Query(None, ge=0)
        1 点の値が 2 つ以上のときに, 色分けに使う値の番号 (省略は, 二乗の和の平方根)
    side: Literal["prediction", "target", "diff"] = "prediction"
        色にするもの (求めた値, 正解, 求めた値と正解の差)

    Returns
    ----------
    view: dict[str, Any]
        row, name (件の場所か名前. 無ければ None) と, point_view の値

    Raises
    ----------
    HTTPException
        点ごとの値の結果でない場合, 行が無い場合, 推論しなかった行の場合は 404. 値の
        番号が範囲の外の場合と, 正解の無い結果で正解か差を選んだ場合は 400
    """
    place, meta = find_result_meta(request, result_id)
    if meta.get("point_shape") is None:
        raise HTTPException(
            404, "この結果は、点群の点ごとの値の結果ではありません。"
        )
    path = artifact_file(place, row)
    bundle = readable_result_bundle(meta, get_store(request))
    with PREVIEW_SLOTS:
        try:
            raw = np.load(path, allow_pickle=False)
            frame = ml_inference.read_result(place)["frame"]
            shown = point_view(
                meta, frame, row, bundle, raw, part, side
            )
        except (OSError, ValueError, yaml.YAMLError) as error:
            raise HTTPException(
                400, f"点ごとの値を見せられません: {inner(error)}"
            ) from error
    view = {"row": row, "name": item_name(frame, row), **shown}

    return view


@router.get("/results/{result_id}/artifacts/{row}/file")
def get_artifact_file(
    request: Request, result_id: str, row: int = FastPath(ge=0),
    channel: Optional[int] = Query(None, ge=0)
) -> FileResponse:
    """
    配列か音声の出力の結果の, 行の位置のファイル (.npy か .wav) を返す関数

    音声は画面の audio の要素がそのまま鳴らせるように, 種類を audio/wav に
    する (落としたときの名前も .wav)

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    row: int = FastPath(ge=0)
        行の位置
    channel: Optional[int] = Query(None, ge=0)
        音声のチャンネルを 1 つだけ聞くときの番号 (省略は全て)

    Returns
    ----------
    response: FileResponse
        .npy か .wav のファイル

    Raises
    ----------
    HTTPException
        音声でない結果のチャンネルか, 無いチャンネルを渡された場合は 400
    """
    place, meta = find_result_meta(request, result_id)
    path = artifact_file(place, row)
    wav = (meta.get("artifacts") or {}).get("format") == "wav"
    if channel is not None:
        if not wav:
            raise HTTPException(
                400, "チャンネルを 1 つだけ取り出せるのは、音声の結果だけです。"
            )
        try:
            made = one_channel(path, channel)
        except (OSError, ValueError) as error:
            raise HTTPException(
                400, f"音声を取り出せません: {inner(error)}。"
            ) from error
        part = FileResponse(
            made, media_type="audio/wav",
            filename=f"{result_id}-{row:06d}-{channel + 1}.wav",
            background=BackgroundTask(made.unlink, missing_ok=True)
        )
        return part
    response = FileResponse(
        path, media_type="audio/wav" if wav else "application/octet-stream",
        filename=f"{result_id}-{row:06d}.{'wav' if wav else 'npy'}"
    )

    return response


@router.get("/results/{result_id}/runs/{index}/file")
def get_run_file(
    request: Request, result_id: str, index: int = FastPath(ge=0),
    channel: Optional[int] = Query(None, ge=0)
) -> FileResponse:
    """
    時刻ごとに分けた配列の結果の, 1 回の計算の予測を, 渡したファイルと同じ,
    時刻を先頭の軸に並べた 1 つの .npy で返す関数. 区間に分けた録音の結果では, 録音
    と同じ長さの 1 つの .wav で返す

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    index: int = FastPath(ge=0)
        計算か録音の番号 (結果の output_runs の位置)
    channel: Optional[int] = Query(None, ge=0)
        録音のチャンネルを 1 つだけ聞くときの番号 (省略は全て)

    Returns
    ----------
    response: FileResponse
        .npy のファイル (推論できなかった時刻の値は NaN) か, .wav のファイル (推
        論できなかった区間は無音)

    Raises
    ----------
    HTTPException
        計算か録音が無い場合は 404. 予測のファイルを読めない場合と, 推論できた時刻
        か区間が無い場合は 400 (理由の文)
    """
    place, meta = find_result_meta(request, result_id)
    if (meta.get("artifacts") or {}).get("format") == "wav":
        try:
            result, name = recording_of(place, index)
            sound = joined_sound(place, result, index, channel)
        except (OSError, ValueError, yaml.YAMLError) as error:
            raise HTTPException(
                400, f"録音ごとの音声を作れません: {inner(error)}"
            ) from error
        stem = Path(name.replace("/", "_")).stem
        whole = FileResponse(
            sound, media_type="audio/wav", filename=f"{stem}.wav"
        )
        return whole
    with tempfile.NamedTemporaryFile(suffix=".npy", delete=False) as file:
        made = Path(file.name)
    try:
        result = ml_inference.read_result(place)
        runs = result.get("output_runs") or []
        if index >= len(runs):
            raise HTTPException(404, "この結果に、その計算はありません。")
        name = str(runs[index]["name"])
        ml_inference.write_run(result, name, made)
    except HTTPException:
        made.unlink(missing_ok=True)
        raise
    except (OSError, ValueError, yaml.YAMLError) as error:
        made.unlink(missing_ok=True)
        raise HTTPException(
            400, f"計算ごとの予測を作れません: {inner(error)}"
        ) from error
    response = FileResponse(
        made, media_type="application/octet-stream",
        filename=f"{name.replace('/', '_')}.npy",
        background=BackgroundTask(made.unlink, missing_ok=True)
    )

    return response


def recording_of(place: Path, index: int) -> tuple[dict[str, Any], str]:
    """
    区間に分けて推論した結果と, 録音の名前を返す関数

    Parameters
    ----------
    place: Path
        結果のディレクトリ
    index: int
        録音の番号 (結果の output_runs の位置)

    Returns
    ----------
    found: tuple[dict[str, Any], str]
        read_result の結果と, 録音の名前

    Raises
    ----------
    HTTPException
        録音が無い場合は 404
    """
    result = ml_inference.read_result(place)
    runs = result.get("output_runs") or []
    if index >= len(runs):
        raise HTTPException(404, "この結果に、その録音はありません。")

    return result, str(runs[index]["name"])


@router.get("/results/{result_id}/runs/{index}/input")
def get_run_input(
    request: Request, result_id: str, index: int = FastPath(ge=0)
) -> FileResponse:
    """
    区間に分けて推論した結果の, 渡した録音のファイルを返す関数

    つないだ出力と聞き比べるため. 結果に記録した推論したデータの場所の中の音声のファイ
    ルだけを返す

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    index: int = FastPath(ge=0)
        録音の番号 (結果の output_runs の位置)

    Returns
    ----------
    response: FileResponse
        録音のファイル (拡張子ごとの種類)

    Raises
    ----------
    HTTPException
        録音に分けた結果でない場合, 録音が無い場合, 録音が場所の中に無い場合は 404
        (理由の文)
    """
    place, meta = find_result_meta(request, result_id)
    if (meta.get("artifacts") or {}).get("format") != "wav":
        raise HTTPException(404, "この結果には入力の音声がありません。")
    try:
        result, name = recording_of(place, index)
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise HTTPException(400, str(error)) from error
    frame = result["frame"]
    row = int((frame["file"].astype(str) == name).to_numpy().argmax())
    path, note = input_audio(meta, frame, row, used_partner(
        readable_result_bundle(meta, get_store(request))
    ))
    if path is None:
        raise HTTPException(
            404, note or "計算に使った入力は音声ではありません。"
        )
    response = FileResponse(
        path, media_type=AUDIO_TYPES[path.suffix.lower()],
        filename=path.name
    )

    return response


@router.get("/results/{result_id}/inputs/{row}/file")
def get_input_file(
    request: Request, result_id: str, row: int = FastPath(ge=0)
) -> FileResponse:
    """
    音声の出力の結果の, 行の位置の入力の音声のファイルを返す関数

    出力の音声と聞き比べるため. 結果に記録した推論したデータの場所の中の
    音声のファイルだけを返す

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    row: int = FastPath(ge=0)
        行の位置

    Returns
    ----------
    response: FileResponse
        入力の音声のファイル (拡張子ごとの種類)

    Raises
    ----------
    HTTPException
        音声の出力の結果でない場合と, 行が無い場合は 404. 入力の音声が
        場所の中に無い場合は 404 (理由の文)
    """
    place, meta = find_result_meta(request, result_id)
    if (meta.get("artifacts") or {}).get("format") != "wav":
        raise HTTPException(404, "この結果には入力の音声がありません。")
    try:
        frame = ml_inference.read_result(place)["frame"]
    except (OSError, ValueError, yaml.YAMLError) as error:
        raise HTTPException(400, str(error)) from error
    if row >= len(frame):
        raise HTTPException(404, f"行 {row} が見つかりません。")
    partner = used_partner(readable_result_bundle(meta, get_store(request)))
    path, note = input_audio(meta, frame, row, partner)
    if path is None:
        raise HTTPException(
            404, note or "計算に使った入力は音声ではありません。"
        )
    response = sound_response(path, cell_text(
        frame, (partner or {}).get("column", "path"), row
    ), row)

    return response


def sound_response(path: Path, given: str, row: int) -> FileResponse:
    """
    入力の音声を, 画面で鳴らす形で返す関数

    Parameters
    ----------
    path: Path
        音声のファイル (録音を分けた結果では, 録音の全体)
    given: str
        結果の表にある場所 (録音の区間なら, 後ろに秒が付く)
    row: int
        行の位置

    Returns
    ----------
    response: FileResponse
        ファイル (拡張子ごとの種類. 録音の区間なら, その区間だけの wav)

    Raises
    ----------
    HTTPException
        区間を取り出せない場合は 400
    """
    try:
        made = cut_part(path, given)
    except (OSError, ValueError, ImportError) as error:
        raise HTTPException(
            400, f"入力の音声を取り出せません: {inner(error)}"
        ) from error
    if made is not None:
        cut = FileResponse(
            made, media_type="audio/wav",
            filename=f"{path.stem}-{row:06d}.wav",
            background=BackgroundTask(made.unlink, missing_ok=True)
        )
        return cut
    response = FileResponse(
        path, media_type=AUDIO_TYPES[path.suffix.lower()],
        filename=path.name
    )

    return response


@router.post("/results/{result_id}/conclude")
def conclude_again(
    request: Request, result_id: str, body: ConcludeRequest
) -> dict[str, Any]:
    """
    決め方を変えて結論だけを出し直す関数 (結果を書き換える)

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    body: ConcludeRequest
        結論の決め方

    Returns
    ----------
    view: dict[str, Any]
        書き換えた結果のまとめ

    Raises
    ----------
    HTTPException
        決め方にエラーがある場合は 400
    """
    # 消した項目を除く (陽性のクラスを消したら, しきい値も消す)
    place = find_result(request, result_id)
    require_column(read_meta(place))
    rules = {k: v for k, v in body.rules.items() if v is not None}
    if "positive" not in rules:
        rules.pop("threshold", None)
    bundle = kept_bundle(get_store(request), read_meta(place))
    with RESULT_LOCK:
        try:
            meta = read_meta(place)
            if bundle is not None:
                rules = result_words(bundle, rules) or {}
                meta = refused_result(meta, place, bundle)
            conclude_into(place, meta, rules, get_store(request))
        except ValueError as error:
            raise user_error(error) from error
    view = result_view(result_id, place, store=get_store(request))

    return view


@router.post("/results/{result_id}/explain")
def explain_result(request: Request, result_id: str) -> dict[str, Any]:
    """
    結果の入力の列ごとの重要度を求めて結果に残す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id

    Returns
    ----------
    view: dict[str, Any]
        列の重要度 (explanation) を足した結果のまとめ

    Raises
    ----------
    HTTPException
        推論パッケージか入力のファイルが無い場合と, 求められない場合は 400
    """
    # 結果の推論パッケージと入力のファイル
    place = find_result(request, result_id)
    meta = read_meta(place)
    require_column(meta)
    refuse_chain(meta)
    if meta.get("forecast"):
        raise HTTPException(
            400, "何期も先の予測の結果は列の重要度を求めません。"
            "並べ替えて推論し直すのは 1 つ先の予測のためです。"
        )
    if meta.get("split"):
        raise HTTPException(400, SPLIT_UNEXPLAINED)
    entry = get_store(request).find(str(meta.get("bundle_id")))
    if entry is None:
        raise HTTPException(400, "推論パッケージが登録されていないので求められません。")
    source = meta.get("source_path")
    if not source or not Path(source).exists():
        raise HTTPException(
            400, "入力のファイルが無いので求められません (書いた文の結果は"
            "求めません)。入力のファイルを選んで推論し直してください。"
        )

    # 推論を繰り返すので, 推論と同じく 1 つずつ
    with PREDICT_LOCK:
        try:
            bundle = open_bundle(str(entry["path"]))
        except (OSError, *USER_ERRORS) as error:
            raise bundle_error(str(entry["path"]), error) from error
        try:
            # 画面で決めた読み方で推論した結果は, 同じ読み方で読む
            explanation = ml_inference.explain(
                bundle, Path(source), options=meta.get("options")
            )
        except (OSError, *USER_ERRORS) as error:
            raise user_error(error) from error
    with RESULT_LOCK:
        meta = read_meta(place)
        meta["explanation"] = explanation
        write_meta(place, meta)
    view = result_view(result_id, place, store=get_store(request))

    return view


@router.post("/results/{result_id}/rows/{row}/reason")
def explain_row(
    request: Request, result_id: str, row: int = FastPath(ge=0)
) -> dict[str, Any]:
    """
    結果の 1 行の, 列ごとの予測の効きと理由を求める関数 (結果には残さない)

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    row: int = FastPath(ge=0)
        行の位置 (予測の表の index)

    Returns
    ----------
    reason: dict[str, Any]
        行の理由 (reasons.row_reason の形)

    Raises
    ----------
    HTTPException
        求められない結果と行の場合は 400, 行が無い場合は 404
    """
    # 表と時系列の, ファイルを 1 つ先まで推論した結果だけ
    place = find_result(request, result_id)
    meta = read_meta(place)
    require_column(meta)
    refuse_chain(meta)
    if meta.get("kind") not in ("table", "timeseries"):
        raise HTTPException(
            400, "行ごとの理由は表と時系列の推論パッケージの結果だけで求めます。"
        )
    if meta.get("forecast"):
        raise HTTPException(
            400, "何期も先の予測の結果は行ごとの理由を求めません。"
            "並べ替えて推論し直すのは 1 つ先の予測のためです。"
        )
    if meta.get("split"):
        raise HTTPException(400, SPLIT_UNEXPLAINED)
    source = meta.get("source_path")
    if not source or not Path(source).exists():
        raise HTTPException(
            400, "入力のファイルが無いので求められません (書いた文の結果は"
            "求めません)。入力のファイルを選んで推論し直してください。"
        )
    frame = read_frame(place, meta)
    if row >= len(frame):
        raise HTTPException(404, f"行 {row} が見つかりません。")
    if frame["status"].iloc[row] != ml_inference.OK:
        raise HTTPException(400, "予測しなかった行の理由は求めません。")
    bundle = result_bundle(request, meta)

    # 推論を繰り返すので, 推論と同じく 1 つずつ
    with PREDICT_LOCK:
        try:
            given = read_input(bundle, Path(source), meta.get("options"))
            if len(given) != len(frame):
                raise ValueError(
                    "入力のファイルの行の数が推論したときと違うので、行を"
                    "合わせられません。推論し直してください。"
                )
            reason = row_reason(bundle, given, row)
        except (OSError, *USER_ERRORS) as error:
            raise user_error(error) from error

    return reason


def result_bundle(
    request: Request, meta: dict[str, Any]
) -> ml_inference.Bundle:
    """
    結果の推論パッケージを, 結果の予測と同じ名前で答えるように読む関数

    Parameters
    ----------
    request: Request
        リクエスト
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    bundle: ml_inference.Bundle
        推論パッケージ

    Raises
    ----------
    HTTPException
        推論パッケージが登録されていない場合と読めない場合は 400
    """
    entry = get_store(request).find(str(meta.get("bundle_id")))
    if entry is None:
        raise HTTPException(400, "推論パッケージが登録されていないので決められません。")
    try:
        bundle = same_words(open_bundle(str(entry["path"])), meta)
    except (OSError, *USER_ERRORS) as error:
        raise bundle_error(str(entry["path"]), error) from error

    return bundle


@router.post("/results/{result_id}/decide")
def decide_again(
    request: Request, result_id: str, body: DecideRequest
) -> dict[str, Any]:
    """
    決め方を変えて意思決定だけをし直す関数 (推論はし直さない)

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    body: DecideRequest
        意思決定の決め方 (None で外す)

    Returns
    ----------
    view: dict[str, Any]
        書き換えた結果のまとめ

    Raises
    ----------
    HTTPException
        決め方にエラーがある場合は 400
    """
    # 推論パッケージの予測誤差を使うのでパッケージも読む
    place = find_result(request, result_id)
    require_column(read_meta(place))
    bundle = result_bundle(request, read_meta(place))
    with RESULT_LOCK:
        try:
            decide_into(
                place, refused_result(read_meta(place), place, bundle),
                bundle, result_words(bundle, body.decision),
                get_store(request),
            )
        except ValueError as error:
            raise user_error(error) from error
    view = result_view(result_id, place, store=get_store(request))

    return view


# 試す決め方の本文の大きさの上限 (バイト. 損得と上限の数個の値だけのため)
MAX_TRIAL_BODY = 16 * 1024

# 試す決め方の数の絶対値の上限 (これを超える値は損得や件数として使えず,
# 合計が桁あふれするため)
MAX_TRIAL_NUMBER = 1e12


async def read_limited(request: Request, limit: int) -> bytes:
    """
    リクエストの本文を, 上限まで読む関数

    Parameters
    ----------
    request: Request
        リクエスト
    limit: int
        本文の大きさの上限 (バイト)

    Returns
    ----------
    body: bytes
        本文

    Raises
    ----------
    HTTPException
        本文が上限を超える場合は 413
    """
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise HTTPException(413, "試す決め方が大きすぎます。")
        chunks.append(chunk)

    return b"".join(chunks)


def check_trial_numbers(decision: dict[str, Any]) -> None:
    """
    試す決め方の数が, 有限で上限の中にあるかを確かめる関数

    Parameters
    ----------
    decision: dict[str, Any]
        意思決定の決め方

    Returns
    ----------
    None

    Raises
    ----------
    ValueError
        数が有限でないか, 絶対値が上限を超える場合
    """
    for key, value in decision.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if not math.isfinite(value) or abs(value) > MAX_TRIAL_NUMBER:
            raise ValueError(
                f"{key} の値が大きすぎます。"
                f"絶対値 {MAX_TRIAL_NUMBER:,.0f} 以下の数にしてください。"
            )


@router.post("/results/{result_id}/decide-trial")
async def decide_trial(request: Request, result_id: str) -> dict[str, Any]:
    """
    決め方を変えたときの意思決定を, 結果を書き換えずに返す関数

    Parameters
    ----------
    request: Request
        リクエスト (本文は `DecideRequest` の形. 大きさは上限まで)
    result_id: str
        結果の id

    Returns
    ----------
    view: dict[str, Any]
        decision (意思決定の結果), threshold (行動するかを決める境目.
        ML-Quest の decision_threshold. 決まらなければ None), latest (結論の
        型が latest なら, 試した決め方での最新の行の答え. 他は None)

    Raises
    ----------
    HTTPException
        決め方が空の場合と, エラーがある場合は 400. 本文が大きすぎる場合は
        413
    """
    raw = await read_limited(request, MAX_TRIAL_BODY)
    try:
        body = DecideRequest.model_validate_json(raw)
    except ValueError as error:
        raise HTTPException(400, "試す決め方の形が正しくありません。") from error

    return await run_in_threadpool(trial_response, request, result_id, body)


def trial_response(
    request: Request, result_id: str, body: DecideRequest
) -> dict[str, Any]:
    """
    決め方を試した結論を返す関数 (読み込みと計算が重いのでスレッドで動かす)

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    body: DecideRequest
        意思決定の決め方

    Returns
    ----------
    view: dict[str, Any]
        decision (意思決定の結果), threshold (行動するかを決める境目.
        ML-Quest の decision_threshold. 決まらなければ None), latest (結論の
        型が latest なら, 試した決め方での最新の行の答え. 他は None),
        ahead_tally (試した前提の行動で数え直した答え合わせ. できなければ
        None), actions (試した前提の行動を正解の列と比べた数. 数えられ
        なければ None)

    Raises
    ----------
    HTTPException
        決め方が空の場合と, エラーがある場合は 400
    """
    from ml_provide.latest import latest_of, threshold_of
    place = find_result(request, result_id)
    require_column(read_meta(place))
    if not body.decision:
        raise HTTPException(400, "試す決め方を渡してください。")
    bundle = result_bundle(request, read_meta(place))
    # 決め直しが結果を書き換える間に読まないよう, ロックの中で読む
    with RESULT_LOCK:
        try:
            check_trial_numbers(body.decision)
            meta = refused_result(read_meta(place), place, bundle)
            decided, frame, tally = trial_decision(
                place, meta, bundle,
                result_words(bundle, body.decision) or {}
            )
        except ValueError as error:
            raise user_error(error) from error
    view = {
        "decision": decided,
        "threshold": threshold_of(decided),
        "latest": latest_of(place, meta, frame),
        "ahead_tally": tally,
        "actions": trial_actions(meta, decided, frame),
    }

    return view


def check_guard_kind(
    guard: Optional[dict[str, Any]], decision: dict[str, Any]
) -> None:
    """
    問題の設定の守る指標が数える量を, 結果の意思決定の型で数えられるかを
    確かめる関数

    結果の画面で意思決定の型を変えると, 問題の設定の型の量を数えられない

    Parameters
    ----------
    guard: Optional[dict[str, Any]]
        問題の設定の守る指標 (無ければ None)
    decision: dict[str, Any]
        結果の意思決定の決め方

    Returns
    ----------
    None

    Raises
    ----------
    HTTPException
        数える量が結果の意思決定の型の一覧に無い場合は 400
    """
    # 量の名前ではなく説明で通知する (名前は画面に出さない)
    counted = (guard or {}).get("counted")
    counts = ml_inference.GUARD_COUNTS
    if not isinstance(counted, str) or counted in counts.get(
        str(decision.get("type")), {}
    ):
        return
    described = next(
        (items[counted]["description"] for items in counts.values()
         if counted in items), counted
    )
    raise HTTPException(
        400, f"問題のガードレール指標「{(guard or {}).get('name')}」が数える量"
        f" ({described}) はこの結果の意思決定の型では数えられません。"
        "意思決定の型を問題に合わせて決め直すか、問題の守る"
        "指標を選び直してください。"
    )


@router.post("/results/{result_id}/backtest")
def backtest_result(request: Request, result_id: str) -> dict[str, Any]:
    """
    結果の入力 (目的の列を持つ) で, 意思決定の方針をたどり直す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id

    Returns
    ----------
    view: dict[str, Any]
        たどり直し (backtest) を足した結果のまとめ

    Raises
    ----------
    HTTPException
        意思決定の無い結果, 入力のファイルが無い場合, 目的の列が無い
        場合, 守る指標を答えた問題の設定を推論に渡せない場合, 守る指標を
        数えられない場合は 400 (守る指標の有無を見られない問題の設定は,
        数えずに通知の文を添える)
    """
    # 入力のファイルを読み直して, 方針と素朴なやり方を比べる. 推論パッケージに
    # 問題の設定をつないでいれば, その守る指標もこの方針で数える
    place = find_result(request, result_id)
    meta = read_meta(place)
    require_column(meta)
    refuse_chain(meta)
    decided = meta.get("decision") or {}
    if not decided.get("decision"):
        raise HTTPException(400, "先に意思決定の決め方を選んでください。")
    try:
        source = result_source(
            meta, get_store(request).find(str(meta.get("bundle_id")))
        )
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    if source is None or meta.get("forecast"):
        raise HTTPException(
            400, "バックテストするには、目的変数の列がある入力のファイルの結果が"
            "必要です。書いた文の結果と何期も先の予測の結果は使えません。"
        )
    bundle = result_bundle(request, meta)
    entry = get_store(request).find(str(meta.get("bundle_id"))) or {}
    guard, guard_note = linked_guard(entry)
    check_guard_kind(guard, decided["decision"])
    with PREDICT_LOCK:
        try:
            check_source_truth(meta, bundle, source)
            replay = ml_inference.backtest(
                bundle, source, decided["decision"],
                options=meta.get("options"), guard=guard
            )
        except (OSError, *USER_ERRORS) as error:
            raise user_error(error) from error
    replay.pop("decision", None)
    if guard_note:
        replay["sentences"] = [*replay.get("sentences", []), guard_note]
    # たどり直している間に決め直していたら, 古い方針の結果は書かない
    with RESULT_LOCK:
        meta = read_meta(place)
        now = (meta.get("decision") or {}).get("decision")
        if now != decided["decision"]:
            raise HTTPException(
                409, "バックテストしている間に意思決定が変わりました。もう一度"
                "バックテストしてください。"
            )
        meta["backtest"] = replay
        write_meta(place, meta)
    view = result_view(result_id, place, store=get_store(request))

    return view


@router.post("/results/{result_id}/remeasure")
def remeasure_result(
    request: Request, result_id: str, body: RemeasureRequest
) -> dict[str, Any]:
    """
    結果の入力 (目的の列を持つ) で, 推論パッケージの予測誤差を測り直す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id
    body: RemeasureRequest
        write (推論パッケージに反映するか), horizon (何期も先の予測誤差も測る期の
        数), time (予測を始める時刻の列), groups (予測誤差を種類ごとに
        分けて測る列. 回帰と予測の推論パッケージだけ)

    Returns
    ----------
    view: dict[str, Any]
        rows, before (今の記録の当たり具合), sentences, written

    Raises
    ----------
    HTTPException
        入力のファイルが無い場合, 目的の列が無い場合, 行が少ない場合,
        正解の列が予測と同じ書き方でない場合, 分ける列が使えない場合は 400
    """
    # 予測と判断の列と種類ごとの確率の列では分けない (画面と同じ決まり.
    # 入力の列ではないので, 種類にならない)
    if body.groups and (
        body.groups in OWN_COLUMNS or body.groups.startswith("p:")
    ):
        raise HTTPException(
            400, f"groups の列 {body.groups} は予測か判断か確率の列なので、"
            "予測誤差を分けられません (入力の列を選んでください)。"
        )

    # 入力のファイルと推論パッケージの場所 (キャッシュしたパッケージは書き換えず, 読み直させる)
    place = find_result(request, result_id)
    meta = read_meta(place)
    require_column(meta)
    refuse_chain(meta)
    if (not meta.get("split") and not meta.get("source_path")) or meta.get(
        "forecast"
    ):
        raise HTTPException(400, REMEASURE_INPUT)
    store = get_store(request)
    with PREDICT_LOCK:
        # 登録は鍵の中で読み直し (同時の保存で二重にコピーしないように)
        entry = store.find(str(meta.get("bundle_id")))
        if entry is None:
            raise HTTPException(400, "推論パッケージが登録されていないので測り直せません。")
        # 分割は推論パッケージの実験から見つけ直し, 記録と同じときだけ読む
        try:
            source = result_source(meta, entry)
        except ValueError as error:
            raise HTTPException(400, str(error)) from error
        if source is None:
            raise HTTPException(400, REMEASURE_INPUT)

        # 学習の実験の中の推論パッケージは書き換えず, 保存場所にコピーした方への保存
        # (実験は書き換えないという ML-Found の約束). 登録を移すのは
        # 保存できた後だけで, 失敗したらコピーを消去
        copied = None
        target = Path(entry["path"])
        try:
            check_source_truth(
                meta, same_words(read_bundle(str(target)), meta), source
            )
            if body.write and in_experiment(target):
                copied = copy_into_store(store, entry)
                target = copied
            measured = ml_inference.remeasure(
                same_words(ml_inference.load_bundle(target), meta), source,
                options=meta.get("options"), write=body.write,
                horizon=body.horizon, time=body.time or None,
                groups=body.groups or None
            )
            if copied is not None:
                store.relocate(entry["id"], copied)
        except (OSError, KeyError, *USER_ERRORS) as error:
            if copied is not None:
                shutil.rmtree(copied, ignore_errors=True)
            raise user_error(error) from error
    view = {key: measured[key]
            for key in ("rows", "before", "sentences", "written")}
    view["copied_to"] = str(copied) if copied else None
    if copied:
        view["sentences"] = [
            "学習の実験の中の推論パッケージは書き換えず、"
            "推論の段階の保存先にコピーしてから反映しました。"
            "この推論パッケージの登録は、コピーした方を指します。",
            *view["sentences"],
        ]

    return view


def in_experiment(path: Path) -> bool:
    """
    推論パッケージが ML-Found の実験のディレクトリの中にあるかを返す関数

    Parameters
    ----------
    path: Path
        推論パッケージのディレクトリ

    Returns
    ----------
    inside: bool
        推論パッケージか, その上のディレクトリが run.json を持つか (学習の
        スクリプトは実験の中の inference に推論パッケージを作る)
    """
    # 推論パッケージ自身, その親, そのまた親の run.json の有無
    resolved = path.resolve()
    inside = any((parent / "run.json").is_file()
                 for parent in (resolved, *resolved.parents[:2]))

    return inside


def copy_into_store(store: Store, entry: dict[str, Any]) -> Path:
    """
    登録した推論パッケージを保存場所にコピーする関数

    Parameters
    ----------
    store: Store
        保存場所
    entry: dict[str, Any]
        推論パッケージの登録

    Returns
    ----------
    place: Path
        コピーした推論パッケージのディレクトリ (保存場所の bundles の下)
    """
    # 推論パッケージの中の重みごとのコピー (外の重みは絶対パスのまま)
    _, place = store.new_bundle_dir()
    place.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(entry["path"], place)

    return place


@router.get("/results/{result_id}/download")
def download(request: Request, result_id: str) -> Response:
    """
    予測と判断の CSV を返す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id

    Returns
    ----------
    response: Response
        predictions.csv (結果の id の名前で保存させる. 何歩分かの操作の結果
        では, 1 歩ずつの操作の列も足す)

    Raises
    ----------
    HTTPException
        何歩分かの操作の配列を読めない場合は 400
    """
    place, meta = find_result_meta(request, result_id)
    meta = with_value_unit(meta, get_store(request))
    path, name = place / "predictions.csv", f"predictions-{result_id}.csv"
    header = pd.read_csv(path, encoding="utf-8-sig", nrows=0)
    if meta.get("step_values"):
        # 列が千を超えることがあるので, 数百件ずつ送る. 無いファイルがあれば,
        # 送り始める前に伝える
        try:
            array_files(place, read_frame(place, meta))
        except ValueError as error:
            raise user_error(error) from error
        return StreamingResponse(
            csv_parts(place, meta), media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{name}"'}
        )
    if len(without_errors(header, meta).columns) == len(header.columns):
        return FileResponse(path, media_type="text/csv", filename=name)

    # 誤差の列を残していた前の結果は, 除いて書き直す (他の欄は元の文字のまま)
    frame = without_errors(pd.read_csv(
        path, encoding="utf-8-sig", dtype=str, keep_default_na=False
    ), meta)
    response = Response(
        frame.to_csv(index=False).encode("utf-8-sig"), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{name}"'}
    )

    return response


@router.delete("/results/{result_id}", status_code=204)
def delete_result(request: Request, result_id: str) -> Response:
    """
    結果を消す関数

    Parameters
    ----------
    request: Request
        リクエスト
    result_id: str
        結果の id

    Returns
    ----------
    response: Response
        204
    """
    place = find_result(request, result_id)
    with RESULT_LOCK:
        shutil.rmtree(place)
    response = Response(status_code=204)

    return response
