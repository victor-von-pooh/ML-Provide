"""
2 つのモデルが作ったものを人が見比べた記録と, 答えの数え方

1 組は, 2 つのモデルの出力を左右に並べたもの. 見た人は組ごとに, 左, 右, 同じ
くらいのどれかを答える. 何の出力か (画像, 音声など) はここでは見ず, 作り方は
side_by_side_outputs が, 見せ方は画面が持つ.

答えを偏らせないための決まり

- どちらのモデルを左に置いたかと, 途中の数は, 見終わって数えるまで返さない
- 左右はランダムに, 半分ずつにする. いつも左を選ぶ癖があっても, 片方の得に
  ならない
- 見る組の数は始める前に決める. 勝っている所で止められると, 差が無くても
  「良い」と言いやすくなる. 足せるのは, 分からなかったときの 1 回だけ
"""

import hashlib
import json
import random
import shutil
import uuid
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import ml_quest

from ml_provide.measure import ID_PATTERN, Found
from ml_provide.store import Store

# 見比べの記録を置くディレクトリ (保存場所の中) と, 記録のファイル
COMPARISONS_DIR = "side_by_side"
RECORD_FILE = "comparison.json"

# 記録の形のバージョン
COMPARISON_VERSION = 1

# 1 回に見る組の数 (偶数. 7 割選ばれるモデルを, 7 割ほどの確率で「良い」と言える)
ROUND_PAIRS = 30

# 数えられる回数 (足すたびに, 差が無くても「良い」と言う確率が上がるため. 片側
# 5% ずつの線で 1 回だけ数えれば 10%, 1 回足すと 15%, 2 回足すと 18% になる)
MOST_ROUNDS = 2

# 組への答え (左が良い, 右が良い, 同じくらい)
CHOICES = ("left", "right", "same")
SIDES = ("left", "right")

# 見比べた結果の評価. 1 組を 1 件とし, 選ばれたほうを 1, ほかを 0 と数える
METRIC = "人の目で見た良さ"
EVALUATION: dict[str, Any] = {
    "name": METRIC, "method": "human",
    "metric": {"name": METRIC, "better": "higher", "form": "rate"},
}
UNIT = "組"

# 答えの限界の文
ONE_PERSON = "見た人は 1 人です。"
ADDED = "{count} 組を数えて分からなかったので、{added} 組足しました。"
NOT_MADE = (
    "{count} 組を数えて分からなかったので、組を足そうとしましたが、作れません"
    "でした。"
)

# 推論パッケージの中身が, 見比べを始めたときと比べて今どうか (同じ, 作り直されて
# 違う, 登録が消えているか読めない)
SAME, CHANGED, MISSING = "same", "changed", "missing"

UNREADABLE = "見比べの記録 {name} を読めません。消してから、始め直してください。"


@dataclass(frozen=True)
class Model:
    """
    見比べるモデル

    bundle は推論パッケージの id, name と added_at は始めたときの名前と登録した
    時刻, mark は推論パッケージの中身の印
    """

    bundle: str
    name: str
    added_at: Optional[str]
    mark: str


@dataclass
class Pair:
    """
    1 つの組

    left は左に置いたモデルの, models の中の位置. choice は答え (CHOICES の
    どれか. まだなら None)
    """

    left: int
    choice: Optional[str] = None


@dataclass(frozen=True)
class Count:
    """
    数えた記録

    pairs は数えた組の数, measurements は models の順の, 測った結果の番号
    """

    pairs: int
    counted_at: str
    measurements: list[str]


@dataclass
class Comparison:
    """
    見比べの記録

    kind は出力の種類, settings は出力を作ったときの設定 (乱数の種など. 組を足す
    ときに同じ条件で作るため), made は出力を作り終えた組の数, notes は出力の
    作り方の限界の文, error は出力を作れなかった理由 (数え終えた記録では, 足す組を
    作れなかった理由)
    """

    id: str
    kind: str
    created_at: str
    models: list[Model]
    pairs: list[Pair]
    settings: dict[str, Any]
    made: int = 0
    notes: list[str] = field(default_factory=list)
    error: Optional[str] = None
    counts: list[Count] = field(default_factory=list)

    @property
    def is_counted(self) -> bool:
        """
        今ある全ての組を数え終えたかを返す関数

        Parameters
        ----------
        None

        Returns
        ----------
        counted: bool
            数え終えたか (組を足した後は, 足した分を数えるまで False)
        """
        counted = bool(self.counts) and (
            self.counts[-1].pairs == len(self.pairs)
        )

        return counted


def comparison_id(kind: str, models: list[Model]) -> str:
    """
    見比べるモデルから, 記録の番号を決める関数

    同じ 2 つなら, 渡す順によらず同じ番号になる. 気に入らない結果の後に黙って
    始め直せないように, 前の記録の続きを開くため

    Parameters
    ----------
    kind: str
        出力の種類
    models: list[Model]
        2 つのモデル

    Returns
    ----------
    name: str
        番号 (32 桁の 16 進)
    """
    content = [COMPARISON_VERSION, kind, sorted(
        [model.bundle, model.mark] for model in models
    )]
    text = json.dumps(content, ensure_ascii=False)
    name = hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]

    return name


def shuffled_pairs() -> list[Pair]:
    """
    左に置くモデルをランダムに, 半分ずつに決めた組を作る関数

    Parameters
    ----------
    None

    Returns
    ----------
    pairs: list[Pair]
        ROUND_PAIRS 組
    """
    lefts = [0, 1] * (ROUND_PAIRS // 2)
    random.SystemRandom().shuffle(lefts)
    pairs = [Pair(left) for left in lefts]

    return pairs


def comparison_place(store: Store, name: str) -> Path:
    """
    見比べの記録と出力を置くディレクトリを返す関数

    Parameters
    ----------
    store: Store
        保存場所
    name: str
        見比べの番号

    Returns
    ----------
    place: Path
        ディレクトリ (無いこともある)
    """
    place = store.home / COMPARISONS_DIR / name

    return place


def read_comparison(store: Store, name: str) -> Optional[Comparison]:
    """
    見比べの記録を読む関数

    Parameters
    ----------
    store: Store
        保存場所
    name: str
        見比べの番号

    Returns
    ----------
    comparison: Optional[Comparison]
        記録 (無いか, 番号の形が違う場合は None)

    Raises
    ----------
    ValueError
        ファイルが壊れているか, 読めないバージョンの場合
    """
    # 番号の形だけ (保存場所の外を指せないように)
    if not ID_PATTERN.fullmatch(name):
        return None
    path = comparison_place(store, name) / RECORD_FILE
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        if content.pop("format_version") != COMPARISON_VERSION:
            raise ValueError
        comparison = Comparison(**{
            **content,
            "models": [Model(**model) for model in content["models"]],
            "pairs": [Pair(**pair) for pair in content["pairs"]],
            "counts": [Count(**count) for count in content["counts"]],
        })
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise ValueError(UNREADABLE.format(name=name)) from error

    return comparison


def write_comparison(store: Store, comparison: Comparison) -> None:
    """
    見比べの記録を, 隣に書いてから置き換える関数

    Parameters
    ----------
    store: Store
        保存場所
    comparison: Comparison
        記録

    Returns
    ----------
    None
    """
    place = comparison_place(store, comparison.id)
    place.mkdir(parents=True, exist_ok=True)
    content = {"format_version": COMPARISON_VERSION, **asdict(comparison)}
    temporary = place / f".{RECORD_FILE}-{uuid.uuid4().hex[:8]}"
    temporary.write_text(json.dumps(content, ensure_ascii=False),
                         encoding="utf-8")
    temporary.replace(place / RECORD_FILE)


def all_comparisons(store: Store) -> list[Comparison]:
    """
    全ての見比べの記録を, 新しい順に返す関数

    Parameters
    ----------
    store: Store
        保存場所

    Returns
    ----------
    comparisons: list[Comparison]
        記録 (読めないものは除く)
    """
    comparisons = []
    for path in (store.home / COMPARISONS_DIR).glob(f"*/{RECORD_FILE}"):
        try:
            found = read_comparison(store, path.parent.name)
        except ValueError:
            continue
        if found is not None:
            comparisons.append(found)
    comparisons.sort(key=lambda one: one.created_at, reverse=True)

    return comparisons


def remove_comparison(store: Store, name: str) -> None:
    """
    見比べの記録と出力を消す関数

    Parameters
    ----------
    store: Store
        保存場所
    name: str
        見比べの番号 (記録があることを確かめたもの)

    Returns
    ----------
    None
    """
    shutil.rmtree(comparison_place(store, name), ignore_errors=True)


def winner(pair: Pair) -> Optional[int]:
    """
    組で選ばれたモデルを返す関数

    Parameters
    ----------
    pair: Pair
        答えた組

    Returns
    ----------
    index: Optional[int]
        models の中の位置 (同じくらいなら None)
    """
    if pair.choice not in SIDES:
        return None
    index = pair.left if pair.choice == "left" else 1 - pair.left

    return index


def limits_of(comparison: Comparison) -> list[str]:
    """
    見比べた答えの限界の文を返す関数

    Parameters
    ----------
    comparison: Comparison
        見比べの記録

    Returns
    ----------
    limits: list[str]
        見た人の数, 出力の作り方の限界と, 数えた後に組を足したこと (か, 足せ
        なかったこと)
    """
    limits = [ONE_PERSON, *comparison.notes]
    total = len(comparison.pairs)
    if total > ROUND_PAIRS:
        limits.append(ADDED.format(count=ROUND_PAIRS,
                                   added=total - ROUND_PAIRS))
    # (出力がそろっているのに理由があるのは, 足す組を作れなかったときだけ)
    elif comparison.made >= total and comparison.error is not None:
        limits.append(NOT_MADE.format(count=total))

    return limits


def measured_sides(
    comparison: Comparison, measured_at: str
) -> list[dict[str, Any]]:
    """
    全ての組の答えを, モデルごとの測った結果にする関数

    1 組を 1 件とし, 選ばれたほうを 1, 選ばれなかったほうを 0, 同じくらいは両方
    0 にする. すると差は「選ばれた数の差 ÷ 組の数」になり, ほかの測り方と同じ式で
    答えを決められる

    Parameters
    ----------
    comparison: Comparison
        全ての組に答えた記録
    measured_at: str
        数えた時刻 (ISO 8601)

    Returns
    ----------
    contents: list[dict[str, Any]]
        models の順の ml_quest.measured の値. subject の limits は, 答えに添える
        限界の文
    """
    winners = [winner(pair) for pair in comparison.pairs]
    contents = [
        ml_quest.measured(
            EVALUATION,
            {"kind": "side_by_side", "bundle_id": model.bundle,
             "bundle_mark": model.mark, "name": model.name,
             "comparison": comparison.id, "limits": limits_of(comparison)},
            [{"id": str(number), "values": {METRIC: [float(won == index), 1]}}
             for number, won in enumerate(winners)],
            UNIT, measured_at,
            # (組を足す前と後の結果を, 混ぜて比べないように)
            f"{comparison.id}-{len(winners)}"
        )
        for index, model in enumerate(comparison.models)
    ]

    return contents


def counted_results(comparison: Comparison, counted_at: str) -> list[Found]:
    """
    全ての組の答えから, 残す測った結果と番号を作る関数

    Parameters
    ----------
    comparison: Comparison
        全ての組に答えた記録
    counted_at: str
        数えた時刻 (ISO 8601)

    Returns
    ----------
    results: list[Found]
        models の順の, 番号と ml_quest.measured の値
    """
    results = []
    for content in measured_sides(comparison, counted_at):
        # (時刻を除いた中身. 同じ答えを数え直しても, 同じ番号になる)
        key = json.dumps([content["subject"], content["data_version"],
                          content["items"]], ensure_ascii=False)
        name = hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]
        results.append((name, content))

    return results


def result_of(comparison: Comparison) -> dict[str, Any]:
    """
    数え終えた見比べの, どちらが良いかをまとめる関数

    Parameters
    ----------
    comparison: Comparison
        数え終えた記録

    Returns
    ----------
    result: dict[str, Any]
        - models: モデルごとの bundle, wins (選ばれた組の数), measurement
          (測った結果の番号)
        - same: 同じくらいと答えた組の数
        - chosen: 良いと言えるモデルの推論パッケージの id (分からなければ None)
        - gap: 選ばれた割合の差 (1 つ目 - 2 つ目) と 90% 信頼区間
          (ml_quest.difference の値)
        - limits: 答えの限界の文
        - can_add: 分からなかったので, 組を足せるか
    """
    count = comparison.counts[-1]
    first, second = measured_sides(comparison, count.counted_at)
    choice = ml_quest.judge_choice(first, second)
    winners = [winner(pair) for pair in comparison.pairs]
    models = comparison.models
    chosen = {"first": models[0].bundle, "second": models[1].bundle}.get(
        choice.answer
    )
    result = {
        "models": [
            {"bundle": model.bundle, "wins": winners.count(index),
             "measurement": count.measurements[index]}
            for index, model in enumerate(models)
        ],
        "same": winners.count(None),
        "chosen": chosen,
        "gap": asdict(choice.gap),
        "limits": limits_of(comparison),
        "can_add": chosen is None and len(comparison.counts) < MOST_ROUNDS,
    }

    return result


def comparison_view(
    comparison: Comparison, making: Optional[int], bundles: Sequence[str]
) -> dict[str, Any]:
    """
    見比べの記録を, 返す形にする関数

    Parameters
    ----------
    comparison: Comparison
        記録
    making: Optional[int]
        出力を作っている途中なら, 作り終えた組の数 (作っていなければ None)
    bundles: Sequence[str]
        モデルごとの, 推論パッケージの今の様子 (SAME, CHANGED, MISSING のどれか)

    Returns
    ----------
    view: dict[str, Any]
        - id, kind, created_at
        - models: 見比べる 2 つの bundle, name, added_at と, bundle_now (推論
          パッケージの中身が, 始めたときと同じか. bundles の値). 並びは左右と
          関係ない
        - state: making (出力を作っている), stopped (作れなかった), answering
          (答えられる), counted (数え終えた)
        - made: 出力を作り終えた組の数
        - counted: 数え終えて, 答えを変えられなくなった組の数 (先頭から)
        - notes: 出力の作り方の限界の文 (答えている間も見せる)
        - error: 作れなかった理由 (サーバーが止まって途中で終わったなら None).
          counted なら, 足す組を作れなかった理由
        - pairs: 組ごとの choice (自分の答え) と, left (左に置いたモデルの推論
          パッケージの id). left は, 組を足せなくなるまで None にする. 足す前に
          見せると, モデルごとの癖を覚えて次の組を見ることになる
        - result: result_of の値 (数え終えるまで None. 途中の数を見せると, 残りの
          答えが引きずられる)
    """
    total = len(comparison.pairs)
    if comparison.is_counted:
        state = "counted"
    elif comparison.made >= total:
        state = "answering"
    else:
        state = "stopped" if making is None else "making"
    result = result_of(comparison) if state == "counted" else None
    shown = result is not None and not result["can_add"]
    view = {
        "id": comparison.id, "kind": comparison.kind,
        "created_at": comparison.created_at,
        "models": [
            {"bundle": model.bundle, "name": model.name,
             "added_at": model.added_at, "bundle_now": now}
            for model, now in zip(comparison.models, bundles, strict=True)
        ],
        "state": state,
        "made": making if state == "making" else comparison.made,
        "counted": comparison.counts[-1].pairs if comparison.counts else 0,
        "notes": comparison.notes,
        "error": comparison.error,
        "pairs": [
            {"choice": pair.choice,
             "left": comparison.models[pair.left].bundle if shown else None}
            for pair in comparison.pairs
        ],
        "result": result,
    }

    return view


def new_comparison(
    kind: str, models: list[Model], settings: dict[str, Any]
) -> Comparison:
    """
    見比べの記録を新しく作る関数 (書き込みはしない)

    Parameters
    ----------
    kind: str
        出力の種類
    models: list[Model]
        2 つのモデル
    settings: dict[str, Any]
        出力を作る設定

    Returns
    ----------
    comparison: Comparison
        まだ出力の無い記録
    """
    comparison = Comparison(
        id=comparison_id(kind, models), kind=kind,
        created_at=datetime.now().astimezone().isoformat(),
        models=models, pairs=shuffled_pairs(), settings=settings
    )

    return comparison
