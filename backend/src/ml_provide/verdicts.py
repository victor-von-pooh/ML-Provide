"""
実験の結果の良し悪しの判定

ML-Dashboard の判定 (docs/DESIGN.md の「結果の良し悪しの判定」) と同じ決まり
と文の計算. このアプリは ML-Dashboard に依存しないので同じものを持ち, 同じ
入力と期待のテストで食い違わないことを確かめる
"""

import json
import math
import os
import stat
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal, Optional

# 判定 (good: 緑, unclear: 黄, bad: 赤, unknown: 灰)
VerdictLevel = Literal["good", "unclear", "bad", "unknown"]


@dataclass(frozen=True)
class Verdict:
    """
    単純な答え (いつも一番多い答えか平均) と比べた判定

    title は見出し, text は数を入れた 1 文, chance は偶然で起きる見込みの
    文 (判定できなければ text と chance は None で reason に理由). split は
    使った分割 (test か valid), p_value は観た差の向きの片側の確率
    """

    level: VerdictLevel
    title: str
    text: Optional[str] = None
    chance: Optional[str] = None
    reason: Optional[str] = None
    split: Optional[str] = None
    rows: Optional[int] = None
    p_value: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        """
        応答に入れる辞書にする関数

        Parameters
        ----------
        None

        Returns
        ----------
        data: dict[str, Any]
            項目の名前から値
        """
        data = asdict(self)

        return data


@dataclass(frozen=True)
class Evaluation:
    """
    判定に使う評価 (ML-Found の evaluations/<名前>.json のうち判定に要る
    項目). total_rows は表の行の数
    """

    name: str
    split: Optional[str]
    kind: str
    rows: list[dict[str, Any]]
    total_rows: int


# 評価の置き場のディレクトリ (実験のディレクトリから)
EVALUATIONS_DIR = "evaluations"

# 読む評価のファイルの大きさの上限 (1 行の表なので小さい)
MAX_EVALUATION_BYTES = 1024 * 1024

# 判定の数を書く評価の名前と分割 (使う順. 学習用の分割は使わないこと)
VERDICT_EVALUATIONS: tuple[tuple[str, str], ...] = (
    ("trivial_test", "test"), ("trivial_valid", "valid")
)

# 分割の画面の名前
SPLIT_LABELS = {"test": "テスト用", "valid": "確認用"}

# 偶然とは言いにくいとする片側の確率の境
SIGNIFICANCE = 0.05

# 「N 回に 1 回ほど」の N の候補と, これを超えると「もない」とする回数
CHANCE_STEPS = (1, 2, 3, 5, 10, 20, 50, 100, 1000)
CHANCE_LIMIT = 1000

# これ以上の片側の確率は回数にせず「偶然でもよく起きます」とする境
OFTEN = 0.5

# 判定ごとの見出し
TITLES: dict[VerdictLevel, str] = {
    "bad": "比べる相手を明らかに下回りました",
    "unclear": "比べる相手と差があるとは言えません",
    "good": "比べる相手を上回りました",
    "unknown": "判定できません",
}

# 判定できない理由
NOT_RECORDED = (
    "この実験は判定に使う数 (評価の行の数と, いつも一番多い答えか平均を"
    "返した場合との比べ) を記録していません"
)
BAD_SHAPE = "判定に使う数の形が違います"
NO_ROWS = "評価の行が 0 行です"
NO_DIFFERENCE = "全ての行で誤差が同じです"
UNREADABLE = "評価を読めませんでした"


def log_pmf(i: int, n: int, p: float) -> float:
    """
    二項分布 B(n, p) で i 回当たる確率の対数を求める関数

    Parameters
    ----------
    i: int
        当たりの数 (0 以上 n 以下)
    n: int
        試す数
    p: float
        1 回の当たりの確率 (0 より大きく 1 より小さい)

    Returns
    ----------
    value: float
        確率の対数
    """
    # 大きい n でも桁の落ちない対数の確率
    value = (
        math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
        + i * math.log(p) + (n - i) * math.log1p(-p)
    )

    return value


def tail_from(k: int, n: int, p: float, step: int) -> float:
    """
    二項分布 B(n, p) の k から外へ向かう片側の確率を, 項が十分に小さく
    なるまで足して求める関数

    k が平均より外側 (step が 1 なら平均以上, -1 なら平均以下) のときだけ
    使う (外へ向かって項が減り続けるため)

    Parameters
    ----------
    k: int
        当たりの数 (0 以上 n 以下)
    n: int
        試す数
    p: float
        1 回の当たりの確率 (0 より大きく 1 より小さい)
    step: int
        1 なら P(X >= k), -1 なら P(X <= k)

    Returns
    ----------
    total: float
        確率 (0 から 1)
    """
    # 先頭の項に比べて桁が届かなくなったら打ち切り (n に比例させないため)
    first = log_pmf(k, n, p)
    total = 1.0
    i = k + step
    while 0 <= i <= n:
        ratio = math.exp(log_pmf(i, n, p) - first)
        if ratio < 1e-17:
            break
        total += ratio
        i += step
    total = min(1.0, math.exp(first) * total)

    return total


def binomial_tails(k: int, n: int, p: float) -> tuple[float, float]:
    """
    当たりの数 k の, 二項分布 B(n, p) での両側の片側の確率を求める関数

    Parameters
    ----------
    k: int
        観た当たりの数 (0 以上 n 以下)
    n: int
        試す数
    p: float
        相手の当たりの確率 (0 以上 1 以下)

    Returns
    ----------
    tails: tuple[float, float]
        上回る側 P(X >= k) と下回る側 P(X <= k)
    """
    # 当たりの確率が 0 なら当たりの数は 0, 1 なら n に決まること
    if p <= 0.0:
        return (1.0 if k == 0 else 0.0), 1.0
    if p >= 1.0:
        return 1.0, (1.0 if k == n else 0.0)

    # 平均より外側の片側だけを足し, もう片側は 1 から引いた残り
    point = math.exp(log_pmf(k, n, p))
    if k >= n * p:
        upper = tail_from(k, n, p, 1)
        lower = 1.0 - upper + point
    else:
        lower = tail_from(k, n, p, -1)
        upper = 1.0 - lower + point
    tails = (min(1.0, max(0.0, upper)), min(1.0, max(0.0, lower)))

    return tails


def chance_text(p: float) -> str:
    """
    片側の確率を「N 回に 1 回ほど」の文にする関数

    Parameters
    ----------
    p: float
        片側の確率 (0 以上 1 以下)

    Returns
    ----------
    text: str
        N は 1 / p を候補の回数のうち対数で最も近いものに丸めた値.
        1 / p が 1000 を超えれば「1000 回に 1 回もない」
    """
    # 0 と 1000 回に 1 回より小さい確率は「もない」の文
    if p <= 0.0 or 1.0 / p > CHANCE_LIMIT:
        return f"{CHANCE_LIMIT} 回に 1 回もない"
    ratio = math.log(max(1.0, 1.0 / p))
    step = min(CHANCE_STEPS, key=lambda value: abs(math.log(value) - ratio))
    text = f"{step} 回に 1 回ほど"

    return text


def chance_line(p: float) -> str:
    """
    判定に添える, この差が偶然で起きる見込みの文を作る関数

    Parameters
    ----------
    p: float
        観た差の向きの片側の確率

    Returns
    ----------
    line: str
        p が 0.5 以上なら「この差は偶然でもよく起きます」, 他は
        「この差が偶然で起きる見込み: N 回に 1 回ほど」
    """
    # 半分以上の確率は回数にせず, よく起きることの文 (「1 回に 1 回」を避ける)
    if p >= OFTEN:
        return "この差は偶然でもよく起きます"
    line = f"この差が偶然で起きる見込み: {chance_text(p)}"

    return line


def level_of(upper: float, lower: float) -> VerdictLevel:
    """
    上回る側と下回る側の片側の確率から判定を決める関数

    Parameters
    ----------
    upper: float
        上回る側の片側の確率
    lower: float
        下回る側の片側の確率

    Returns
    ----------
    level: VerdictLevel
        good (上回る側が境の未満), bad (下回る側が境の未満), unclear (他)
    """
    level: VerdictLevel = "unclear"
    if upper < SIGNIFICANCE:
        level = "good"
    elif lower < SIGNIFICANCE:
        level = "bad"

    return level


def unknown(reason: str) -> Verdict:
    """
    判定できないことを返す関数

    Parameters
    ----------
    reason: str
        判定できない理由 (1 行)

    Returns
    ----------
    verdict: Verdict
        level が unknown の判定
    """
    verdict = Verdict(level="unknown", title=TITLES["unknown"], reason=reason)

    return verdict


def judged(
    level: VerdictLevel, text: str, p_value: float, split: str, rows: int
) -> Verdict:
    """
    判定できた結果を組み立てる関数

    Parameters
    ----------
    level: VerdictLevel
        判定
    text: str
        数を入れた 1 文
    p_value: float
        観た差の向きの片側の確率
    split: str
        使った分割 (test か valid)
    rows: int
        評価の行の数

    Returns
    ----------
    verdict: Verdict
        見出しと偶然で起きる見込みの文を付けた判定
    """
    verdict = Verdict(
        level=level, title=TITLES[level], text=text,
        chance=chance_line(p_value),
        split=split, rows=rows, p_value=p_value
    )

    return verdict


def answer_text(answer: Any) -> Optional[str]:
    """
    文に出す単純な答えを文字にする関数

    Parameters
    ----------
    answer: Any
        評価の trivial_answer の値

    Returns
    ----------
    text: Optional[str]
        文字か数を文字にしたもの. 他 (無い, 真偽値, nan など) は None
    """
    # 文字と有限の数だけ (真偽値は除外)
    text: Optional[str] = None
    if isinstance(answer, str) and answer.strip():
        text = answer.strip()
    elif isinstance(answer, int) and not isinstance(answer, bool):
        text = str(answer)
    elif isinstance(answer, float) and math.isfinite(answer):
        text = f"{answer:.4g}"

    return text


def judge_classification(
    n: int, k: int, k0: int, split: str, answer: Optional[str] = None
) -> Verdict:
    """
    分類の正解率を, いつも一番多い答えを返す場合と比べて判定する関数

    Parameters
    ----------
    n: int
        評価の行の数
    k: int
        モデルが当てた行の数
    k0: int
        いつも一番多い答えを返した場合に当たる行の数
    split: str
        使った分割 (test か valid)
    answer: Optional[str] = None
        一番多い答え (文に出す. 分からなければ None)

    Returns
    ----------
    verdict: Verdict
        二項分布 B(n, k0 / n) で k を比べた判定. n が 0 なら判定できない
    """
    # 行の無い評価の除外
    if n <= 0:
        return unknown(NO_ROWS)

    # 相手の正解率 p0 に対する当たりの数の片側の確率
    p0 = k0 / n
    upper, lower = binomial_tails(k, n, p0)
    level = level_of(upper, lower)
    p_value = upper if k >= k0 else lower

    # 数を入れた 1 文
    where = f"{SPLIT_LABELS[split]}の {n:,} 行で正解率 {k / n:.1%} ({k}/{n})."
    rate = f"{p0:.1%}"
    if answer is not None:
        always = f"いつも「{answer}」と答える"
    else:
        always = "いつも一番多い答えを返す"
    if level == "good":
        text = f"{where} {always}場合 ({rate}) を上回りました."
    elif level == "bad":
        text = f"{where} {always}だけで {rate} 当たります."
    else:
        text = f"{where} {always}場合は {rate} です."
    verdict = judged(level, text, p_value, split, n)

    return verdict


def judge_regression(
    n: int, better: int, worse: int, split: str,
    answer: Optional[str] = None
) -> Verdict:
    """
    回帰の行ごとの絶対誤差を, いつも平均を返す場合と符号検定で比べて判定
    する関数

    Parameters
    ----------
    n: int
        評価の行の数
    better: int
        モデルの絶対誤差が平均を返す場合より小さい行の数
    worse: int
        モデルの絶対誤差が大きい行の数
    split: str
        使った分割 (test か valid)
    answer: Optional[str] = None
        学習用の平均 (文に出す. 分からなければ None)

    Returns
    ----------
    verdict: Verdict
        差のある行のうち better を B(better + worse, 0.5) で比べた判定.
        行が無いか差のある行が無ければ判定できない
    """
    # 行か差のある行の無い評価の除外
    if n <= 0:
        return unknown(NO_ROWS)
    m = better + worse
    if m <= 0:
        return unknown(NO_DIFFERENCE)

    # 符号検定 (差の無い行は除く)
    upper, lower = binomial_tails(better, m, 0.5)
    level = level_of(upper, lower)
    p_value = upper if better >= worse else lower

    # 数を入れた 1 文
    mean = f"いつも平均 ({answer}) " if answer is not None else "いつも平均"
    text = (
        f"{SPLIT_LABELS[split]}の {n:,} 行のうち, {mean}を返す場合より誤差が"
        f"小さい行が {better:,} 行, 大きい行が {worse:,} 行でした."
    )
    verdict = judged(level, text, p_value, split, n)

    return verdict


def count_of(row: dict[str, Any], column: str) -> Optional[int]:
    """
    評価の行から 0 以上の整数の数を取り出す関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行
    column: str
        列の名前

    Returns
    ----------
    count: Optional[int]
        0 以上の整数 (整数の値の float も含む). 他 (真偽値, 負, 小数,
        無い) は None
    """
    # 0 以上の整数だけ (真偽値は除外)
    value = row.get(column)
    count: Optional[int] = None
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        count = value
    elif isinstance(value, float) and value.is_integer():
        count = int(value)
    if count is not None and count < 0:
        return None

    return count


def verdict_from_row(row: dict[str, Any], split: str) -> Verdict:
    """
    判定の数を書いた評価の 1 行から判定する関数

    Parameters
    ----------
    row: dict[str, Any]
        評価の 1 行 (rows と, 分類は correct と trivial_correct, 回帰は
        better_rows と worse_rows)
    split: str
        使った分割 (test か valid)

    Returns
    ----------
    verdict: Verdict
        分類か回帰の判定. 数の形が違えば判定できない
    """
    # 行の数と単純な答え
    n = count_of(row, "rows")
    answer = answer_text(row.get("trivial_answer"))
    if n is None:
        return unknown(BAD_SHAPE)

    # 分類 (当たりの数)
    if "correct" in row or "trivial_correct" in row:
        k = count_of(row, "correct")
        k0 = count_of(row, "trivial_correct")
        if k is None or k0 is None or k > n or k0 > n:
            return unknown(BAD_SHAPE)
        return judge_classification(n, k, k0, split, answer)

    # 回帰 (誤差の小さい行と大きい行の数)
    better = count_of(row, "better_rows")
    worse = count_of(row, "worse_rows")
    if better is None or worse is None or better + worse > n:
        return unknown(BAD_SHAPE)
    verdict = judge_regression(n, better, worse, split, answer)

    return verdict


def verdict_of(evaluations: list[Evaluation]) -> Verdict:
    """
    実験の評価から結果の良し悪しを判定する関数

    Parameters
    ----------
    evaluations: list[Evaluation]
        実験の評価 (evaluations/ を読んだもの)

    Returns
    ----------
    verdict: Verdict
        テスト用 (無ければ確認用) の trivial_<分割> の 1 行目で判定した
        結果. どちらも無ければ判定できない
    """
    # 名前と分割の合う評価を, テスト用を先に探す
    by_name = {evaluation.name: evaluation for evaluation in evaluations}
    for name, split in VERDICT_EVALUATIONS:
        evaluation = by_name.get(name)
        if evaluation is None or evaluation.split != split:
            continue
        if evaluation.kind != "table" or evaluation.total_rows != 1:
            return unknown(BAD_SHAPE)
        return verdict_from_row(evaluation.rows[0], split)
    verdict = unknown(NOT_RECORDED)

    return verdict


def read_table(path: Path) -> Optional[Evaluation]:
    """
    評価のファイルを, リンクをたどらずに読む関数

    Parameters
    ----------
    path: Path
        evaluations/<名前>.json

    Returns
    ----------
    evaluation: Optional[Evaluation]
        評価. 無いファイルは None

    Raises
    ----------
    ValueError
        リンク, 普通でないファイル, 大きすぎるファイル, JSON でない
        ファイル, 形の違う中身
    OSError
        読めないファイル
    """
    # 無いファイルは記録していないものと同じ
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("普通のファイルではありません")
    if info.st_size > MAX_EVALUATION_BYTES:
        raise ValueError("ファイルが大きすぎます")

    # 確かめた後にリンクへ替えられても外を読まない開き方
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(
        os, "O_NONBLOCK", 0
    )
    descriptor = os.open(path, flags)
    with os.fdopen(descriptor, "rb") as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise ValueError("普通のファイルではありません")
        raw = file.read(MAX_EVALUATION_BYTES + 1)
    if len(raw) > MAX_EVALUATION_BYTES:
        raise ValueError("ファイルが大きすぎます")
    data = json.loads(raw.decode("utf-8"))

    # 名前, 種類, 行 (辞書の並び) を持つ中身だけ
    if not isinstance(data, dict):
        raise ValueError("形が違います")
    name = data.get("name")
    split = data.get("split")
    rows = data.get("rows")
    if not isinstance(name, str) or not isinstance(rows, list) or not all(
        isinstance(row, dict) for row in rows
    ):
        raise ValueError("形が違います")
    kind = "curve" if data.get("kind") == "curve" else "table"
    evaluation = Evaluation(
        name=name, split=split if isinstance(split, str) else None,
        kind=kind, rows=rows, total_rows=len(rows)
    )

    return evaluation


def read_verdict(run_dir: Path) -> Verdict:
    """
    実験の判定の数の評価 (evaluations/trivial_<分割>.json) だけを読んで
    結果の良し悪しを判定する関数

    Parameters
    ----------
    run_dir: Path
        実験のディレクトリ

    Returns
    ----------
    verdict: Verdict
        判定. 評価を読めなければ判定できない
    """
    # 評価の置き場がリンクか無ければ記録していないものと同じ
    folder = run_dir / EVALUATIONS_DIR
    if folder.is_symlink() or not folder.is_dir():
        return unknown(NOT_RECORDED)

    # 判定に使う名前のファイルだけ (大文字と小文字を区別しない置き場の
    # 名前も拾う)
    names = {f"{name}.json".casefold() for name, _ in VERDICT_EVALUATIONS}
    evaluations: list[Evaluation] = []
    try:
        files = sorted(
            path for path in folder.iterdir()
            if path.name.casefold() in names
        )
        for path in files:
            evaluation = read_table(path)
            if evaluation is not None:
                evaluations.append(evaluation)
    except (OSError, ValueError, UnicodeDecodeError):
        return unknown(UNREADABLE)
    if not evaluations:
        return unknown(NOT_RECORDED)
    verdict = verdict_of(evaluations)

    return verdict
