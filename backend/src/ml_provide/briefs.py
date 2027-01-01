import logging
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from typing import Any, Optional, TypeGuard, Union

from ml_quest import METRIC_NAMES
from ml_quest.verdict import (
    CHOSEN_TITLES,
    LEVEL_BADGES,
    PARTIAL_BEFORE,
    PLAIN_ADVICE,
    PLAIN_TITLE,
    PLAIN_UNCLEAR,
    TITLES,
    UNTESTED_NAMED,
    UNTESTED_TITLES,
    UNTESTED_UNCLEAR,
    MetricRow,
    column_label,
    decision_verdict,
    judge_classification,
    judge_column,
    judge_decision_row,
    particle_ready,
)

from ml_provide.checks import FEW_ROWS, absent_current, acting_positive
from ml_provide.class_words import TRUTH_UNREAD, codes_read, label_text
from ml_provide.metric_table import (
    AMOUNT_METRIC,
    CLASS_METRIC,
    NAMED_AMOUNTS,
    beats,
    inflated_word,
    metric_better,
    metric_name,
    spaced_name,
)
from ml_provide.part_names import part_title
from ml_provide.rivals import (
    DEFAULT_CURRENT,
    GIVE_COLUMN,
    GIVE_PAST,
    LEARN_AGAIN,
    RESTORE_SOURCE,
    UNIT_NOTE,
)
from ml_provide.skips import graphs_text, skip_text
from ml_provide.splits import SPLIT_CHANGED, SPLIT_SAME
from ml_provide.terms import PARTICLES as TERMS_PARTICLES
from ml_provide.trained_rows import (
    DOUBT_NO_SPLIT,
    DOUBT_ROWS,
    DOUBT_SOURCE,
    DOUBT_SPLIT,
)
from ml_provide.value_units import UNIT_NOTES, UNSCALED_WHY, UNSURE
from ml_provide.verdict_names import REASON_HEADINGS, REASON_HEADS
from ml_provide.written_texts import UNCOMPARED as TEXT_UNCOMPARED
from ml_provide.written_texts import read_next, written_lines

LOGGER = logging.getLogger(__name__)

# 1 期先から N 期先までの全てを当てるデータセットの, 当てた列の名前 (元の列の
# 名前と, 何期先か)
LEAD_COLUMN = re.compile(r"(.+)_lead([1-9][0-9]*)")

# 行動の言い方の頭に来る助詞 (ML-Quest の TERMS_PARTICLES. 1 文字ずつの組にし,
# 「action not in」で助詞だけの言い方かを見る)
PARTICLES = tuple(TERMS_PARTICLES)

# 保留 (結論で予測を使わない行) と, 予測しなかった行の判断の名前
HELD = "保留"
UNPREDICTED = "予測なし"

# 基準と同じ値のときの理由の箇条 (画面の箇条書きの「、」「。」の文)
TIE_POINT = "同じ値なので、当てにしてよい差がありません。"

# 学習・評価の相手の一部を渡した表で数え直せず, 学習のときの判定も無い
# ときの理由と次にすること (灰. 数え直せた相手だけで判定すると, 最も
# 手強い相手と比べていない判定になるため)
UNCOUNTED_REASON = (
    "学習のときの判定がありません。学習・評価の相手の一部は渡した表で数え"
    "直せないので、この表だけでは判定しません。"
)
UNCOUNTED_NEXT = (
    "学習・評価の段階で実験の判定が出ているかを確かめてください。"
)

# 元の単位に戻せずに外した相手がある結果で, 残った相手に負けてはおらず, 学習の
# ときの判定も無いときの理由 (灰. 外した相手の方が手強いことがあるため)
UNRESTORED_REASON = (
    "学習のときの判定がありません。比べる相手の一部は元の単位に戻せず比べていな"
    "いので、この表だけでは判定しません。"
)

# 今のやり方をデータの上の決まりで答えたのに, 渡した表では比べられなかった
# ことの箇条. 学習のときにも比べていなければ, 理由の文にする (灰. 常に同じ値を
# 返すモデルに勝っただけで, 今のやり方より良いとは言えないため)
ABSENT_POINT = "{name}とは、{reason}ので比べていません。"
ABSENT_REASON = ABSENT_POINT + "この表だけでは判定しません。"
UNJUDGED = "学習のときの判定がありません。"

# 渡した表か, 学習の後に書き出し直したテスト用の分割に, 学習に使った件が混ざって
# いるかもしれない (learned_doubt) ときの理由 (灰) と, 理由ごとの次にすること
DOUBT_REASON = (
    "渡した表に学習に使った件が混ざっているかもしれないので、この表だけでは"
    "判定しません。"
)
CHANGED_REASON = (
    "学習の後にデータセットが書き出し直されていて、テスト用の分割に学習に使った"
    "件が混ざっているかもしれないので、この結果だけでは判定しません。"
)
LEARN_NOW = "今のデータセットで学習し直してから、推論し直してください。"
DOUBT_STEPS = {
    DOUBT_SOURCE: RESTORE_SOURCE,
    DOUBT_ROWS: (
        "テスト用の分割で推論し直すと、学習に使っていない件だけで確認できます。"
    ),
    DOUBT_NO_SPLIT: LEARN_NOW,
    DOUBT_SPLIT: LEARN_NOW,
}

# 学習のときの判定が無く, 今のやり方と比べていない結果で, テスト用の分割なら
# 比べられるときの次にすること (学習し直さなくても判定できるため)
SPLIT_AGAIN = (
    "テスト用の分割で推論し直すと、今のやり方より良いかを判定できます。"
)

# 正解と比べた件が FEW_ROWS より少なく, 良いとも悪いとも言い切らないときの理由
# と, 次にすること
FEW_REASON = (
    "正解と比べられたのが {count} 件だけなので、この結果だけでは判定しません。"
)
FEW_NEXT = "正解の分かる件を増やした表で推論し直すと、判定できます。"

# 比べた結果で学習のときの判定を変えなかったことの箇条. 件が少ないときと,
# ここで比べたら今のやり方より良かったとき. 渡した表と, 学習のときのままと
# 確かめられない分割は, 値を書き換えた件を学習に使った件と見分けられない. 学習の
# ときのままの分割も, 学習のときの評価の代わりにはしない (列や損得など, 学習の
# ときに比べる相手と数え方を, ここでは全てそろえられないため)
UNCHANGED = "ので、結論は変えていません。"
FEW_POINT = "正解と比べられたのが {count} 件だけな" + UNCHANGED
GIVEN_POINT = (
    "{name}の{measure}は {current}、モデルは {value} ですが、{why}" + UNCHANGED
)
UNSURE_WHY = "渡した表に学習に使った件が混ざっていないとは言い切れない"
FRESH_WHY = "学習のときの評価では今のやり方と十分に比べていない"

# 最も手強い相手でない今のやり方の数の箇条の, 名前に続ける文
CURRENT_TOLD = "とも比べました。"

# 推論した行の呼び名 (渡した表と, 元のデータセットのテスト用の分割)
GIVEN = "渡した表"
SPLIT = "テスト用の分割"

# 判定の文が比べるためにすることを言うときの文の頭と, 次にすることにするとき
# の頭 (何と比べるのかを, その文だけで分かるようにする)
ADVICE_HEADS = ("比べるには、", "今のやり方と比べるには、")

# 前の学習のスクリプトが, 今のやり方と一部の行でしか比べられなかったことの文
# (行の数と単位の後. どの行かを行番号で決める前の表だけに付く)
PARTIAL_TAIL = PARTIAL_BEFORE.rsplit("}", 1)[-1]

# 差が偶然の範囲なので黄にした判定の見出しの終わり (「<相手>と差があるとは
# 言えません」). 他の見出しの黄は, 評価に足りない所がある
NO_GAP_TITLE = CHOSEN_TITLES["unclear"].rsplit("}", 1)[-1]

# 元の実験の判定を結論にしたとき, 推論した表の判定の文の代わりに, 推論
# した表の数の後に添える文 (結論の色を決めなかった数に判定の言葉を
# 付けないため)
REFERENCE_POINT = (
    "渡した表の数は参考です。結論の判定は、学習のときの評価で出しています。"
)

# 列の出力でない結果の, 正解の列と比べないことの箇条 (元の実験の判定が
# 無いときの灰の理由)
OUTPUT_UNCOMPARED = "出力が列でないので、正解の列と比べていません。"
# 書いた式で求めた値の結果の, 正解と比べないことの箇条 (上の箇条の代わり.
# 形が正解と同じでも, 縮めた画像のように正解と別のものがあるため)
FORMULA_UNCOMPARED = (
    "書いた式で求めた値は、データの正解と同じものとは限らないので、正解とは"
    "比べていません。"
)
# グラフの表を渡す式の答えの, 並ぶ表の名前から, 数えるものと数え方
ANSWER_UNITS = {"nodes": ("頂点", "個"), "edges": ("辺", "本"),
                "graphs": ("グラフ", "枚")}
# 列の出力でない結果で, 元の実験の判定を結論にしたときの断り (上の箇条の
# 代わり. 渡したデータで確かめた判定と取り違えないため)
OUTPUT_REFERENCE = (
    "この出力は渡したデータの正解と比べられないので、学習のときの評価で"
    "判定しています。"
)
# 列の出力でない結果 (文, 時間の区間) で, 渡したデータの正解と比べた数
# (ML-Inference の truth_metric) があり, 元の実験の判定が無いときの灰の
# 理由. 正解と比べた数には比べる相手が無いので, 判定に使わない
TRUTH_UNJUDGED = (
    "比べる相手が無いので判定していません。渡したデータの正解と比べた数は"
    "参考です。"
)
# 元の実験の判定を結論にしたときに, 正解と比べた数か比べなかった理由の
# 箇条に添える文
TRUTH_REFERENCE = "結論の判定は、学習のときの評価で出しています。"
# 列の出力でない結果の, 学習のときの評価の分割ごとの言い方 (要約と同じく
# 件で数える. 入力が表でなく, ファイルのことが多いため)
OUTPUT_USES = {
    "test": "学習に使っていない件",
    "valid": "学習を止める時点を選ぶのに使った件",
}
# 列の出力でない結果の, 当てになるときと判定できないときの次にすること
OUTPUT_NEXT = "出力を見て、思った形になっているかを確認してください。"
# 1 件も推論できなかった結果の, 判定できない理由と次にすること
NOTHING_REASON = "推論できた件が無いので、判定できません。"
NOTHING_NEXT = (
    "推論しなかった理由を見て、渡すデータを直してから推論し直してください。"
)
# 音声の結果の, 当てになるときと判定できないときの次にすること (出力は
# 見るのでなく, 入力と聞き比べて確かめるため)
AUDIO_NEXT = (
    "1 件ずつ入力と出力の音声を聞き比べて、思った音になっているかを確認して"
    "ください。"
)
# 長い録音を区間に分けて推論した音声の結果の, 次にすること (区間ごとでなく, 1 本につな
# いだ音声で確かめるため)
RECORDING_NEXT = (
    "録音ごとに入力と出力の音声を聞き比べて、思った音になっているかを確認して"
    "ください。"
)
# 数値の配列の結果の, 当てになるときと判定できないときの次にすること (順に,
# 渡したデータの正解と比べたときと, 比べていないとき)
ARRAY_NEXT = (
    "外れの大きい件から順に、どこがどれだけ外れているかを見て、使ってよいかを"
    "決めてください。"
)
ARRAY_LOOK_NEXT = (
    "1 件ずつ入力と予測を並べて見て、思った形になっているかを確認して"
    "ください。"
)
# 数値の配列の予測が元の単位の値でないときの, 判定できない理由と, 渡した
# データの正解と比べた数を出さない理由 ({why} は UNSCALED_WHY)
UNSCALED_REASON = "{why}ので、このままでは元の単位の値として読めません。"
UNSCALED_TRUTH = "{why}ので、渡したデータの正解と比べた数は使えません。"
# 渡したデータに正解の配列が無い理由の文 (ML-Inference の文) の, 画面に無い欄を
# 指す終わりと, 言い換え
MISSING_FIELD = "か、読み込みの設定の「正解の配列」で選んでください。"
MISSING_FIELD_FIXES = (
    (f"する{MISSING_FIELD}", "してください。"),
    (f"す{MISSING_FIELD}", "してください。"),
)
# 渡したデータの正解と比べなかった理由の文の, 比べるための直し方の始まり
COMPARE_ADVICE = "比べるときは、"
# 列の出力でない結果の, 差がはっきりしないときと当てにならないときの次に
# すること (入力は列でないことが多いので, 列でなくモデルの定義を見直す)
OUTPUT_UNCLEAR_NEXT = (
    "学習に使うデータを増やすか、モデルの定義を見直して、学び直してください。"
)
OUTPUT_RETRY_NEXT = (
    "正解の付け方とモデルの定義を見直してから、学び直してください。"
)

# 学び直す前の見直しの次にすること (分類と量で同じ文)
RETRAIN_NEXT = "正解の付け方と使う列を見直してから、学び直してください。"

# 正解のある表を頼む次にすること
TARGET_NEXT = "正解のある表を渡して、当たるかを確認してください。"

# 学習に使った件しか比べられないときの次にすること
LEARNED_NEXT = (
    "学習に使っていない件 (テスト用に分けた件や、新しく集めた件) で推論して、"
    "当たるかを確認してください。"
)

# 答え合わせで当てになるときの次にすること (比べた行は入力の表の中の
# 短い期間だけのため)
AHEAD_NEXT = (
    "答えの日付が過ぎるたびに、その日までの表で推論し直して答え合わせを"
    "続けてください。"
)

# 判定の色 (ML-Quest の判定の level) から, 結論のラベル (要約の verdict)
# への対応. 黄と灰はどちらも unknown (画面の語と色は level から決める)
LEVEL_VERDICTS = {
    "good": "reliable", "bad": "unreliable", "unclear": "unknown",
    "unknown": "unknown",
}

# ラベルのキー (verdict) から判定の色への対応 (色が決まる前の要約の, 理由の
# 文の頭を引くため. unknown は黄か灰かが決まらないので頭を付けず,
# aligned_brief が色から付ける)
VERDICT_LEVELS = {"reliable": "good", "unreliable": "bad"}

# 最良を選ぶ指標をその他にした段の断り (書き出す学習のスクリプトは記録せず,
# 最良のモデルを代わりの指標で選ぶ. 断りが無いと, 代わりの指標の結果を
# 課題の指標の結果と取り違えるため)
OTHER_METRIC_KEY = "を記録しません。最良のモデルは代わりに"
OTHER_METRIC = (
    f"{{head}}はその他の指標 {{name}} {OTHER_METRIC_KEY}"
    "「{stand_in}」で選んでいます。"
)
# テンプレートが記録しない表の指標 (mIoU など) の断り (その他と呼ばない)
LISTED_METRIC = (
    f"{{head}}は {{name}} {OTHER_METRIC_KEY}「{{stand_in}}」で選んでいます。"
)

# その他の指標の断りの頭 (段の無い結果と, 段をつないだ結果)
OTHER_METRIC_HEAD = "書き出した学習のスクリプト"
OTHER_METRIC_PART = "{part}の学習のスクリプト"

# 成功の基準を書いた問題で, その他の指標の断りに足す文
OTHER_METRIC_SUCCESS = (
    "成功の基準を {name} で書いているなら、この結果からはその基準を"
    "満たしたかを判定できません。"
)

# 灰の理由の文の頭から外す接続の語 (前の文が無いのに接続の語で始まるため)
BUT = "ただし、"


def head_of(verdict: str) -> str:
    """
    要約を組み立てるときの, 理由の文の頭 (「当てになる。」など) を返す関数

    Parameters
    ----------
    verdict: str
        ラベルのキー (reliable, unreliable, unknown)

    Returns
    ----------
    head: str
        判定の言葉と「。」. unknown は黄か灰かが決まらないので空の文字
        (aligned_brief が判定の色から付ける)
    """
    level = VERDICT_LEVELS.get(verdict)
    head = f"{REASON_HEADS[level]}。" if level is not None else ""

    return head


def reason_body(reason: str) -> str:
    """
    理由の文から, 頭の判定の言葉を除いた続きを返す関数

    Parameters
    ----------
    reason: str
        理由の文

    Returns
    ----------
    body: str
        頭の判定の言葉 (REASON_HEADS の語と「。」) を除いた続き. 頭が
        無ければそのまま
    """
    for head in REASON_HEADS.values():
        if reason.startswith(f"{head}。"):
            return reason[len(head) + 1:]

    return reason


def headed_reason(reason: str, level: str) -> str:
    """
    理由の文の頭を, 判定の色の言葉にそろえる関数

    Parameters
    ----------
    reason: str
        理由の文 (頭の判定の言葉は有っても無くてもよい)
    level: str
        判定の色 (good, unclear, bad, unknown)

    Returns
    ----------
    headed: str
        緑, 黄, 赤は色の言葉と「。」から始まる文. 灰は頭を付けず, 何が
        足りないかから始める (先頭の「ただし、」も外す)
    """
    body = reason_body(reason)
    if level in REASON_HEADS:
        return f"{REASON_HEADS[level]}。{body}"
    if body.startswith(BUT):
        body = body[len(BUT):]

    return body


# 差がはっきりしないときの次にすること (テスト用の分割か比べた行で, 偶然の
# 範囲の差しか無いため)
UNCLEAR_NEXT = (
    "学習に使うデータを増やすか、使う列を見直して学び直してください。"
)

# 予測を使わずに決める場合と比べていないので黄になった, 前の実験の次にすること
# (データを増やしても比べられないため. 判定の文の外でも何と比べるのかが
# 分かるように, 頭を補う)
PLAIN_NEXT = "予測を使わずに決める場合と" + PLAIN_ADVICE

# 行ごとの差を記録していない前の結果の, 差を確かめられない理由
NO_DIFFS = "行ごとの差を記録していないので、差があるか確認できません。"

# 行ごとの差を記録していない前の結果の次にすること
RECHECK_NEXT = "同じ表で推論し直すと、差があるかを確認できます。"

# 決め直した損得では, 学習のときの判定を使えないときの理由と次にすること
CHANGED_REASON = (
    "決め直した損得では、まだ判定していません。問題の設定に反映して"
    "学習し直すと判定が出ます。"
)
CHANGED_NEXT = (
    "決め直した損得を問題の設定に反映して学習し直し、推論パッケージを"
    "作り直してください。"
)

# 意思決定の決め方で, 損得と境目に入らない項目 (件数と費用の上限は, 境目
# を越えた行から選ぶときだけに使うため. ML-Quest の decision_threshold と
# 同じ)
LIMIT_KEYS = frozenset({"budget", "budget_cost", "capacity"})

# 検索のテンプレートの評価の分割の呼び方 (検索のテンプレートは学習しないので, 検証用の
# クエリは索引と分けただけの写真で, 学習を止める時点の選択には使わない)
SEARCH_USE = "索引と分けた検証用のクエリの写真"
# 検索の結果の, 当てになるときと差がはっきりしないときの次にすること
# (灰のときも同じ. 学び直す学習が無いため, 並べた写真を見て確認)
SEARCH_NEXT = "並べた写真を見て、似ているかを確認してください。"
# 検索の結果の, 当てにならないときの次にすること (学び直す学習が無いため,
# テンプレートの config で変えられる種類の付け方と学習済みのモデルの見直し)
SEARCH_RETRY_NEXT = (
    "写真の種類の付け方を見直すか、埋め込みを作る学習済みのモデルを変えて、"
    "索引を作り直してください。"
)
# 効果の結果の, 当てになるときと当てにならないときの次にすること
UPLIFT_NEXT = "配る前に少数の人で試験をして、実際の効果を確認してください。"
UPLIFT_RETRY_NEXT = (
    "配る前に少数の人で試験をして効果を確認するか、効果の見える列を"
    "足して学び直してください。"
)
# 効果の学習の評価は良いが, 渡した表で数え直した Qini 係数が 0 以下のときの
# 理由 (結論を黄に下げ, 箇条の先頭にも置く)
UPLIFT_MEASURED_WORSE = (
    "学習の評価では良い結果でしたが、渡した表で数え直すと、でたらめに配るより"
    "良くありません。"
)
# 渡した表で数え直した Qini 係数が 0 以下のときの効果の箇条 (uplift_points)
UPLIFT_MEASURED_POINT = "渡した表で数え直すと、でたらめに配るより良くありません。"
# 渡した表で数え直した Qini 係数の信頼区間が 0 を含むときの効果の箇条
UPLIFT_MEASURED_CHANCE = (
    "渡した表で数え直すと、でたらめに配る場合との差は偶然の範囲です。"
)
# 渡した表で数え直した Qini 係数の信頼区間が全て 0 より下のときの理由 (結論を赤に
# 下げ, 箇条の先頭にも置く)
UPLIFT_MEASURED_BAD = (
    "渡した表で数え直すと、でたらめに配るより悪く、偶然の差とは言えません。"
)
# ランキングの結果の, 比べる基準が無いことの箇条と, 元の実験の判定を結論に
# したときにその箇条に替える文 (渡した表の割合は参考にとどめる)
RANKING_UNJUDGED = "比べる基準が無いので、良し悪しは決めません。"
RANKING_REFERENCE = (
    "渡した正解の反応の表では人気順と比べていないので、この割合は参考です。"
)
# ランキングの結果の, 当てになるときと, それ以外の次にすること (テンプレートは
# ユーザーとアイテムの番号だけで学ぶので, 列でなく反応の記録とモデルを見直す)
RANKING_NEXT = "並べたアイテムを見て、ユーザーに合うかを確認してください。"
RANKING_RETRY_NEXT = (
    "反応の記録を増やすか、モデルの定義を見直して、学び直してください。"
)
# ランキングの結果の, 正解の反応の表を渡していないときの次にすること
RANKING_TABLE_NEXT = (
    "推論の画面で正解の反応の表を選ぶと、上位に入った正解の割合を数えます。"
)
# 需要と異常の結果の, 当てになるときの次にすること
DEMAND_NEXT = "発注する前に、新しい期間でも損が小さいか確認してください。"
ANOMALY_NEXT = (
    "人が確認した記録と見比べて、回したものが本当に異常かを調べてください。"
)
# 需要と異常の結果の, 比べる相手より良かったことの箇条 (結論が緑でなければ
# 外す)
DEMAND_BETTER = "前の期間と同じ数より、損が小さいです。"
# 需要の判定で比べる損の名前 (実験の評価の表の見出しと同じ, ML-Quest の
# 指標の名前)
ORDER_COST_NAME = METRIC_NAMES["order_cost"]
ANOMALY_BETTER = "でたらめに選ぶより、異常を上に並べられます。"
# 基準と同じ値のときに添える理由
TIE_REASON = "同じでは当てにしてよい差が無いためです。"

# 比べる相手が無いときの次にすること
NO_RIVAL_NEXT = (
    "学習・評価の段階で評価の表が残っている実験から推論パッケージを作ると、"
    "答え合わせの判定を確認できます。"
)

# 比べる相手の言い方 (学習・評価の判定と同じ)
TRIVIAL_AMOUNT = "学習用のデータから作った、常に同じ値を返すモデル"

# 選んだ指標が accuracy でない分類で, 渡した表を何で比べたかを言う箇条の頭
CHOSEN_METRIC_HEAD = "渡した表では、問題の設定で選んだ"

# 何と比べたかの箇条の頭 (学習の評価の判定に合わせて箇条を絞るときも残す).
# 問題の設定で答えた比べる相手の箇条は ML-Quest の UNTESTED_NAMED の文なので,
# 頭もコピーせずにその文から取る
RIVAL_HEADS = (
    "学習・評価の判定と同じ", "比べる相手は、学習・評価の判定と同じ",
    CHOSEN_METRIC_HEAD,
    UNTESTED_NAMED.split("{", 1)[0],
)

# ML-Quest の分類の判定の文で, 相手の accuracy を言う 3 つの形 (上回った,
# でも当たる, 偶然の範囲. judge_classification の文の終わり)
RIVAL_SHOWN = re.compile(
    r" \((\d+\.\d%)\) を上回りました|でも (\d+\.\d%) 当たります"
    r"|は (\d+\.\d%) です"
)

# 数え直せた相手を言う箇条の頭 (渡した表の数を外すときは, 数え直しの
# 話だけが残らないように, この箇条も外す)
COUNTED_HEAD = "数え直せた相手"


def is_number(value: Any) -> TypeGuard[Union[int, float]]:
    """
    値が有限の数 (真偽値を除く) かを返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    number: bool
        有限の数か
    """
    number = (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value)
    )

    return number


def rounded(value: float, digits: int) -> Decimal:
    """
    値を小数 digits 桁に四捨五入する関数 (2 進の値のまま丸める)

    Parameters
    ----------
    value: float
        値
    digits: int
        小数の桁

    Returns
    ----------
    found: Decimal
        丸めた値
    """
    found = Decimal(value).quantize(
        Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP
    )

    return found


def count_text(value: Any) -> str:
    """
    行の数を 3 桁ごとのカンマ付きで書く関数

    Parameters
    ----------
    value: Any
        行の数

    Returns
    ----------
    text: str
        書いた数 (数でなければ文字にしたもの)
    """
    if not is_number(value):
        text = str(value)
        return text
    text = f"{int(rounded(float(value), 0)):,}"

    return text


def value_text(value: float) -> str:
    """
    予測の値を見やすい桁で書く関数 (大きな値は整数, 小さな値は指数の形,
    他は小数 4 桁まで)

    Parameters
    ----------
    value: float
        値

    Returns
    ----------
    text: str
        書いた値
    """
    size = abs(value)
    if size >= 1000:
        text = f"{int(rounded(value, 0)):,}"
    elif float(value).is_integer():
        text = str(int(value))
    elif size < 1e-3:
        mantissa, exponent = f"{value:.3e}".split("e")
        text = f"{mantissa}e{int(exponent):+d}"
    else:
        text = f"{rounded(value, 4):f}".rstrip("0").rstrip(".")

    return text


def short_text(value: float) -> str:
    """
    結論の 1 文に書く値を, 有効数字 4 桁で書く関数 (ML-Inference の結論の
    文と同じ桁. 1,000 以上と 0.001 未満は value_text と同じ)

    Parameters
    ----------
    value: float
        値

    Returns
    ----------
    text: str
        書いた値
    """
    size = abs(value)
    if size >= 1000 or size < 1e-3 or float(value).is_integer():
        text = value_text(value)
    else:
        text = f"{value:.4g}"

    return text


def percent_text(share: float) -> str:
    """
    割合を「30 %」のように % で書く関数 (小数 1 桁まで)

    Parameters
    ----------
    share: float
        割合

    Returns
    ----------
    text: str
        書いた割合
    """
    found = f"{rounded(share * 100, 1):f}"
    text = f"{found.removesuffix('.0')} %"

    return text


def mapping(value: Any) -> dict[str, Any]:
    """
    辞書ならそのまま, 他は空の辞書を返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    found: dict[str, Any]
        辞書
    """
    found = value if isinstance(value, dict) else {}

    return found


def qini_of(value: Any) -> Optional[float]:
    """
    評価の辞書の Qini 係数を返す関数

    Parameters
    ----------
    value: Any
        評価の辞書

    Returns
    ----------
    qini: Optional[float]
        係数 (無ければ None)
    """
    found = mapping(value).get("qini")
    qini = float(found) if is_number(found) else None

    return qini


def uplift_headline(
    summary: dict[str, Any], decided_by: dict[str, Any]
) -> dict[str, Optional[str]]:
    """
    効果の結果の結論の 1 文と補足を返す関数 (画面の結論のカード. 常体で,
    数える単位は件)

    配る判断があれば配る件数を結論にし, 補足は配る数の上限. 無ければ
    見積もった件数を結論にする. 補足の終わりに効果が 0 より大きい行の
    割合を添える

    Parameters
    ----------
    summary: dict[str, Any]
        効果の結果のまとめ
    decided_by: dict[str, Any]
        意思決定の結果 (無ければ空)

    Returns
    ----------
    heads: dict[str, Optional[str]]
        headline (句点なし) と headline_note
    """
    treat = mapping(decided_by.get("summary"))
    acted, budget = treat.get("acted"), treat.get("budget")
    notes: list[str] = []
    if str(mapping(decided_by.get("decision")).get("type")) == "treat" and (
        is_number(acted)
    ):
        headline = (
            f"効果の高い {count_text(acted)} 件に配る" if acted > 0
            else "配る相手はいない"
        )
        if is_number(budget):
            notes.append(f"配る数の上限は {count_text(budget)} 件です。")
    else:
        headline = f"{count_text(summary.get('predicted'))} 件の効果を見積もった"
    positive = mapping(summary.get("distribution")).get("positive")
    if is_number(positive):
        notes.append(
            f"効果が 0 より大きいのは {point_percent(positive)} です。"
        )
    heads = {"headline": headline, "headline_note": "".join(notes) or None}

    return heads


def measured_level(meta: dict[str, Any]) -> Optional[str]:
    """
    効果の結果で, 渡した表を使って数え直した Qini 係数の判定を返す関数

    推論したときに数えた Qini 係数の信頼区間 (`uplift.measured_interval`) が
    あれば信頼区間で決める. 信頼区間の無い結果は係数の符号で決める

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    level: Optional[str]
        good (信頼区間が全て 0 より上), chance (信頼区間が 0 を含む), bad (信頼区間が全て
        0 より下), 信頼区間の無い結果は good (0 より大きい) か untested (0 以下).
        数え直しが無ければ None
    """
    counted = qini_of(mapping(meta.get("summary")).get("measured"))
    if counted is None:
        return None
    interval = mapping(mapping(meta.get("uplift")).get("measured_interval"))
    found = interval.get("verdict")
    level: Optional[str]
    if found in ("good", "chance", "bad"):
        level = str(found)
    else:
        level = "good" if beats("qini", counted, 0.0) else "untested"

    return level


def uplift_points(
    test: Optional[float], counted: Optional[str]
) -> list[str]:
    """
    効果の結果の理由の箇条を返す関数 (画面の箇条書きの「、」「。」の文.
    Qini 係数の語は使わない)

    Parameters
    ----------
    test: Optional[float]
        分けて残した行の Qini 係数 (無ければ None)
    counted: Optional[str]
        渡した表で数え直した Qini 係数の判定 (measured_level. 無ければ
        None)

    Returns
    ----------
    points: list[str]
        箇条
    """

    points: list[str] = []
    if test is not None:
        # (Qini 係数の 0 はでたらめに配る場合. 上回るかは表の向きで決める)
        good = "良いです" if beats("qini", test, 0.0) else "良くありません"
        points.append(f"分けて残した行では、でたらめに配るより{good}。")
    else:
        points.append("分けて残した行の結果はありません。")
    if counted == "good":
        points.append("渡した表で数え直すと、でたらめに配るより良いです。")
    elif counted == "chance":
        points.append(UPLIFT_MEASURED_CHANCE)
    elif counted is not None:
        points.append(UPLIFT_MEASURED_POINT)
    else:
        points.append("渡した表での数え直しはありません。")

    return points


def measured_text(meta: dict[str, Any], qini: float) -> str:
    """
    渡した表で数え直した Qini 係数の数だけの文を返す関数 (判定の言葉は
    使わない. 元の実験の判定を結論にしたときの参考の数)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    qini: float
        数え直した Qini 係数

    Returns
    ----------
    text: str
        係数と, 信頼区間があればその幅の文
    """
    interval = mapping(mapping(meta.get("uplift")).get("measured_interval"))
    low, high = interval.get("low"), interval.get("high")
    text = f"渡した表で数え直した Qini 係数は {value_text(qini)} です。"
    if is_number(low) and is_number(high):
        text += (
            f"95% の信頼区間は {value_text(float(low))} から "
            f"{value_text(float(high))} です。"
        )

    return text


def uplift_brief(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    効果の結果の要約を返す関数

    判定は, 分けて残した行の Qini 係数が 0 以下か, 渡した表で数え直した
    Qini 係数の信頼区間が全て 0 より下なら当てにならない. それ以外で, 数え直した
    係数の信頼区間が 0 を含めば黄 (差がはっきりしない). 他は当てになる. 信頼区間の無い結果の数え
    直しは, 0 以下なら当てにならない. 係数は要約に出さない

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        要約 (効果の結果でなければ None)
    """
    summary = meta.get("summary")
    if meta.get("kind") != "uplift" or not isinstance(summary, dict) or (
        not isinstance(summary.get("top"), list)
    ):
        return None
    decided_by = mapping(meta.get("decision"))
    treat = mapping(decided_by.get("summary"))
    acted = treat.get("acted")
    if str(mapping(decided_by.get("decision")).get("type")) == "treat" and (
        is_number(acted)
    ):
        decided = (
            f"効果の高い {count_text(acted)} 行に配る案です。" if acted > 0
            else "配る行はありません。"
        )
    else:
        decided = (
            f"{count_text(summary.get('predicted'))} 行の効果を見積もりました。"
            "配る行は決めていません。"
        )
    heads = uplift_headline(summary, decided_by)
    test = qini_of(mapping(summary.get("evaluations")).get("test"))
    counted = measured_level(meta)
    if test is None and counted is None:
        brief = {
            "decided": decided,
            "verdict": "unknown",
            "reason": (
                "分けて残した行の結果も、"
                "渡した表で数え直した値もありません。"
            ),
            "next": (
                "処置と結果の列のある表を渡して、効果が出ているかを"
                "確認してください。"
            ),
            "points": [
                "分けて残した行の結果がありません。",
                "渡した表で数え直した値もありません。",
            ],
            **heads,
        }
        return brief

    def good(beaten: bool) -> str:
        return "良い結果でした" if beaten else "良くない結果でした"

    # (Qini 係数の 0 はでたらめに配る場合. 上回るかは表の向きで決める)
    tested = test is not None and beats("qini", test, 0.0)
    bad = (test is not None and not tested) or counted in ("bad", "untested")
    parts: list[str] = []
    if test is not None:
        parts.append(
            f"分けて残した行で確認すると、でたらめに配るより{good(tested)}"
        )
    if counted == "chance":
        parts.append(
            "渡した表で数え直すと、でたらめに配る場合との差は偶然の範囲でした"
        )
    elif counted is not None:
        # (数え直しの良し悪しは, 信頼区間か符号の判定で決まる)
        better = counted == "good"
        if test is None:
            parts.append(
                f"渡した表で数え直すと、でたらめに配るより{good(better)}"
            )
        elif better == tested:
            parts.append("渡した表で数え直しても同じでした")
        else:
            parts.append(f"渡した表で数え直すと{good(better)}")
    # 片方だけ測れたときは, どちらだけで確かめたかを添える
    if test is None:
        only = (
            "分けて残した行の結果は無いので、渡した表で数え直した値だけで"
            "確認しました。"
        )
    elif counted is None:
        only = (
            "渡した表での数え直しは無いので、分けて残した行だけで"
            "確認しました。"
        )
    else:
        only = ""
    verdict = (
        "unreliable" if bad else "unknown" if counted == "chance"
        else "reliable"
    )
    brief = {
        "decided": decided,
        "verdict": verdict,
        "reason": f"{head_of(verdict)}{'、'.join(parts)}。{only}",
        "points": uplift_points(test, counted),
        **heads,
        "next": UPLIFT_NEXT if verdict == "reliable" else UPLIFT_RETRY_NEXT,
    }
    if counted == "chance" and not bad:
        # 数はそろって比べたが差が偶然の範囲なので黄. 色を付けないと,
        # 元の実験の判定が無いときに unknown から灰になるため
        brief["level"] = "unclear"
    # 元の実験の判定を結論にし, 数え直しが結論の色を変えないときの箇条
    # (数え直しの判定の文の代わりに, 係数の数と参考であることの文)
    measured_qini = qini_of(summary.get("measured"))
    first = uplift_points(test, counted)[0]
    if counted is not None and measured_qini is not None:
        brief["reference_points"] = [
            first, measured_text(meta, measured_qini), REFERENCE_POINT,
        ]
    # 分けて残した行で良いという箇条は, 学習の評価と同じ分割の Qini 係数
    # の符号で言う 2 つ目の判定なので, 緑でない結論からは外す
    # (followed_brief)
    if tested:
        brief["better_point"] = first

    return brief


def price_brief(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    値段の結果の要約を返す関数

    判定はいつも灰 (判定できない) にする. 値段を変えた後の売れた数は, 変えて
    売るまで分からないため. 理由の箇条には, 売れた数のずれ (渡した表で数えた
    値と, テスト用の分割の値) を添える

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        要約 (値段の結果でなければ None)
    """
    summary = meta.get("summary")
    if meta.get("kind") != "price" or not isinstance(summary, dict) or (
        "evaluations" not in summary
    ):
        return None
    decided_by = mapping(meta.get("decision"))
    chosen = mapping(decided_by.get("summary"))
    changed = chosen.get("changed")
    rows = count_text(summary.get("predicted"))
    notes: list[str] = []
    if str(mapping(decided_by.get("decision")).get("type")) == "price" and (
        is_number(changed)
    ):
        decided = (
            f"{rows} 件のうち {count_text(changed)} 件の値段を変える案です。"
            if changed > 0 else "値段を変えるものはありません。"
        )
        headline = (
            f"{count_text(changed)} 件の値段を変える" if changed > 0
            else "値段を変えるものはない"
        )
        raised, lowered = chosen.get("raised"), chosen.get("lowered")
        if changed > 0 and is_number(raised) and is_number(lowered):
            notes.append(
                f"上げるのは {count_text(raised)} 件、下げるのは "
                f"{count_text(lowered)} 件です。"
            )
        gain = chosen.get("gain")
        if is_number(gain) and gain > 0:
            # 利益は値段の列と同じ単位 (通貨は推論パッケージが持たない)
            notes.append(
                f"見込みの利益が {short_text(float(gain))} 増えます"
                " (値段の列と同じ単位)。"
            )
    else:
        decided = f"{rows} 件の売れる数を予測しました。値段は決めていません。"
        headline = f"{rows} 件の売れる数を予測した"
        mean = mapping(summary.get("units")).get("mean")
        if is_number(mean):
            notes.append(
                f"今の値段で売れる数の平均は {short_text(float(mean))} です。"
            )
    points = ["値段を変えた後の売れ行きは、変えて売るまで分かりません。"]
    # (キーは ML-Inference が結果に書くキー. 名前は指標の表から引く)
    mae = spaced_name("mae")
    measured = mapping(summary.get("measured")).get("mae")
    if is_number(measured):
        points.append(
            f"渡した表の売れた数との{mae}は {short_text(measured)} です。"
        )
    test = mapping(mapping(summary.get("evaluations")).get("test")).get("mae")
    if is_number(test):
        points.append(
            f"テスト用の分割では、売れた数の{mae}は {short_text(test)} です。"
        )
    brief = {
        "decided": decided,
        "verdict": "unknown",
        "reason": (
            "値段を変えた後の売れた数は、"
            "値段を変えて売るまで分かりません。"
        ),
        "next": (
            "全ての商品で変える前に、一部の商品で試して売れた数を"
            "確認してください。"
        ),
        "points": points[:3],
        "headline": headline,
        "headline_note": "".join(notes) or None,
    }

    return brief


def demand_brief(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    需要の結果の要約を返す関数

    判定は, テスト用の分割で, 選んだ発注の数での損の和 (発注の損) が,
    前の期間と同じ数を発注した場合の損の和を下回れば当てになり, 下回らなければ
    (同じ値も) 当てにならない. テスト用の分割の評価が無ければ灰.
    この判定を結論にするのは, 元の実験の判定が無い (灰) ときだけ
    (aligned_brief)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        要約 (需要の結果でなければ None)
    """
    summary = meta.get("summary")
    if meta.get("kind") != "demand" or not isinstance(summary, dict) or (
        "levels" not in summary
    ):
        return None
    decided_by = mapping(meta.get("decision"))
    order = mapping(decided_by.get("summary"))
    ordered = order.get("ordered")
    rows = count_text(summary.get("predicted"))
    notes: list[str] = []
    if str(mapping(decided_by.get("decision")).get("type")) == "order" and (
        is_number(ordered)
    ):
        decided = (
            f"{rows} 件のうち {count_text(ordered)} 件の商品を発注する案です。"
            if ordered > 0 else "発注する商品はありません。"
        )
        headline = (
            f"{count_text(ordered)} 件の商品を発注する" if ordered > 0
            else "発注する商品はない"
        )
        total, capped = order.get("total"), order.get("capped")
        if ordered > 0 and is_number(total):
            notes.append(f"発注の数の和は {short_text(float(total))} です。")
        if is_number(capped) and capped > 0:
            notes.append(f"上限に届いた商品は {count_text(capped)} 件です。")
    else:
        decided = (
            f"{rows} 件の商品の需要を予測しました。発注の数は決めていません。"
        )
        headline = f"{rows} 件の商品の需要を予測した"
        mean = mapping(summary.get("prediction")).get("mean")
        if is_number(mean):
            notes.append(
                f"需要の中央の予測の平均は {short_text(float(mean))} です。"
            )
    heads = {"headline": headline, "headline_note": "".join(notes) or None}
    test = mapping(mapping(summary.get("evaluations")).get("test"))
    cost, baseline = test.get("order_cost"), test.get("baseline_cost")
    if not (is_number(cost) and is_number(baseline)):
        brief = {
            "decided": decided,
            "verdict": "unknown",
            "reason": (
                "テスト用の分割の評価が"
                "ありません。"
            ),
            "next": TARGET_NEXT,
            "points": ["テスト用の分割の評価がありません。"],
            **heads,
        }
        return brief
    reliable = cost < baseline
    tie = TIE_REASON if cost == baseline else ""
    verdict = "reliable" if reliable else "unreliable"
    brief = {
        "decided": decided,
        "verdict": verdict,
        "reason": (
            f"{head_of(verdict)}テスト用の分割で、{ORDER_COST_NAME} "
            f"({short_text(cost)}) は、前の期間と同じ数を発注した場合 "
            f"({short_text(baseline)}) を"
            + ("下回ります。" if reliable else f"下回りません。{tie}")
        ),
        "next": DEMAND_NEXT if reliable else RETRAIN_NEXT,
        "points": [
            f"テスト用の分割では、{ORDER_COST_NAME}は {short_text(cost)} "
            "です。",
            f"前の期間と同じ数を発注すると、{ORDER_COST_NAME}は "
            f"{short_text(baseline)} になります。",
            DEMAND_BETTER if reliable
            else TIE_POINT if tie
            else "前の期間と同じ数より、損が大きいか同じです。",
        ],
        **heads,
    }
    # 結論が緑でないときに aligned_brief が外す, 比べる相手より良かった
    # ことの箇条
    if reliable:
        brief["better_point"] = DEMAND_BETTER

    return brief


def anomaly_brief(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    異常スコアの結果の要約を返す関数

    判定は, テスト用の分割で, 異常スコアの上位 K 件のうち本当の異常の
    割合 (precision_at_k) が, 分割の中の異常の割合 (でたらめに選んだ
    場合) を上回れば当てになり, 上回らなければ (同じ値も) 当てに
    ならない. 分割に異常が無いか, 評価が無ければ灰

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        要約 (異常スコアの結果でなければ None)
    """
    summary = meta.get("summary")
    if meta.get("kind") != "anomaly" or not isinstance(summary, dict) or (
        not isinstance(summary.get("top"), list)
    ):
        return None
    rows = count_text(summary.get("predicted"))
    beyond = summary.get("beyond_normal")
    decided_by = mapping(meta.get("decision"))
    triage = mapping(decided_by.get("summary"))
    acted = triage.get("acted")
    suspected = (
        f"{rows} 件のうち {count_text(beyond)} 件が異常の疑い"
        if is_number(beyond) else f"{rows} 件の異常スコアを出した"
    )
    if str(mapping(decided_by.get("decision")).get("type")) == "triage" and (
        is_number(acted)
    ):
        decided = (
            f"異常スコアの高い {count_text(acted)} 件を人の確認に回す案です。"
            if acted > 0 else "人の確認に回すものはありません。"
        )
        headline = (
            f"{count_text(acted)} 件を人の確認に回す" if acted > 0
            else "人の確認に回すものはない"
        )
        note = f"{suspected}。" if is_number(beyond) else None
    else:
        decided = (
            f"{rows} 件の異常スコアを出しました。人の確認に回すものは"
            "決めていません。"
        )
        headline = suspected
        note = None
    if is_number(beyond):
        # 疑いの線は学習用の正常の行の 99 % 点 (ML-Inference の
        # beyond_normal. 線の値は設定で変わらない)
        note = (note or "") + (
            "疑いは、スコアが学習の正常な行の上位 1% より高いもの。"
        )
    skipped = summary.get("skipped")
    if is_number(skipped) and skipped > 0:
        note = (note or "") + (
            f"スコアを出せなかったのは {count_text(skipped)} 件。"
            f"{skip_text(meta, skipped)}"
        )
    heads = {"headline": headline, "headline_note": note}
    test = mapping(mapping(summary.get("evaluations")).get("test"))
    found, total = test.get("precision_at_k"), test.get("rows")
    anomalies, k = test.get("anomalies"), test.get("k")
    if not (
        is_number(found) and is_number(total) and is_number(anomalies)
        and total > 0 and anomalies > 0
    ):
        brief = {
            "decided": decided,
            "verdict": "unknown",
            "reason": (
                "テスト用の分割に、異常の正解の"
                "付いた行がありません。"
            ),
            "next": "異常の正解を付けた行を足して学び直すと確認できます。",
            "points": ["テスト用の分割に、異常の正解の付いた行がありません。"],
            **heads,
        }
        return brief
    base = anomalies / total
    reliable = beats("precision_at_k", found, base)
    tie = TIE_REASON if found == base else ""
    verdict = "reliable" if reliable else "unreliable"
    top = f"上位 {count_text(k)} 件" if is_number(k) else "上位"
    brief = {
        "decided": decided,
        "verdict": verdict,
        "reason": (
            f"{head_of(verdict)}テスト用の分割で、異常スコアの{top}"
            f"のうち異常の割合 ({point_percent(found)}) は、でたらめに選んだ"
            f"場合 ({point_percent(base)}) を"
            + ("上回ります。" if reliable else f"上回りません。{tie}")
        ),
        "next": ANOMALY_NEXT if reliable else RETRAIN_NEXT,
        "points": [
            f"テスト用の分割では、{top}のうち {point_percent(found)} が異常です。",
            f"でたらめに選ぶと、異常は {point_percent(base)} です。",
            ANOMALY_BETTER if reliable else TIE_POINT if tie
            else "でたらめに選ぶ場合を上回りません。",
        ],
        **heads,
    }
    # 結論が緑でないときに aligned_brief が外す, 上回ったことの箇条
    if reliable:
        brief["better_point"] = ANOMALY_BETTER

    return brief


def cluster_brief(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    グループ分けの結果の要約を返す関数

    判定はいつも灰 (グループ分けには正解が無いため). 理由の
    箇条に, 学習のときのグループの安定性と, 中心から遠い行の数を添える

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        要約 (グループ分けの結果でなければ None)
    """
    summary = meta.get("summary")
    if meta.get("output_form") != "cluster" or not isinstance(summary, dict):
        return None
    rows = count_text(summary.get("predicted"))
    k = summary.get("k", mapping(meta.get("grouping")).get("k"))
    # 割り当てられなかった行があれば, 全体の件数から言う (表の件数と合わせる)
    skipped = summary.get("skipped")
    whole = (
        f"{count_text(summary.get('rows'))} 件のうち {rows} 件"
        if is_number(skipped) and skipped > 0 else f"{rows} 件"
    )
    headline = (
        f"{whole}を {count_text(k)} 個のグループに分けた" if is_number(k)
        else f"{whole}をグループに分けた"
    )
    groups = [
        item for item in summary.get("groups") or []
        if isinstance(item, dict) and is_number(item.get("group"))
        and is_number(item.get("share"))
    ]
    notes: list[str] = []
    if groups:
        largest = max(groups, key=lambda item: float(item["share"]))
        notes.append(
            f"最も多いのはグループ {largest['group']} で "
            f"{point_percent(float(largest['share']))} です。"
        )
    far = mapping(summary.get("far")).get("rows")
    if is_number(far) and far > 0:
        notes.append(f"中心から遠いものは {count_text(far)} 件です。")
    points = ["グループ分けには正解が無いので、正しさは確認できません。"]
    stability = mapping(summary.get("stability"))
    ari, baseline = stability.get("ari"), stability.get("ari_baseline")
    if is_number(ari) and is_number(baseline):
        points.append(
            "学習のとき、分け直しても同じ行どうしが同じグループに入る度合いは "
            f"{short_text(ari)} (最大 1。列をそのまま分けると "
            f"{short_text(baseline)}) です。"
        )
    if is_number(far):
        points.append(
            f"学習のときより中心から遠いものが {count_text(far)} 件あります。"
            if far > 0 else "学習のときより中心から遠いものはありません。"
        )
    brief = {
        "decided": f"{rows} 件をグループに割り当てました。",
        "verdict": "unknown",
        "reason": (
            "グループ分けには正解が無いので、"
            "正しさは確認できません。"
        ),
        "next": "グループの代表の行を見て、何のグループかを確認してください。",
        "points": points,
        "headline": headline,
        "headline_note": "".join(notes) or None,
    }

    return brief


def search_brief(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    検索の結果の要約を返す関数

    判定は, テンプレートの評価 (`summary.evaluation`) で, 上位 K 件に同じ種類の
    写真が入った割合 (Recall@K) が, 比べる相手の割合を上回れば当てに
    なり, 上回らなければ (同じ値も) 当てにならない. 索引の写真に種類が
    無く評価が無ければ灰. この判定を結論にするのは, 元の実験の
    判定が無いときだけ (aligned_brief)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        要約 (検索の結果でなければ None). 当てになるときは, 上回ったことの
        箇条を better_point にも残す (aligned_brief が結論の色を見て外す)
    """
    summary = meta.get("summary")
    if not isinstance(meta.get("search"), dict) or (
        not isinstance(summary, dict)
    ):
        return None
    rows = count_text(summary.get("predicted"))
    k = summary.get("k", mapping(meta.get("search")).get("k"))
    each = f" {count_text(k)} 件ずつ" if is_number(k) else ""
    notes: list[str] = []
    skipped = summary.get("skipped")
    if is_number(skipped) and skipped > 0:
        notes.append(
            f"探せなかった写真は {count_text(skipped)} 枚です。"
            f"{skip_text(meta, skipped, '枚')}"
        )
    over = summary.get("over_latency")
    if is_number(over) and over > 0:
        notes.append(
            f"待ち時間の上限を超えた写真は {count_text(over)} 枚です。"
        )
    heads = {
        "headline": f"{rows} 枚の写真に、似た写真を{each}並べた",
        "headline_note": "".join(notes) or None,
    }
    decided = f"{rows} 枚のクエリの写真に、似た写真を並べました。"
    evaluation = mapping(summary.get("evaluation"))
    found = evaluation.get("recall_at_k")
    base = evaluation.get("recall_at_k_baseline")
    if not (is_number(found) and is_number(base)):
        brief = {
            "decided": decided,
            "verdict": "unknown",
            "reason": (
                "索引の写真に種類が無いので、"
                "評価がありません。"
            ),
            "next": SEARCH_NEXT,
            "points": ["索引の写真に種類が無いので、評価がありません。"],
            **heads,
        }
        return brief
    name = evaluation.get("baseline") or "比べる相手"
    top = evaluation.get("k")
    top_text = f"上位 {count_text(top)} 件" if is_number(top) else "上位"
    reliable = beats("recall_at_k", found, base)
    tie = TIE_REASON if found == base else ""
    verdict = "reliable" if reliable else "unreliable"
    better = f"{name}より、同じ種類をよく見つけます。"
    brief = {
        "decided": decided,
        "verdict": verdict,
        "reason": (
            f"{head_of(verdict)}テンプレートの評価で、{top_text}に同じ種類の"
            f"写真が入った割合 ({point_percent(found)}) は、{name} "
            f"({point_percent(base)}) を"
            + ("上回ります。" if reliable else f"上回りません。{tie}")
        ),
        "next": SEARCH_NEXT if reliable else SEARCH_RETRY_NEXT,
        "points": [
            f"テンプレートの評価では、{top_text}に同じ種類が入った割合は "
            f"{point_percent(found)} です。",
            f"{name}では {point_percent(base)} です。",
            better if reliable else TIE_POINT if tie
            else f"{name}を上回りません。",
        ],
        **heads,
    }
    # 結論が緑でないときに aligned_brief が外す, 上回ったことの箇条
    if reliable:
        brief["better_point"] = better

    return brief


def ranking_share(meta: dict[str, Any]) -> Optional[float]:
    """
    ランキングの結果で, 正解の反応の表で数えた上位に入った正解の割合を
    返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    share: Optional[float]
        割合 (Recall@K). 正解の反応の表を渡していないか, 数えたユーザーが
        いなければ None
    """
    metrics = mapping(mapping(meta.get("ranking")).get("metrics"))
    recall, users = metrics.get("recall_at_k"), metrics.get("users")
    share = (
        float(recall) if is_number(recall) and is_number(users) and users > 0
        else None
    )

    return share


def ranking_brief(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    ランキングの結果の要約を返す関数

    判定は灰 (正解の反応の表で数えた割合はあっても, 人気順などの比べる
    基準が無いため). 理由の箇条に, 正解の反応の表で数えた値を添える.
    元の実験の判定があれば, aligned_brief がその色を結論にする

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        要約 (ランキングの結果でなければ None)
    """
    summary = meta.get("summary")
    if meta.get("output_form") != "ranking" or (
        not isinstance(summary, dict)
    ):
        return None
    rows = count_text(summary.get("predicted"))
    ranking = mapping(meta.get("ranking"))
    k = summary.get("k", ranking.get("k"))
    # 件数が無ければ「アイテムを並べた」(上位の件数を付けない)
    each = f"上位 {count_text(k)} 件ずつ" if is_number(k) else ""
    notes: list[str] = []
    skipped = summary.get("skipped")
    if is_number(skipped) and skipped > 0:
        notes.append(
            f"並べられなかったユーザーは {count_text(skipped)} 人です。"
            f"{skip_text(meta, skipped, '人')}"
        )
    share = ranking_share(meta)
    users = mapping(ranking.get("metrics")).get("users")
    counted = share is not None
    if share is not None:
        notes.append(f"正解の {point_percent(share)} が上位に入りました。")
        points = [
            f"正解の反応のある {count_text(users)} 人で数えると、上位に入った"
            f"正解は {point_percent(share)} です。",
            RANKING_UNJUDGED,
        ]
        reason = RANKING_UNJUDGED
    else:
        points = ["正解の反応の表を渡していません。"]
        reason = "正解の反応の表を渡していません。"
    brief = {
        "decided": f"{rows} 人のユーザーにアイテムを並べました。",
        "verdict": "unknown",
        "reason": f"{reason}",
        "next": RANKING_NEXT if counted else RANKING_TABLE_NEXT,
        "points": points,
        "headline": f"{rows} 人にアイテムを{each}並べた",
        "headline_note": "".join(notes) or None,
    }

    return brief


def output_brief(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    列の出力でない推論パッケージの結果 (領域, 表, 配列, 生成など) の要約を
    返す関数

    要約の判定は灰 (出力が列でないので, 正解の列と比べないため). 元の
    実験の判定があれば, aligned_brief でその色を結論にする (followed_rule).
    時間の区間の結果は, 見つけた区間の数も結論に入れる (segments_lines).
    音声の結果は, 書き出した音声の数と秒の合計を結論に入れる (audio_lines).
    言語モデルの結果は, 返事か続きを書いたことを結論にする (written_lines).
    書いた式で求めた値の結果は, 値の名前と, 学習した範囲の外の件があることを結
    論に, 式の文を箇条に入れる. 1 件も推論できなかった結果は, そのことを結論に
    する

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        要約 (列の出力の結果は None)
    """
    summary = meta.get("summary")
    if meta.get("column_output") is not False or (
        not isinstance(summary, dict)
    ) or not is_number(summary.get("predicted")):
        return None
    rows = count_text(summary.get("predicted"))
    skipped = summary.get("skipped")
    formula = mapping(meta.get("formula"))
    # 答えの表に行の無いグラフは, 件数に入らないので, 理由の文を必ず添える
    skipped_note = "".join([
        *(meta.get("skipped_sentences") or []),
        *([f"推論しなかったのは{answers_text(formula, skipped)}"
           f"{graphs_text(meta, skipped)}。{skip_text(meta, skipped)}"]
          if is_number(skipped) and skipped > 0 else [])
    ]) or None
    if summary["predicted"] == 0:
        return nothing_brief(formula, skipped_note)
    form = meta.get("output_form")
    decided, headline, note = (
        segments_lines(meta, rows, skipped_note) if form == "segments"
        else audio_lines(meta, rows, skipped_note) if form == "audio"
        else written_lines(meta, rows, skipped_note) if form == "text"
        else None
    ) or (f"{rows} 件を推論しました。", f"{rows} 件を推論した", skipped_note)
    # 書いた式で求めた値は, 何を求めたかと, 式と前処理の文も入れる
    if formula:
        given = answers_text(formula, summary["predicted"]).strip()
        found = f"{given}で「{formula['name']}」を求め"
        # 録音を区間に分けた結果は, 区間の数でなく, 渡した録音の数で言う
        recordings = meta.get("output_runs") if form == "audio" else None
        if recordings:
            found = f"録音 {len(recordings):,} 本の「{formula['name']}」を求め"
        decided, headline = f"{found}ました。", f"{found}た"
        # 学習した範囲の外の件は, 計算できても答えが大きく外れることがある
        note = "".join(
            [*(meta.get("outside_sentences") or []), note or ""]
        ) or None
    # 渡したデータの正解と比べた数は参考の数 (比べる相手が無いので判定に
    # 使わない). 比べなかったときは ML-Inference の理由の文
    measured, unmeasured = truth_texts(meta)
    point = measured or unmeasured or uncompared_point(meta)
    reason = TRUTH_UNJUDGED if measured else point
    brief = {
        "decided": decided,
        "verdict": "unknown",
        "reason": reason,
        "next": output_next(meta),
        "points": [point, *(formula.get("sentences") or [])],
        "headline": headline,
        "headline_note": note,
        **({"measures": [{"text": measured, "role": "other"}]}
           if measured else {}),
    }

    return brief


def answers_text(formula: dict[str, Any], count: Any) -> str:
    """
    答えの数を, 答えの並ぶ表に合わせた数え方で言う関数

    Parameters
    ----------
    formula: dict[str, Any]
        書いた式の記録 (グラフの表を渡す式は tables を持つ. 式でない結果は空)
    count: Any
        答えの数

    Returns
    ----------
    text: str
        頂点の表なら「頂点 25 個」, 辺の表なら「辺 60 本」など. ほかは「 9 件」
        (前の文字との間を空ける)
    """
    table = next((item.get("name") for item in formula.get("tables") or []
                  if item.get("answer")), None)
    label, unit = ANSWER_UNITS.get(str(table), ("", "件"))
    text = f"{label} {count_text(count)} {unit}"

    return text


def nothing_brief(
    formula: dict[str, Any], skipped_note: Optional[str]
) -> dict[str, Any]:
    """
    列の出力でない推論パッケージで, 1 件も推論できなかった結果の要約を返す
    関数

    Parameters
    ----------
    formula: dict[str, Any]
        書いた式の記録 (name と sentences. 式でない結果は空)
    skipped_note: Optional[str]
        推論しなかった件の数と理由の文 (渡した件が無ければ None)

    Returns
    ----------
    brief: dict[str, Any]
        要約 (判定は灰)
    """
    found = (
        f"「{formula['name']}」を 1 件も求められ" if formula
        else "1 件も推論でき"
    )
    brief = {
        "decided": f"{found}ませんでした。",
        "verdict": "unknown",
        "reason": NOTHING_REASON,
        "next": NOTHING_NEXT,
        "points": [*(formula.get("sentences") or [])],
        "headline": f"{found}なかった",
        "headline_note": skipped_note,
    }

    return brief


def uncompared_point(meta: dict[str, Any]) -> str:
    """
    列の出力でない結果の, 正解と比べないことの箇条を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    point: str
        書いた式で求めた値は FORMULA_UNCOMPARED, 言語モデルが書いた文は
        TEXT_UNCOMPARED, 他は OUTPUT_UNCOMPARED
    """
    point = (
        FORMULA_UNCOMPARED if meta.get("formula")
        else TEXT_UNCOMPARED if read_next(meta) else OUTPUT_UNCOMPARED
    )

    return point


def output_next(meta: dict[str, Any]) -> str:
    """
    列の出力でない結果の, 当てになるときと判定できないときの次にすることを
    返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    text: str
        出力の見方に合わせた文 (音声は聞き比べる. 言語モデルは返事を読む. 数値
        の配列は, 正解と比べた数があれば外れの大きい件から見る)
    """
    form = meta.get("output_form")
    reading = read_next(meta)
    if reading is not None:
        return reading
    if form == "audio":
        return RECORDING_NEXT if meta.get("output_runs") else AUDIO_NEXT
    if form != "array":
        return OUTPUT_NEXT
    measured, _ = truth_texts(meta)

    return ARRAY_LOOK_NEXT if measured is None else ARRAY_NEXT


def uncompared_reason(meta: dict[str, Any]) -> Optional[str]:
    """
    渡したデータの正解と比べなかった理由を, 画面でできる直し方だけにして返す
    関数

    画面に無い欄で選ぶ直し方は外す. 数値の配列の予測が元の単位の値でなければ,
    直しても比べられないので, 比べるための直し方を全て外す

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (truth_metric の reason は ML-Inference の文)

    Returns
    ----------
    text: Optional[str]
        比べなかった理由 (比べたか, 理由の記録が無ければ None)
    """
    reason = mapping(meta.get("truth_metric")).get("reason")
    text = reason.strip() if isinstance(reason, str) else ""
    if str(meta.get("value_unit")) in UNSCALED_WHY:
        text = text.partition(COMPARE_ADVICE)[0]
    for tail, fixed in MISSING_FIELD_FIXES:
        if text.endswith(tail):
            text = f"{text.removesuffix(tail)}{fixed}"

    return text or None


def truth_texts(meta: dict[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """
    列の出力でない結果の, 渡したデータの正解と比べた数の文と, 比べなかった
    理由を返す関数

    数は ML-Inference が推論のときに数えた truth_metric (文は CER, 時間の
    区間は区間の誤り率, 音声は SI-SDR, 数値の配列は RMSE. 学習のときと同じ
    比べ方). 数値の配列の予測が元の単位の値でなければ, 元の単位の正解と
    比べた数は使えないので, 数の代わりに理由を返す. 比べる相手が無いので
    判定には使わず, 何件のどのデータで測ったかと外した件を添えた参考の
    数にする

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (truth_metric は metric, rows (比べた件),
        skipped (予測できなかった件), missing (正解の無い件), learned
        (学習に使って外した件. 見分けられなければ None), value, reason
        (値を出さない理由) を持つ. 文, 区間, 音声, 数値の配列でない結果と
        前の結果には無い. value_unit は数値の配列の予測の値の単位)

    Returns
    ----------
    texts: tuple[Optional[str], Optional[str]]
        比べた数の文 (「渡したデータの、学習に使っていない 4 件で測った
        区間の誤り率は 0.3125 です。学習に使った 12 件は外しました。」.
        値が無ければ None) と, 比べなかった理由 (ML-Inference の文. 比べた
        か, 理由が無ければ None)
    """
    truth = meta.get("truth_metric")
    if not isinstance(truth, dict):
        return None, None
    value = truth.get("value")
    if not is_number(value):
        return None, uncompared_reason(meta)
    why = UNSCALED_WHY.get(str(meta.get("value_unit")))
    if why is not None:
        return None, UNSCALED_TRUTH.format(why=why)
    # 何件のどのデータで測ったか (学習に使った件を見分けられたときだけ,
    # 学習に使っていないと言う)
    metric = str(truth.get("metric"))
    rows = count_text(truth.get("rows"))
    learned = truth.get("learned")
    where = (
        f"渡したデータの、学習に使っていない {rows} 件"
        if is_number(learned) else f"渡したデータの {rows} 件"
    )
    text = (
        f"{where}で測った{spaced_name(metric)}は "
        f"{value_text(float(value))} です。"
    )
    # 外した件 (あるものだけ)
    dropped = [
        f"{label} {count_text(count)} 件"
        for label, count in (
            ("学習に使った", learned), ("予測できなかった", truth.get("skipped")),
            ("正解の無い", truth.get("missing")),
        )
        if is_number(count) and count > 0
    ]
    if dropped:
        text += f"{'と、'.join(dropped)}は外しました。"
    if not is_number(learned):
        # 学習に使った件で良く見える向き (SI-SDR は高く, CER は低く)
        word = "高く" if metric_better(metric) == "higher" else "低く"
        text += (
            "この推論パッケージは学習に使った件を見分けられないので、学習に"
            f"使った件が混ざっていると{spaced_name(metric)}は"
            f"{word}出ます。"
        )

    return text, None


def segments_lines(
    meta: dict[str, Any], rows: str, skipped_note: Optional[str]
) -> Optional[tuple[str, str, Optional[str]]]:
    """
    時間の区間の結果の, 決めたこと, 結論の 1 文, 補足を返す関数

    件は ML-Inference の結論のとおり音声の数で数え, 区間の行では数えない.
    補足には, クラスごとの区間の秒の合計, 区間が 1 つも無かった件の数,
    推論しなかった件の数, 音声の先頭から何秒までを見たかを, あるものだけ
    並べる (そろえた秒より長い音声の後ろの区間が出ない理由を伝えるため)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (summary は ML-Inference の conclude_segments で,
        区間の数 segments, 区間の無い件の数 empty, クラスごとの秒の合計
        seconds を持つ. segments は音声をそろえた秒 seconds を持つ)
    rows: str
        推論した件の数を書いた文字
    skipped_note: Optional[str]
        推論しなかった件の文 (無ければ None)

    Returns
    ----------
    lines: Optional[tuple[str, str, Optional[str]]]
        決めたこと, 結論の 1 文, 補足. 区間の数の無い前の結果と, 1 件も
        推論しなかった結果は None (件数だけの文にする)
    """
    # 区間の数と区間の無い件の数は ML-Inference の結論のまま
    summary = meta["summary"]
    found = summary.get("segments")
    if not is_number(found) or summary.get("predicted") == 0:
        return None
    aligned = (meta.get("segments") or {}).get("seconds")
    seen = (
        f"音声は先頭から {value_text(float(aligned))} 秒までしか見ていない"
        "ので、それより後ろの区間は出ない。"
        if is_number(aligned) else ""
    )
    if found == 0:
        lines = (
            f"{rows} 件を推論しましたが、区間は 1 つも見つかりませんでした。",
            f"{rows} 件を推論したが、区間は 1 つも見つからなかった",
            (skipped_note or "") + seen or None,
        )
        return lines
    seconds = summary.get("seconds")
    parts = "、".join(
        f"{name} {float(value):,.2f} 秒"
        for name, value in (
            seconds.items() if isinstance(seconds, dict) else []
        ) if is_number(value)
    )
    empty = summary.get("empty")
    notes = [
        f"クラスごとの秒の合計は {parts}。" if parts else "",
        f"区間が 1 つも無かったのは {count_text(empty)} 件。"
        if is_number(empty) and empty > 0 else "",
        skipped_note or "",
        seen,
    ]
    count = count_text(found)
    lines = (
        f"{rows} 件を推論し、区間を {count} 個見つけました。",
        f"{rows} 件を推論し、区間を {count} 個見つけた",
        "".join(notes) or None,
    )

    return lines


def audio_lines(
    meta: dict[str, Any], rows: str, skipped_note: Optional[str]
) -> Optional[tuple[str, str, Optional[str]]]:
    """
    音声の結果の, 決めたこと, 結論の 1 文, 補足を返す関数

    件は ML-Inference の結論のとおり音声の数で数える. 結論の 1 文は書き出した
    音声の数で言い, 補足には出力の音声の秒の合計と, 推論しなかった件の数を
    並べる (1 件ずつ聞くときに, どれだけの長さがあるかを先に伝えるため). 長い録音
    を区間に分けた結果は, 渡した録音の数で言う

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (summary は ML-Inference の conclude_audio で,
        出力の音声の秒の合計 seconds を持つ. artifacts は書き出した音声の数
        count を持つ. 録音ごとに 1 本につなげる結果は, output_runs を持つ)
    rows: str
        推論した件の数を書いた文字
    skipped_note: Optional[str]
        推論しなかった件の文 (無ければ None)

    Returns
    ----------
    lines: Optional[tuple[str, str, Optional[str]]]
        決めたこと, 結論の 1 文, 補足. 1 件も推論しなかった結果は None
        (件数だけの文にする)
    """
    # 書き出した数は結果の記録の数 (無ければ推論した件の数. 推論した件は
    # 1 件ごとに wav を書くので同じ数)
    summary = meta["summary"]
    if summary.get("predicted") == 0:
        return None
    count = (meta.get("artifacts") or {}).get("count")
    written = count_text(count) if is_number(count) else rows
    seconds = summary.get("seconds")
    notes = [
        f"出力の音声は合計 {float(seconds):,.2f} 秒。"
        if is_number(seconds) else "",
        skipped_note or "",
    ]
    recordings = meta.get("output_runs")
    if recordings:
        text = (f"録音 {len(recordings):,} 本を推論し、録音ごとに 1 本の音声につな"
                "げ")
        lines = (f"{text}ました。", f"{text}た", "".join(notes) or None)
        return lines
    lines = (
        f"{rows} 件を推論し、出力の音声を {written} 件書き出しました。",
        f"{rows} 件を推論し、出力の音声を {written} 件書き出した",
        "".join(notes) or None,
    )

    return lines


def ahead_of(meta: dict[str, Any]) -> Optional[int]:
    """
    正解を先へずらしたデータセットの結果の, 何期先の予測かを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    horizon: Optional[int]
        何期先か (1 以上の整数でなければ None)
    """
    # 結果の horizon (ML-Inference の infer が書く)
    horizon = meta.get("horizon")
    if not isinstance(horizon, int) or isinstance(horizon, bool) or (
        horizon < 1
    ):
        return None

    return horizon


def lead_target(names: list[str], meta: dict[str, Any]) -> Optional[str]:
    """
    1 期先から N 期先までの全てを当てた予測なら, 元の列の名前を返す関数

    Parameters
    ----------
    names: list[str]
        当てた列の名前 (sales_lead1, sales_lead2 など)
    meta: dict[str, Any]
        result.yaml の中身 (horizon を読む)

    Returns
    ----------
    target: Optional[str]
        元の列の名前 (列が 2 つ以上あり, 1 つの列の 1 期先から horizon 期先
        までの順に並んでいなければ None)
    """
    found = [LEAD_COLUMN.fullmatch(name) for name in names]
    bases = {match.group(1) for match in found if match}
    steps = [int(match.group(2)) for match in found if match]
    if len(bases) != 1 or len(names) < 2 or len(names) != ahead_of(meta) or (
        steps != list(range(1, len(names) + 1))
    ):
        return None

    return bases.pop()


def span_text(meta: dict[str, Any]) -> str:
    """
    何期先の予測かを, 1 期先からの全てを当てた結果も分けて書く関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (horizon と targets を読む)

    Returns
    ----------
    text: str
        「3 期先」か「1 期先から 3 期先まで」
    """
    targets = meta.get("targets")
    names = [str(name) for name in targets] if (
        isinstance(targets, list)
    ) else []
    horizon = ahead_of(meta)
    text = f"1 期先から {horizon} 期先まで" if (
        lead_target(names, meta) is not None
    ) else f"{horizon} 期先"

    return text


def chain_ahead(meta: dict[str, Any]) -> Optional[tuple[str, int]]:
    """
    段をつないだ結果の, 何期先を当てる段の名前と何期先かを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (段をつないだ結果は chain を持つ)

    Returns
    ----------
    ahead: Optional[tuple[str, int]]
        最初に何期先を当てる段の呼び方 (「1 段目「天気」」. part_title) と
        何期先か (無ければ None)
    """
    # 段ごとの horizon (段をつないだ推論が chain に残す)
    chain = meta.get("chain")
    parts = chain.get("parts") if isinstance(chain, dict) else None
    for index, part in enumerate(parts if isinstance(parts, list) else []):
        horizon = part.get("horizon") if isinstance(part, dict) else None
        if isinstance(horizon, int) and not isinstance(horizon, bool) and (
            horizon >= 1
        ):
            return part_title(index, str(part.get("id"))), horizon

    return None


def no_rival(meta: dict[str, Any]) -> bool:
    """
    正解があるのに, 学習・評価と同じ比べる相手が無い結果かを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    missing: bool
        比べる相手 (rivals) を持つ結果で, 学習用のデータから作った, 常に
        同じ値を返すモデルが無く, 今のやり方でも比べられなかった (check
        が無い) なら真 (rivals を持たない結果は偽)
    """
    rivals = meta.get("rivals")
    missing = bool(
        meta.get("has_target") and isinstance(rivals, dict)
        and not rivals.get("answers") and not meta.get("check")
    )

    return missing


def unknown_brief(meta: dict[str, Any]) -> dict[str, Any]:
    """
    正解の列と比べて確かめられないときの理由と次にすることを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    found: dict[str, Any]
        理由 (reason) と次にすること (next)
    """
    if meta.get("forecast"):
        found = {
            "reason": (
                "何期も先まで予測した結果は、正解の列と 1 行ずつ"
                "比べられません。"
            ),
            "next": TARGET_NEXT,
            "points": [
                "何期も先までの予測は、正解の列と 1 行ずつ比べられません。"
            ],
        }
    elif meta.get(TRUTH_UNREAD):
        # 正解の列はあるが, 予測と同じ書き方に読めなかった結果 (直し方も,
        # 畳まずに見える結論の下に出す)
        unread = mapping(meta[TRUTH_UNREAD])
        reason, following = str(unread.get("reason")), str(unread.get("next"))
        found = {
            "reason": reason, "next": following,
            "points": [reason, following],
        }
    elif no_rival(meta):
        found = {
            "reason": (
                "学習・評価の判定で使った評価の表の形が崩れている"
                "ので、比べる相手を決められません。"
                if mapping(meta.get("rivals")).get("broken") else
                f"学習・評価の判定で使った比べる相手 ("
                f"{TRIVIAL_AMOUNT}か、今のやり方) が見つかりません。"
            ),
            "next": NO_RIVAL_NEXT,
            "points": [
                "学習・評価の判定で使った比べる相手が見つからないので、"
                "比べていません。"
            ],
        }
    elif chain_ahead(meta):
        name, horizon = chain_ahead(meta) or ("", 0)
        found = {
            "reason": (
                f"各行の答えは {name}が予測した {horizon} "
                "期先についての答えなので、同じ行の正解の列とは比べられ"
                "ません。"
            ),
            "next": "答えの日付が来たら、その日の観測と比べて確認してください。",
            "points": [
                f"各行の答えは {horizon} 期先についての答えなので、同じ行の"
                "正解の列と比べられません。"
            ],
        }
    elif ahead_of(meta):
        found = {
            "reason": (
                f"各行の予測は {span_text(meta)}の値なので、"
                "同じ行の正解の列とは比べられません。"
            ),
            "next": TARGET_NEXT,
            "points": [
                "何期先の予測は、同じ行の正解の列と比べられません。"
            ],
        }
    elif not meta.get("has_target"):
        found = {
            "reason": "渡した表に正解の列がありません。",
            "next": TARGET_NEXT,
            "points": ["渡した表に正解の列がありません。"],
        }
    elif "check" not in meta:
        # 確認を数える前に作った結果は, 正解の列があっても比べていない
        found = {
            "reason": "この結果は確認を数える前に作られました。",
            "next": "同じ表で推論し直すと確認できます。",
            "points": ["この結果は、確認を数える前に作られました。"],
        }
    elif meta.get("learned_rows"):
        found = {
            "reason": (
                "正解と比べられる件は、全て学習に使った件です。"
                "学習で見た件は当たって当然なので、比べてもモデルの力は"
                "分かりません。"
            ),
            "next": LEARNED_NEXT,
            "points": [
                "正解と比べられる件は、全て学習に使った件でした。",
                "学習で見た件は当たって当然なので、良し悪しの根拠にしません。",
            ],
        }
    else:
        found = {
            "reason": (
                "正解の列と比べられる行がありません (全て保留か、"
                "予測できなかった行です)。"
            ),
            "next": (
                "結論の決め方で保留を減らして出し直すか、正解のある表を"
                "渡して、当たるかを確認してください。"
            ),
            "points": [
                "正解の列と比べられる行がありません。",
                "全ての行が、保留か予測できなかった行でした。",
            ],
        }

    return found


def class_decided(summary: dict[str, Any]) -> str:
    """
    分類の結果の決めたことの文を返す関数

    最も多い判断は保留と予測なしを除き, 保留があれば行の数を添える

    Parameters
    ----------
    summary: dict[str, Any]
        結論のまとめ

    Returns
    ----------
    decided: str
        決めたことの文
    """
    rows = count_text(summary.get("predicted"))
    decisions = [
        item for item in summary.get("decisions") or []
        if isinstance(item, dict)
    ]
    held = next(
        (item for item in decisions if item.get("decision") == HELD), None
    )
    top = next(
        (item for item in decisions
         if item.get("decision") not in (UNPREDICTED, HELD)), None
    )
    note = (
        f" (保留 {count_text(held.get('count'))} 行は"
        f"{spaced_name(CLASS_METRIC)}に数えません)"
        if held else ""
    )
    if top:
        decided = (
            f"{rows} 行のうち {count_text(top.get('count'))} 行を"
            f"「{top.get('decision')}」と判断しました{note}。"
        )
    else:
        decided = f"{rows} 行を予測しました{note}。"

    return decided


def class_headline(summary: dict[str, Any]) -> tuple[str, Optional[str]]:
    """
    分類の結果の結論の 1 文と補足を返す関数 (画面の結論のカード. 常体で,
    数える単位は件)

    Parameters
    ----------
    summary: dict[str, Any]
        結論のまとめ

    Returns
    ----------
    found: tuple[str, Optional[str]]
        結論の 1 文 (句点なし) と, 保留があれば補足の文
    """
    rows = count_text(summary.get("predicted"))
    decisions = [
        item for item in summary.get("decisions") or []
        if isinstance(item, dict)
    ]
    held = next(
        (item for item in decisions if item.get("decision") == HELD), None
    )
    top = next(
        (item for item in decisions
         if item.get("decision") not in (UNPREDICTED, HELD)), None
    )
    headline = (
        f"{rows} 件のうち {count_text(top.get('count'))} 件を"
        f"「{top.get('decision')}」と判断した" if top
        else f"{rows} 件を予測した"
    )
    note = (
        f"保留の {count_text(held.get('count'))} 件は"
        f"{spaced_name(CLASS_METRIC)}に数えない。"
        if held else None
    )
    found = (headline, note)

    return found


def amount_headline(
    meta: dict[str, Any], summary: dict[str, Any]
) -> tuple[str, Optional[str]]:
    """
    量 (回帰と時系列) の結果の結論の 1 文と補足を返す関数 (画面の結論の
    カード. 常体で, 数える単位は件)

    結論は予測の平均で, 補足は予測した件数と予測の範囲. 平均が無ければ
    結論を予測した件数にし, 補足を出さない

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    summary: dict[str, Any]
        結論のまとめ

    Returns
    ----------
    found: tuple[str, Optional[str]]
        結論の 1 文 (句点なし) と補足の文
    """
    rows = count_text(summary.get("predicted"))
    values = mapping(summary.get("values"))
    mean, low, high = values.get("mean"), values.get("min"), values.get("max")
    # 時系列は先の時点の値
    what = "先の値" if meta.get("task") == "forecasting" else "値"
    found: tuple[str, Optional[str]]
    if not is_number(mean):
        found = (f"{rows} 件の{what}を予測した", None)
        return found
    note = f"{rows} 件の{what}を予測した。"
    if is_number(low) and is_number(high):
        note += (
            f"範囲は {short_text(float(low))} から "
            f"{short_text(float(high))}。"
        )
    found = (f"予測の平均は {short_text(float(mean))}", note)

    return found


def point_percent(share: float) -> str:
    """
    割合を画面の箇条書きの形 (「92%」. 数と % の間を空けない) で書く関数

    Parameters
    ----------
    share: float
        割合

    Returns
    ----------
    text: str
        書いた割合
    """
    text = percent_text(share).replace(" %", "%")

    return text


def check_brief(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    分類と量の結果の要約を返す関数

    判定は, 正解の列と比べた値が, 推論した表の中の基準を上回るか
    下回るか

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        要約 (分類と量の列の出力の結果でなければ None)
    """
    summary = meta.get("summary")
    task = meta.get("task")
    classification = task == "classification"
    amount = task in ("regression", "forecasting")
    if not isinstance(summary, dict) or (
        meta.get("column_output") is False
    ) or not (classification or amount):
        return None
    headline: str
    headline_note: Optional[str]
    if classification:
        decided = class_decided(summary)
        headline, headline_note = class_headline(summary)
    else:
        rows = count_text(summary.get("predicted"))
        mean = mapping(summary.get("values")).get("mean")
        decided = (
            f"{rows} 行の値を予測しました (平均 {value_text(float(mean))})。"
            if is_number(mean) else f"{rows} 行の値を予測しました。"
        )
        headline, headline_note = amount_headline(meta, summary)
    # 推論のときに先の行を足したら, 件数が渡したファイルより多い理由を添える
    added = mapping(meta.get("ahead")).get("added")
    if isinstance(added, int) and not isinstance(added, bool) and added > 0:
        headline_note = (
            f"{headline_note or ''}このうち {count_text(added)} 件は、"
            "先の日の答えのために足した行。"
        )
    heads = {"headline": headline, "headline_note": headline_note}
    check = meta.get("check")
    # 先の日の答えは, 答え合わせができれば答えの日の正解と比べる
    tally = meta.get("ahead_tally")
    ahead = meta.get("ahead")
    if isinstance(tally, dict) and isinstance(ahead, dict):
        found = ahead_brief(meta, tally, ahead)
        if found is not None:
            return {"decided": decided, **found, **heads}
    if not isinstance(check, dict) or meta.get("forecast") or ahead_of(
        meta
    ) or chain_ahead(meta):
        brief = {"decided": decided, "verdict": "unknown",
                 **unknown_brief(meta), **heads}
        return brief
    brief = {"decided": decided, **compared_brief(meta, check), **heads}

    return brief


# 推論パッケージが学習に使った件を見分けられないときの理由の箇条
UNCHECKED_LEARNED = (
    "この推論パッケージは、学習に使った件を見分けられません。学習に使った件"
    "が混ざっていると、{measure}は{direction}出ます。"
)

# 学習の後に書き出し直したデータセットの, テスト用の分割の結果の箇条
CHANGED_LEARNED = (
    "学習の後にデータセットが書き出し直されています。テスト用の分割に学習に"
    "使った件が混ざっていると、{measure}は{direction}出ます。"
)

# 見分けられないときの理由の箇条の書き出し (確かさを下げても残すため)
UNCHECKED_HEAD = UNCHECKED_LEARNED.split("。")[0]
CHANGED_HEAD = CHANGED_LEARNED.split("。")[0]

# 元の実験の判定の分割ごとの, 学習に使ったかの言い方
SPLIT_USES = {
    "test": "学習に使っていない行",
    "valid": "学習を止める時点を選ぶのに使った行",
}


# 学習のときの評価の分割の呼び方 (「判定はテスト用の 548 日で出しています」)
SPLIT_USES_SHORT = {"test": "テスト用の", "valid": "検証用の"}


def measured_where(meta: dict[str, Any], rows: str) -> str:
    """
    渡した表で正解と比べた数の, 何件のどのデータで測ったかの言い方を返す
    関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (learned_checked は学習に使った件を見分けられ
        たか. 前の結果には無い)
    rows: str
        比べた行の数を表す文字列

    Returns
    ----------
    where: str
        「渡した表の、学習に使っていない 150 件で測った」(見分けられない
        か分からなければ「渡した表の 150 件で測った」). テスト用の分割も,
        学習のときのままと確かめたときだけ, 学習に使っていないと言う
    """
    if fresh_split(meta):
        return f"学習に使っていないテスト用の {rows} 件で測った"
    if meta.get("learned_checked") is True:
        return f"渡した表の、学習に使っていない {rows} 件で測った"
    where = f"渡した表の {rows} 件で測った"

    return where


def column_value(metric: Any, value: Any) -> str:
    """
    列ごとの判定の値を, 画面に出す形にする関数

    Parameters
    ----------
    metric: Any
        指標 (accuracy は % で出す)
    value: Any
        値

    Returns
    ----------
    text: str
        accuracy なら「87.0%」, 他は metric_text の形
    """
    number = float(value)
    text = f"{number * 100:.1f}%" if metric == CLASS_METRIC \
        else metric_text(number)

    return text


def metric_text(number: float) -> str:
    """
    指標の値を, ML-Dashboard の formatMetric と同じ形の文字にする関数

    学習・評価の画面と結論の画面で, 同じ列の値を同じ文字で出すため

    Parameters
    ----------
    number: float
        値

    Returns
    ----------
    text: str
        10 万以上と 0.001 未満は指数 (「1.235e+5」), 整数はそのまま,
        100 以上は小数 1 桁, 他は有効数字 4 桁 (末尾の 0 を除く)
    """
    if not math.isfinite(number):
        return "-"
    if number == 0:
        return "0"
    size = abs(number)
    if size >= 1e5 or size < 1e-3:
        mantissa, exponent = f"{number:.3e}".split("e")
        text = f"{mantissa}e{int(exponent):+d}"
    elif number.is_integer():
        text = str(int(number))
    elif size >= 100:
        text = f"{number:.1f}"
    else:
        text = f"{number:.4g}"

    return text


def column_measures(verdict: dict[str, Any]) -> list[str]:
    """
    元の実験の判定の列ごとの結果を, 1 列 1 つの文にして返す関数

    予測する列が 2 つ以上のときだけ作る (1 つなら判定の文に値が入っている
    ため)

    Parameters
    ----------
    verdict: dict[str, Any]
        元の実験の判定 (result_verdicts.result_verdict)

    Returns
    ----------
    texts: list[str]
        「temp_mean の MAE は 2.514 です。比べる相手の「今のやり方」の
        MAE は 2.442 です。判定: 差がはっきりしない。」の並び (列の順. 形の違う列は飛ばす)
    """
    columns = verdict.get("columns")
    if not isinstance(columns, list) or len(columns) < 2:
        return []
    texts: list[str] = []
    for column in columns:
        try:
            value = column_value(column["metric"], column["value"])
            rival = column_value(column["metric"], column["trivial_value"])
            name = str(column["column"])
            metric = str(column["metric_name"])
            trivial = str(column["trivial_name"])
            level = str(column["level"])
        except (KeyError, TypeError, ValueError):
            continue
        # 列の語は ML-Quest が決める (学習・評価の段階の列の表と同じ語にする
        # ため). 差が小さい列は, 表の相手との割合が境未満のときだけ割合を付ける
        label = column_label(level, column.get("small"), column.get("skill"))
        # (相手の名前も括弧を含むので, 相手の値は別の文で言う)
        texts.append(
            f"{name} の {metric} は {value} です。比べる相手の「{trivial}」"
            f"の {metric} は {rival} です。判定: {label}。"
        )

    return texts


def experiment_measure(
    verdict: dict[str, Any], use: Optional[str] = None
) -> Optional[str]:
    """
    元の実験の判定の数を, どのデータで測ったかを添えた文にして返す関数

    Parameters
    ----------
    verdict: dict[str, Any]
        元の実験の判定 (result_verdicts.result_verdict)
    use: Optional[str] = None
        判定に使ったデータの呼び方 (省くと分割の名前から SPLIT_USES で
        決める)

    Returns
    ----------
    text: Optional[str]
        「学習のときの評価 (学習に使っていない行): テスト用の 225 行で
        accuracy 93.3% (210/225)。…」(数の文が無ければ None)
    """
    text = verdict.get("text")
    use = use or SPLIT_USES.get(str(verdict.get("split")))
    if not isinstance(text, str) or not text or use is None:
        return None
    measure = f"学習のときの評価 ({use}): {text}"

    return measure


def rival_points(check: dict[str, Any]) -> list[str]:
    """
    正解と比べた確認で, 何と比べたかの箇条を返す関数

    Parameters
    ----------
    check: dict[str, Any]
        正解と比べた確認 (baseline_name, rivals, rival_names, named, 分類は
        任意で chosen_metric)

    Returns
    ----------
    points: list[str]
        比べた相手の名前と選び方の文と, 問題の設定で答えた比べる相手と比べて
        いないことの文 (相手の名前を持たない確認は空)
    """
    points: list[str] = []
    name = check.get("baseline_name")
    if not name:
        return points
    # 何と比べたかを相手の名前で書く (「2 つの相手」だけでは, 何と比べた
    # かが分からないため. 名前の並びを持たない結果は, 選んだ相手だけ)
    count = check.get("rivals")
    names = [
        str(item) for item in check.get("rival_names") or []
        if isinstance(item, str) and item
    ]
    uncounted, unrestored = (
        [str(item) for item in check.get(key) or []
         if isinstance(item, str) and item]
        for key in ("uncounted", "unrestored")
    )
    if uncounted:
        # 学習・評価の相手の一部しか数え直せないときは, 同じ相手とは言わず,
        # 数え直せなかった相手と数え直せた相手を分けて書く (相手の数は
        # 決め打ちしない)
        missing = "、".join(f"「{item}」" for item in uncounted)
        points.append(
            f"学習・評価の判定の相手のうち、{missing}は渡した表で数え直せ"
            "ないので比べていません。"
        )
    if unrestored:
        points.append(UNIT_NOTE.format(
            names="、".join(f"「{item}」" for item in unrestored),
            where="渡した表"
        ))
    absent = mapping(check.get("absent"))
    if absent:
        points.append(absent_text(ABSENT_POINT, absent))
    # 学習のときの評価と相手がそろっていなければ, 同じ相手とは言わない
    differs = bool(unrestored) or (
        check.get("same_rivals") is False and not uncounted
    )
    chosen = check.get("chosen_metric")
    if isinstance(chosen, str) and chosen:
        # 指標が違えば学習・評価の段階とは相手も違うので, 同じ相手とは言わない
        # (判定が何で出たかは損得や今のやり方でも変わるので, ここでは言わず,
        # 学習のときの評価の箇条に任せる)
        head = f"{CHOSEN_METRIC_HEAD}{spaced_name(chosen)}でなく、"
        accuracy = spaced_name(CLASS_METRIC, lead=False)
        listed = "、".join(f"「{item}」" for item in names)
        points.append(
            f"{head}{accuracy}で比べました。比べた相手 ({listed}) のうち、"
            f"最も手強いのは「{name}」です。"
            if len(names) > 1 else
            f"{head}{accuracy}で「{name}」と比べました。"
        )
    elif differs:
        listed = "、".join(f"「{item}」" for item in names)
        points.append(
            f"比べた相手 ({listed}) のうち、最も手強いのは「{name}」です。"
            if len(names) > 1 else f"比べた相手は「{name}」だけです。"
        )
    elif uncounted:
        if len(names) > 1:
            listed = "、".join(f"「{item}」" for item in names)
            points.append(
                f"{COUNTED_HEAD} ({listed}) のうち、最も手強い「{name}」と"
                "比べました。"
            )
        else:
            points.append(f"{COUNTED_HEAD}は「{name}」だけです。")
    elif is_number(count) and count > 1 and len(names) == count:
        listed = "、".join(f"「{item}」" for item in names)
        points.append(
            f"学習・評価の判定と同じ相手 ({listed}) のうち、最も手強い"
            f"「{name}」と比べました。"
        )
    elif is_number(count) and count > 1:
        points.append(
            f"学習・評価の判定と同じ相手のうち、最も手強い「{name}」と"
            "比べました。"
        )
    else:
        points.append(f"比べる相手は、学習・評価の判定と同じ「{name}」です。")
    named = check.get("named")
    if isinstance(named, str) and named:
        # 比べるために答える問いは, 今のやり方をまだ答えていない問題だけ
        # (ML-Quest の判定の文と同じ. 答えた問いを案内しない)
        question = check.get("question")
        points.append(
            UNTESTED_NAMED.format(name=named)
            + (
                f"その相手とも比べるには、学習・評価の段階で「{question}」に"
                "答えて学習し直し、推論パッケージを作り直してください。"
                if isinstance(question, str) and question else ""
            )
        )

    return points


def few_rows(rows: Any) -> dict[str, int]:
    """
    正解と比べた件が少ない要約に残す, 件の数を返す関数

    Parameters
    ----------
    rows: Any
        正解と比べた件の数

    Returns
    ----------
    few: dict[str, int]
        FEW_ROWS より少なければ件の数 few_rows だけを持つ辞書 (他は空)
    """
    few = {"few_rows": int(rows)} if (
        is_number(rows) and rows < FEW_ROWS
    ) else {}

    return few


def current_counts(check: dict[str, Any]) -> Optional[tuple[str, str, str]]:
    """
    今のやり方と比べた数を, 画面に出す形で返す関数

    Parameters
    ----------
    check: dict[str, Any]
        正解と比べた確認 (metric, value, baseline, baseline_name,
        current_name, current_row)

    Returns
    ----------
    counts: Optional[tuple[str, str, str]]
        指標の名前 (文の頭に置く形), 今のやり方の値, 同じ行で数えたモデルの
        値 (今のやり方と比べていないか, 数を残していなければ None)
    """
    name = check.get("current_name")
    row = mapping(check.get("current_row"))
    if name and check.get("baseline_name") == name:
        row = {"value": check.get("value"), "current": check.get("baseline")}
    ours, theirs = row.get("value"), row.get("current")
    if not is_number(ours) or not is_number(theirs):
        return None
    metric = check.get("metric")
    if metric == "loss":
        return "損", value_text(theirs), value_text(ours)
    if metric == CLASS_METRIC:
        return (spaced_name(CLASS_METRIC, lead=False),
                point_percent(theirs), point_percent(ours))
    measure = spaced_name(
        str(metric) if metric in NAMED_AMOUNTS else AMOUNT_METRIC, lead=False
    )

    return measure, value_text(theirs), value_text(ours)


def current_heads(
    verdict: dict[str, Any], meta: dict[str, Any]
) -> tuple[str, ...]:
    """
    今のやり方の数の箇条を見分ける文を返す関数

    Parameters
    ----------
    verdict: dict[str, Any]
        元の実験の判定
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    heads: tuple[str, ...]
        最も手強い相手でないときの箇条 (current_points) と, 最も手強い相手の
        ときの箇条 (compared_brief) が持つ文. 学習のときの評価と同じ数なら,
        後の箇条は experiment_brief が外すので入れない
    """
    check = mapping(meta.get("check"))
    name = check.get("current_name")
    strongest = name and check.get("baseline_name") == name
    heads = (CURRENT_TOLD, f"件で、{particle_ready(str(name))}の") if (
        strongest and not same_measure(verdict, meta)
    ) else (CURRENT_TOLD,)

    return heads


def spaced_measure(measure: str) -> str:
    """
    指標の名前を, 「<名前>の」に続ける形にする関数

    Parameters
    ----------
    measure: str
        文の頭に置く形の指標の名前 (current_counts)

    Returns
    ----------
    text: str
        英字の名前は前を空けた名前 (「今のやり方の MAE は」). 日本語の名前は
        そのまま
    """
    text = f" {measure}" if measure[0].isascii() else measure

    return text


def current_points(check: dict[str, Any]) -> list[str]:
    """
    今のやり方が最も手強い相手でないときに, 今のやり方の数の箇条を返す
    関数

    Parameters
    ----------
    check: dict[str, Any]
        正解と比べた確認 (metric, rows, current_name, current_row)

    Returns
    ----------
    points: list[str]
        今のやり方の数の文. 今のやり方の値がある行だけで比べたときは,
        その行の数と, 同じ行で数えたモデルの数も言う (今のやり方の数を
        残していない確認は空)
    """
    row = mapping(check.get("current_row"))
    counts = current_counts(check)
    if not row or counts is None:
        return []
    measure, current, value = counts
    count = count_text(row.get("rows"))
    # (誰の数かを, この文だけで分かるようにする)
    ours = f"{DEFAULT_CURRENT}の{spaced_measure(measure)}は {current}"
    told = f"同じ {count} 件で、{ours} です。" if (
        row.get("rows") == check.get("rows")
    ) else f"値がある {count} 件で、{ours}、モデルは {value} です。"
    name = particle_ready(str(check.get("current_name")))

    return [f"{name}{CURRENT_TOLD}{told}"]


def check_level(check: dict[str, Any]) -> str:
    """
    正解か実際の値と比べた確認を, 学習・評価の判定と同じ検定で判定する
    関数

    Parameters
    ----------
    check: dict[str, Any]
        正解と比べた確認 (metric, value, baseline, rows. 量は任意で
        diff_mean と diff_sd)

    Returns
    ----------
    level: str
        判定の色 (good, unclear, bad, unknown). accuracy は当たりの数を
        二項分布で, MAE は行ごとの差の平均を正規分布の近似で見る. 置いた
        量の損 (loss) は損の差の表の行を decision_verdict で見る
        (ml_quest.verdict と同じ). 行ごとの差を記録していない MAE と,
        行の無い確認は unknown
    """
    rows = check.get("rows")
    value, baseline = check.get("value"), check.get("baseline")
    if not is_number(rows) or not is_number(value) or not is_number(
        baseline
    ) or rows < 1:
        return "unknown"
    count = int(rows)
    if check.get("metric") == "loss":
        # 置いた量の損は, 相手ごとの損の差の表を学習・評価と同じ検定で見る
        table = check.get("loss_rows")
        if not isinstance(table, list) or not table or not all(
            isinstance(row, dict) for row in table
        ):
            return "unknown"
        return str(decision_verdict(table, "test").level)
    if check.get("metric") == CLASS_METRIC:
        # 当たりの数は割合から戻す (比べた行の数との積を丸める)
        right = math.floor(float(value) * count + 0.5)
        rival = math.floor(float(baseline) * count + 0.5)
        level = str(judge_classification(count, right, rival, "test").level)
        return level
    diff_mean, diff_sd = check.get("diff_mean"), check.get("diff_sd")
    if not is_number(diff_mean) or not is_number(diff_sd):
        return "unknown"
    judged = judge_column([MetricRow(
        column=str(check.get("target") or ""), metric=AMOUNT_METRIC,
        metric_name=metric_name(AMOUNT_METRIC), value=float(value),
        trivial_name=str(check.get("baseline_name") or ""),
        trivial_value=float(baseline), rows=count,
        diff_mean=float(diff_mean), diff_sd=float(diff_sd),
    )])
    level = judged[0].level if judged is not None else "unknown"

    return level


def level_ending(level: str) -> str:
    """
    正解と比べた確認の文の, 判定の色ごとの結びを返す関数

    Parameters
    ----------
    level: str
        判定の色 (check_level)

    Returns
    ----------
    text: str
        黄なら差があるとは言えないこと, 灰なら差を確かめられないことの
        文. 緑と赤は空
    """
    text = (
        "偶然の範囲の差で、差があるとは言えません。" if level == "unclear"
        else NO_DIFFS if level == "unknown" else ""
    )

    return text


def reference_of(
    points: list[str], judging: list[str], at: int
) -> list[str]:
    """
    元の実験の判定を結論にするときの箇条を作る関数

    結論の色を決めなかった表の判定の文を外し, 数の後に REFERENCE_POINT
    を置く

    Parameters
    ----------
    points: list[str]
        要約の箇条
    judging: list[str]
        外す判定の文
    at: int
        REFERENCE_POINT を置く場所 (判定の文を外した後の並びで数える)

    Returns
    ----------
    found: list[str]
        判定の文を外し, REFERENCE_POINT を置いた箇条
    """
    found = [point for point in points if point not in judging]
    found.insert(min(at, len(found)), REFERENCE_POINT)

    return found


def compared_brief(
    meta: dict[str, Any], check: dict[str, Any], basis: str = "正解の列"
) -> dict[str, Any]:
    """
    分類と量の結果の, 正解と比べた確認からの判定と理由を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    check: dict[str, Any]
        正解と比べた確認 (metric, value, baseline, baseline_label, rows.
        置いた量の損 (metric が loss) は loss_rows も)
    basis: str = "正解の列"
        何と比べたか (理由の文の頭. 答え合わせは「3 期先の行の正解」)

    Returns
    ----------
    found: dict[str, Any]
        verdict, reason, next, points と, 正解の列と比べたときは判定に
        使った数 (measures). 相手を上回ったときは, そのことの箇条
        better_point (aligned_brief が結論の色を見て外す). 元の実験の
        判定を結論にするときの箇条 reference_points (推論した表の判定の
        文を外し, 数の後に REFERENCE_POINT を置いたもの)
    """
    value, baseline = float(check["value"]), float(check["baseline"])
    name = check.get("baseline_name")
    # 正解の列と比べたときは, 何件のどのデータで測ったかを先頭の箇条に書く
    # (答え合わせは, 答え合わせの節の文のまま)
    plain = basis == "正解の列"
    measures: list[dict[str, str]] = []
    tie = TIE_REASON if value == baseline else ""
    # 当てになるかは, 学習・評価の判定と同じ検定で決める (少しでも上回れば
    # 当てになる, とはしない)
    level = check_level(check)
    reliable = level == "good"
    # 黄と灰の結びを理由の文が既に言うか (損の差の表の文)
    closed = False
    # 推論した表の判定の文 (大小の文の他の, 偶然の見込みと結び)
    judging: list[str] = []
    if check.get("metric") == "loss":
        rows = check.get("rows")
        counted = count_text(rows)
        rival = particle_ready(str(name)) if name else "比べる相手"
        better = value < baseline
        # 理由の文は, 学習・評価の判定と同じ損の差の表の文 (ML-Quest)
        # (差があるとは言えないことと判定できない理由も, その文が言う)
        judged = decision_verdict(list(check.get("loss_rows") or []), "test")
        same, ending = judged.text or "", judged.reason or ""
        closed = True
        next_step = (
            "新しい表でも同じように損が小さいか確認してから使ってください。"
        )
        head = (
            f"{measured_where(meta, counted)}、置いた量の損は "
            f"{value_text(value)} です。"
            if plain and is_number(rows) else
            f"置いた量の損は {value_text(value)} です。"
        )
        measure, direction = "損", "小さく"
        points = [
            head,
            ("同じ " + counted + " 件で、" if plain and is_number(rows)
             else "") + f"{rival}の損は {value_text(baseline)} です。",
            f"{rival}より、損が小さいです。" if better
            else TIE_POINT if tie
            else f"{rival}より、損が大きいか同じです。",
        ]
        if judged.chance:
            points.append(judged.chance)
            judging.append(judged.chance)
    elif check.get("metric") == CLASS_METRIC:
        checked = float(check["rows"])
        right = count_text(math.floor(value * checked + 0.5))
        better = beats(CLASS_METRIC, value, baseline)
        accuracy = spaced_name(CLASS_METRIC)
        # rivals を持たない結果は, この表で最も多い答えと比べた文
        rival = particle_ready(str(name)) if name else None
        result = (
            f"{basis}と比べた{accuracy}は {percent_text(value)} ({right} / "
            f"{count_text(checked)}) です。"
        )
        same = (
            f"{result}{rival}の{accuracy}は {percent_text(baseline)} です。"
            f"モデルの{accuracy}は、この値を" if rival else
            f"{result}この表で最も多い答え「{check.get('baseline_label')}」"
            f"を常に選んだ場合 ({percent_text(baseline)}) を"
        )
        ending = "上回ります。" if better else f"上回りません。{tie}"
        next_step = (
            f"新しい表でも同じ{accuracy}になるか確認してから使ってください。"
        )
        head = (
            f"{measured_where(meta, count_text(checked))}{accuracy}は "
            f"{point_percent(value)} ({right} 件が正解) です。"
            if plain else
            f"{spaced_name(CLASS_METRIC, lead=False)}は "
            f"{point_percent(value)} ({count_text(checked)} 件中 {right} 件)"
            " です。"
        )
        measure = spaced_name(CLASS_METRIC, lead=False)
        direction = inflated_word(CLASS_METRIC)
        # 比べる相手の数も同じ件で測ったと分かるように「同じ 150 件で、」
        # を付ける (学習のときの評価の数と並べて読むため)
        same_rows = f"同じ {count_text(checked)} 件で、" if plain else ""
        points = [
            head,
            f"{same_rows}{rival}の{accuracy}は {point_percent(baseline)}"
            " です。" if rival else
            f"{same_rows}常に「{check.get('baseline_label')}」と答えるだけ"
            f"でも {point_percent(baseline)} になります。",
            (f"{rival}より、よく当たります。" if rival
             else "常に同じ答えを選ぶより、よく当たります。") if better
            else TIE_POINT if tie
            else f"{rival}を上回りません。" if rival
            else "常に同じ答えを選ぶ場合を上回りません。",
        ]
    else:
        # 元の実験が平均位置誤差で比べたなら, 同じ値をその名前で出す
        amount = (str(check["metric"])
                  if check.get("metric") in NAMED_AMOUNTS else AMOUNT_METRIC)
        better = beats(amount, value, baseline)
        mae = spaced_name(amount)
        rival = particle_ready(str(name)) if name else None
        result = f"{basis}と比べた{mae}は {value_text(value)} です。"
        same = (
            f"{result}{rival}の{mae}は {value_text(baseline)} です。"
            f"モデルの{mae}は、この値を" if rival else
            f"{result}この表の正解の平均を常に答えた場合 "
            f"({value_text(baseline)}) を"
        )
        ending = "下回ります。" if better else f"下回りません。{tie}"
        next_step = "新しい表でも同じずれになるか確認してから使ってください。"
        rows = check.get("rows")
        head = (
            f"{measured_where(meta, count_text(rows))}{mae}は "
            f"{value_text(value)} です。"
            if plain and is_number(rows) else
            f"{spaced_name(amount, lead=False)}は "
            f"{value_text(value)} です。"
        )
        measure = spaced_name(amount, lead=False)
        direction = inflated_word(amount)
        points = [
            head,
            ("同じ " + count_text(rows) + " 件で、" if plain and is_number(rows)
             else "")
            + (f"{rival}の{mae}は " if rival
               else "常に正解の平均を答えると、"
               f"{spaced_name(amount, lead=False)}は ")
            + f"{value_text(baseline)} "
            + ("です。" if rival else "になります。"),
            (f"{rival}より、ずれが小さいです。" if rival
             else "常に平均を答えるより、ずれが小さいです。") if better
            else TIE_POINT if tie
            else f"{rival}より、ずれが大きいか同じです。" if rival
            else "常に平均を答える場合より、ずれが大きいか同じです。",
        ]
    # 黄と灰は, 差がはっきりしないことか確かめられないことを添える (同じ
    # 値は, 差が無いことを既に添えている)
    closing = "" if closed or (tie and level == "unclear") else (
        level_ending(level)
    )
    if closing:
        ending += closing
        points.append(closing)
        judging.append(closing)
    points += [*rival_points(check), *current_points(check)]
    verdict = LEVEL_VERDICTS[level]
    if plain:
        measures.append({"text": head, "role": "basis"})
        if meta.get("learned_checked") is False and not fresh_split(meta):
            # (英語の指標の名前は「MAE は」と空け, 日本語の「損」は空けない)
            warned = CHANGED_LEARNED if (
                meta.get("split_state") == SPLIT_CHANGED
            ) else UNCHECKED_LEARNED
            points.append(warned.format(
                measure=measure, direction=direction
            ))
    learned = meta.get("learned_rows")
    skipped = ""
    if learned:
        skipped = (
            f"学習に使った {count_text(learned)} 件は、当たって当然なので"
            "比べていません。"
        )
        points.append(
            f"学習に使った {count_text(learned)} 件は比べていません。"
        )
    found = {
        "verdict": verdict,
        "reason": f"{head_of(verdict)}{same}{ending}{skipped}",
        "next": next_step if reliable else RETRAIN_NEXT if (
            level == "bad"
        ) else RECHECK_NEXT if level == "unknown" else UNCLEAR_NEXT,
        "points": points,
        **({"measures": measures} if measures else {}),
        "check_level": level, **few_rows(check.get("rows")),
    }
    # 上回ったことの箇条 (元の実験が緑でないときは, 結論と食い違うので外す)
    if better and len(points) > 2:
        found["better_point"] = points[2]
    # 元の実験の判定を結論にしたときの箇条 (推論した表の判定の文を外し,
    # 数の後に参考であることを添える)
    found["reference_points"] = reference_of(points, [points[2], *judging], 2)

    return found


def action_words(meta: dict[str, Any]) -> tuple[str, str, str]:
    """
    答え合わせの文に使う行動の言葉を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (problem_terms の verb, negative, unit)

    Returns
    ----------
    words: tuple[str, str, str]
        行動の言い方, その否定, 数え方 (問題の言葉が無ければ「回す」
        「回さない」「件」)
    """
    terms = mapping(meta.get("problem_terms"))
    verb, negative = terms.get("verb"), terms.get("negative")
    if not (isinstance(verb, str) and verb and isinstance(negative, str)
            and negative):
        verb, negative = "回す", "回さない"
    unit = terms.get("unit")
    words = (verb, negative, unit if isinstance(unit, str) and unit else "件")

    return words


def later_text(ahead: dict[str, Any]) -> str:
    """
    答えが何期先かを, ずらす間隔の言葉で書く関数

    Parameters
    ----------
    ahead: dict[str, Any]
        ahead (horizon, freq)

    Returns
    ----------
    text: str
        「3 日後」のような文 (日, 時間, 週の間隔でなければ「3 期先」)
    """
    horizon = count_text(ahead.get("horizon"))
    freq = str(ahead.get("freq") or "").upper()
    words = {"D": "日後", "1D": "日後", "H": "時間後", "1H": "時間後",
             "W": "週間後", "1W": "週間後", "7D": "週間後"}
    text = f"{horizon} {words[freq]}" if freq in words else (
        f"{horizon} 期先"
    )

    return text


def two_text(value: float) -> str:
    """
    答え合わせのずれを小数 2 桁で書く関数 (1,000 以上は整数)

    Parameters
    ----------
    value: float
        値

    Returns
    ----------
    text: str
        書いた値
    """
    text = f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.2f}"

    return text


def told_text(tally: dict[str, Any], unit: str) -> Optional[str]:
    """
    答え合わせの当たり, 見逃し, 空振りの数の 1 文を返す関数

    Parameters
    ----------
    tally: dict[str, Any]
        ahead_tally (rows, outcomes)
    unit: str
        数え方 (日など)

    Returns
    ----------
    told: Optional[str]
        「答え合わせできた 16 日のうち、当たり 13 日、見逃し 3 日、空振り
        0 日。」. 当たりは見送りを含む (答え合わせを数えていないか, 比べた
        行が無ければ None)

    Raises
    ----------
    ValueError, TypeError
        行の数が数字でない
    """
    rows = int(tally.get("rows") or 0)
    outcomes = mapping(tally.get("outcomes"))
    if rows == 0 or not outcomes:
        return None
    # 無いキーは 0 として数える (「None 日」と出さないため)
    hit, miss, alarm, rest = (
        int(outcomes.get(name) or 0)
        for name in ("hit", "miss", "false_alarm", "pass")
    )
    told = (
        f"答え合わせできた {count_text(rows)} {unit}のうち、当たり "
        f"{count_text(hit + rest)} {unit}、"
        f"見逃し {count_text(miss)} {unit}、"
        f"空振り {count_text(alarm)} {unit}です。"
    )

    return told


def decision_counts(meta: dict[str, Any]) -> Optional[dict[str, int]]:
    """
    意思決定の後の答えの数 (推論した行の数と, 行動する行の数) を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    counts: Optional[dict[str, int]]
        rows と acting (意思決定が無いか, 数でなければ None)
    """
    summary = mapping(mapping(meta.get("decision")).get("summary"))
    rows, acting = summary.get("rows"), summary.get("acting")
    if not (is_number(rows) and is_number(acting)):
        return None
    counts = {"rows": int(rows), "acting": int(acting)}

    return counts


def decision_headline(meta: dict[str, Any]) -> Optional[str]:
    """
    意思決定の行の数と行動する行の数から, 結論の大きな 1 文を返す関数

    画面の結論のカード (frontend の conclusion.ts の conclusionSentence) と
    同じ文にする. 問題の言葉 (action と unit) があれば「19 日のうち 1 日に
    傘を持っていく」, 無ければ型ごとの動詞 (選ぶ, 回す, 量を足す) にする.
    数える単位は rows_unit (問題の言葉の数え方. 無ければ件)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (decision と problem_terms)

    Returns
    ----------
    headline: Optional[str]
        結論の 1 文 (句点なし. 意思決定が無いか, 行数が数字でなければ None)
    """
    decided = mapping(meta.get("decision"))
    summary = mapping(decided.get("summary"))
    rows, acting = summary.get("rows"), summary.get("acting")
    if not (is_number(rows) and is_number(acting)):
        return None
    total, chosen = count_text(rows), count_text(acting)
    terms = mapping(meta.get("problem_terms"))
    action = str(terms.get("action") or "").strip()
    unit = str(terms.get("unit") or "").strip()
    # 助詞だけの言い方は, 言い方が無いのと同じ
    if action and unit and action not in PARTICLES:
        phrase = action if (
            len(action) > 1 and action[0] in PARTICLES
        ) else f"に{action}"
        headline = f"{total} {unit}のうち {chosen} {unit}{phrase}"
        return headline
    kind = mapping(decided.get("decision")).get("type")
    verb = (
        "に量を足す" if kind == "quantity"
        else "を回す" if kind == "triage" else "を選ぶ"
    )
    unit = rows_unit(meta)
    headline = f"{total} {unit}のうち {chosen} {unit}{verb}"

    return headline


def count_words(
    kind: Any, terms: Optional[dict[str, Any]]
) -> tuple[str, str]:
    """
    正解の列と比べた行動の数の文に使う, 行動の言い方と数え方を返す関数

    結論の大きな 1 文 (decision_headline) と同じ条件で問題の言葉を使う

    Parameters
    ----------
    kind: Any
        意思決定の型 (select か triage)
    terms: Optional[dict[str, Any]]
        問題の言葉 (action, unit, verb)

    Returns
    ----------
    words: tuple[str, str]
        助詞を除いた行動の言い方と, 数え方 (言葉が無ければ「選ぶ」か
        「回す」と「件」)
    """
    found = mapping(terms)
    action = str(found.get("action") or "").strip()
    unit = str(found.get("unit") or "").strip()
    if action and unit and action not in PARTICLES:
        verb = str(found.get("verb") or "").strip() or (
            action[1:] if len(action) > 1 and action[0] in PARTICLES
            else action
        )
        return verb, unit
    words = ("回す" if kind == "triage" else "選ぶ", "件")

    return words


def action_count_text(
    kind: Any, positive: Any, actions: dict[str, Any],
    terms: Optional[dict[str, Any]], total: Any = None
) -> Optional[str]:
    """
    正解の列と比べた行動の数 (当たり, 見逃し, 空振り) の文を返す関数

    数は正解と比べた行 (actions の rows) だけで言い切る. 推論した全体の
    行数と違えば, 先頭を「全 160 件のうち、正解と比べたのは 150 件。
    その 150 件のうち、」にする (正解が欠けた行で, 結論の件数と数が
    食い違って見えないため). 画面の結論のカード (frontend の
    conclusion.ts の actionCountText) と同じ文にする

    Parameters
    ----------
    kind: Any
        意思決定の型 (select か triage)
    positive: Any
        陽性のクラス (1 と 1.0 は同じ文字にする)
    actions: dict[str, Any]
        check の actions (rows, positives, caught, missed, false_alarms)
    terms: Optional[dict[str, Any]]
        問題の言葉 (action, unit, verb)
    total: Any = None
        推論した全体の行数 (意思決定の summary の rows. 無ければ添えない)

    Returns
    ----------
    text: Optional[str]
        「正解と比べた 150 件のうち、「関係する」が正解なのは 38 件。
        そのうち 28 件は回す。残りの 10 件は見逃す。回す 30 件の内訳は、
        当たりが 28 件、空振りが 2 件。」
        (数が数でなければ None)
    """
    values: list[int] = []
    for key in ("rows", "positives", "caught", "missed", "false_alarms"):
        value = actions.get(key)
        if not is_number(value):
            return None
        values.append(int(value))
    rows, positives, caught, missed, alarms = values
    verb, unit = count_words(kind, terms)
    # 問題の言葉の数え方があれば「正解が「1」の本は無い」(無ければ「行」)
    things = unit if (verb, unit) != count_words(kind, None) else "行"
    label = label_text(positive)
    compared = f"正解と比べた {count_text(rows)} {unit}"
    # 全体の行数と違えば「全 160 件のうち、正解と比べたのは 150 件。
    # その 150 件のうち、」
    counted = f"{count_text(rows)} {unit}"
    head = (
        f"全 {count_text(total)} {unit}のうち、正解と比べたのは {counted}。"
        f"その {counted}のうち、"
    ) if (
        is_number(total) and int(total) != rows
    ) else f"{compared}のうち、"
    # どちらかが 0 なら「40 人とも連絡する。」(1 つなら「その 1 件は回す。」)
    # と言い, 「残りの 0 件は見逃す。」のような文を作らない
    every = (
        f"その 1 {unit}は" if positives == 1
        else f"{count_text(positives)} {unit}とも"
    )
    split = (
        f"{every}{verb}。" if missed == 0
        else f"{every}見逃す。" if caught == 0
        else f"そのうち {count_text(caught)} {unit}は{verb}。"
        f"残りの {count_text(missed)} {unit}は見逃す。"
    )
    first = (
        f"{head}「{label}」が正解なのは {count_text(positives)} {unit}。"
        f"{split}"
    ) if positives > 0 else f"{head}「{label}」が正解の{things}は無い。"
    acting = caught + alarms
    second = "" if acting == 0 else (
        f"{verb} {count_text(acting)} {unit}に空振りは無い。" if alarms == 0
        else f"{verb} {count_text(acting)} {unit}の内訳は、"
        f"当たりが {count_text(caught)} {unit}、"
        f"空振りが {count_text(alarms)} {unit}。"
    )
    text = first + second

    return text


def action_check_text(meta: dict[str, Any]) -> Optional[str]:
    """
    結果の正解の列と比べた行動の数を, 結論のカードと同じ文にする関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (check の actions, decision, problem_terms)

    Returns
    ----------
    text: Optional[str]
        文 (行動の数を数えていない結果は None)
    """
    actions = mapping(meta.get("check")).get("actions")
    rule = mapping(mapping(meta.get("decision")).get("decision"))
    positive = acting_positive(meta.get("decision"))
    # 効果を確率の差で渡した選ぶ型は, 画面の actionCountText と同じく出さない
    if not isinstance(actions, dict) or positive is None:
        return None
    text = action_count_text(
        rule.get("type"), positive, actions,
        mapping(meta.get("problem_terms")),
        mapping(mapping(meta.get("decision")).get("summary")).get("rows"),
    )

    return text


def decided_brief(
    meta: dict[str, Any], brief: dict[str, Any]
) -> dict[str, Any]:
    """
    分類と量の結果の要約の決めたことを, 意思決定の後の答えの文にする関数

    予測のクラスの内訳 (「14 行のうち 14 行を「0」と判断しました。」) は
    意思決定の前の値で, 結論 (「14 日のうち 4 日に傘を持っていく」) と逆に
    読めるため. 結果の一覧と ML-Studio の問題のページが decided を出す

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    brief: dict[str, Any]
        check_brief の要約

    Returns
    ----------
    found: dict[str, Any]
        decided と headline を意思決定の文にし, headline_note を None にした
        要約 (意思決定が無ければ元のまま). 正解の列と比べた行動の数が
        あれば, その文を answer_check に入れる
    """
    headline = decision_headline(meta)
    if headline is None:
        return brief
    found = {
        **brief, "decided": f"{headline}。", "headline": headline,
        "headline_note": None,
    }
    # 正解の列と比べた行動の数 (結果の一覧に出すため)
    counted = action_check_text(meta)
    if counted is not None:
        found["answer_check"] = counted

    return found


def chain_brief(
    meta: dict[str, Any], brief: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    段をつないだ結果の要約の決めたことを, 最終の答えの文にする関数

    最後の段の予測のクラスの内訳 (「19 行のうち 19 行を「0」と判断しま
    した。」) は最終の答えではないので, 意思決定があれば結果の画面の結論と
    同じ文にする. 答え合わせで当たり (見送りを含む), 見逃し, 空振りを数えて
    いれば, その数を 1 文にして answer_check に入れる (結果の一覧に出すため.
    作れなければ answer_check だけを付けない)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    brief: Optional[dict[str, Any]]
        要約 (要約を持たない結果は None)

    Returns
    ----------
    found: Optional[dict[str, Any]]
        直した要約 (段をつないだ結果でなければ元のまま)
    """
    if brief is None or not isinstance(meta.get("chain"), dict):
        return brief
    found = dict(brief)
    headline = decision_headline(meta)
    if headline is not None:
        found.update({
            "decided": f"{headline}。", "headline": headline,
            "headline_note": None,
        })
    # 答え合わせの文を作れなくても, 要約の全体は残す
    tally = meta.get("ahead_tally")
    try:
        told = told_text(tally, action_words(meta)[2]) if isinstance(
            tally, dict
        ) else None
    except (TypeError, ValueError):
        LOGGER.warning("答え合わせの数の文を作れません")
        told = None
    if told is not None:
        found["answer_check"] = told

    return found


def rows_unit(meta: dict[str, Any]) -> str:
    """
    推論した行を数える単位を返す関数 (最新の答えの補足, 理由の箇条の先頭
    の集計, 意思決定の結論の 1 文で同じ単位にするため)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    unit: str
        問題の言葉の数え方 (無ければ「件」. ML-Inference の文と同じ)
    """
    unit = str(mapping(meta.get("problem_terms")).get("unit") or "").strip()

    return unit or "件"


# 理由の箇条の先頭に回す集計の頭 (frontend の conclusion.ts の TOTAL_HEADS
# と同じ文字. test_latest.py で確認する)
TOTAL_HEAD = "推論した全体では、"
ANSWERED_HEAD = "答えが出た "


def plain_total(
    meta: dict[str, Any], unanswered: bool = False
) -> Optional[str]:
    """
    分類と量の結果の, 推論した全ての行の集計を常体で, 頭まで含めて返す
    関数 (結論の型が latest の結果で, 理由の箇条の先頭に回す文. decided は
    敬体のまま API で返すので, 画面の箇条の文は別に作る)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    unanswered: bool = False
        答えが出なかった行があるか (補足が「答えが出たのは 15 件」と書くの
        で, 何の数かを合わせる)

    Returns
    ----------
    total: Optional[str]
        「推論した全体では、15 件の先の値を予測した (平均 12.5)。」(数える
        単位は rows_unit. 最新の答えの補足と同じ). 答えが出なかった行が
        あれば, 量は「15 件の答えが出た (平均 12.5)。」(頭を付けると
        「答えが出た 15 件の値を予測した」と回りくどく読めるため), 分類は
        「答えが出た 15 件のうち 3 件を「要る」と判断した。」. 正解の列が
        複数なら平均は最初の列だけの値なので書かない. 意思決定のある結果
        と, 分類と量でない結果は None (decided をそのまま使う)
    """
    summary = meta.get("summary")
    task = meta.get("task")
    if not isinstance(summary, dict) or meta.get("decision") or (
        task not in ("classification", "regression", "forecasting")
    ):
        return None
    unit = rows_unit(meta)
    rows = count_text(summary.get("predicted"))
    if task == "classification":
        top = next((
            item for item in summary.get("decisions") or []
            if isinstance(item, dict)
            and item.get("decision") not in (UNPREDICTED, HELD)
        ), None)
        held = next((
            item for item in summary.get("decisions") or []
            if isinstance(item, dict) and item.get("decision") == HELD
        ), None)
        head = ANSWERED_HEAD if unanswered else TOTAL_HEAD
        total = (
            f"{head}{rows} {unit}のうち {count_text(top.get('count'))} "
            f"{unit}を「{top.get('decision')}」と判断した。" if top
            else f"{rows} {unit}の答えが出た。" if unanswered
            else f"{TOTAL_HEAD}{rows} {unit}を予測した。"
        ) + (
            f"保留の {count_text(held.get('count'))} {unit}は"
            f"{spaced_name(CLASS_METRIC)}に数えない。" if held else ""
        )
        return total
    what = "先の値" if task == "forecasting" else "値"
    mean = mapping(summary.get("values")).get("mean")
    # (前に保存した結果は targets が無いので, 答え合わせで比べない列でも見る)
    targets = meta.get("targets")
    single = not (isinstance(targets, list) and len(targets) > 1) and not (
        mapping(meta.get("ahead")).get("others")
    )
    average = (
        f" (平均 {short_text(float(mean))})" if is_number(mean) and single
        else ""
    )
    total = (
        f"{rows} {unit}の答えが出た{average}。" if unanswered
        else f"{TOTAL_HEAD}{rows} {unit}の{what}を予測した{average}。"
    )

    return total


def has_unanswered(latest: Optional[dict[str, Any]]) -> bool:
    """
    答えが出なかった行があるかを返す関数

    Parameters
    ----------
    latest: Optional[dict[str, Any]]
        最新の行の答え (ml_provide.latest の latest_of. 無ければ None)

    Returns
    ----------
    unanswered: bool
        unanswered が 1 以上なら True (前に作った latest で無ければ False)
    """
    unanswered = (latest or {}).get("unanswered")

    return isinstance(unanswered, int) and unanswered > 0


def total_head(latest: dict[str, Any]) -> str:
    """
    理由の箇条の先頭に回す集計の頭を返す関数 (frontend の conclusion.ts の
    TOTAL_HEADS と同じ)

    Parameters
    ----------
    latest: dict[str, Any]
        最新の行の答え (ml_provide.latest の latest_of)

    Returns
    ----------
    head: str
        答えが出なかった行があれば「答えが出た 」, 無ければ「推論した全体
        では、」(前に作った latest で unanswered が無ければ後者)
    """
    return ANSWERED_HEAD if has_unanswered(latest) else TOTAL_HEAD


# 理由の箇条の数の上限 (1 枚のカードで読める量. 必ず残す箇条だけで超える
# ときは, 必ず残す箇条を全て出す)
MAX_POINTS = 6

# 数で切るときも必ず残す箇条の頭. 比べていない相手と, 学習に使った件を
# 見分けられないことの断り (読まれないと, 結論を信じすぎるため)
KEY_HEADS = (
    UNTESTED_NAMED.split("{", 1)[0],
    UNCHECKED_LEARNED.split("{", 1)[0], CHANGED_HEAD,
)

# 数で切るときも必ず残す箇条の一部. 数えなかった行と, 比べなかった列や件
# の断り (「まだ分からない 3 日は数えていません (…)。」など), その他の
# 指標を記録しないことの断り, 渡した表の数が参考であることの断り (落ちると,
# 判定の言葉の無い数が何の数か分からないため), 今のやり方の数 (乗り換えるか
# を決めるのに要るため), 良い数でも結論を変えなかった訳
KEY_PARTS = (
    "は数えていません", "比べていません。", OTHER_METRIC_KEY,
    REFERENCE_POINT, CURRENT_TOLD, UNCHANGED
)


def key_point(point: str) -> bool:
    """
    理由の箇条が, 数で切るときも必ず残す断りの箇条かを返す関数

    Parameters
    ----------
    point: str
        箇条の文

    Returns
    ----------
    key: bool
        比べていない相手, 数えなかった行, 比べなかった列, 学習に使った件を
        見分けられないこと, その他の指標を記録しないこと, 今のやり方の数,
        結論を変えなかった訳のどれかを言う箇条なら True
    """
    key = point.startswith(KEY_HEADS) or any(
        part in point for part in KEY_PARTS
    )

    return key


def trimmed_points(points: list[str]) -> list[str]:
    """
    理由の箇条を, 必ず残す断りの箇条を落とさずに MAX_POINTS つまでにする
    関数

    先頭の箇条と断りの箇条 (key_point) を必ず残し, 残りの箇条を元の順に
    上限まで足す. 出す順は元の順のまま (末尾から落とすと, 後ろに並ぶ断り
    の箇条が先に落ちるため)

    Parameters
    ----------
    points: list[str]
        理由の箇条

    Returns
    ----------
    kept: list[str]
        上限までに減らした箇条 (断りの箇条だけで上限を超えれば, 断りの
        箇条と先頭の箇条を全て残す)
    """
    if len(points) <= MAX_POINTS:
        return list(points)
    chosen = {
        index for index, point in enumerate(points)
        if index == 0 or key_point(point)
    }
    for index in range(len(points)):
        if len(chosen) >= MAX_POINTS:
            break
        chosen.add(index)
    kept = [point for index, point in enumerate(points) if index in chosen]

    return kept


def latest_brief(
    brief: dict[str, Any], latest: Optional[dict[str, Any]],
    total: Optional[str] = None
) -> dict[str, Any]:
    """
    結論の型が latest の結果の要約を, 最新の行の答えから始める関数

    推論した全ての行の集計 (「14 日のうち 4 日に傘を持っていく」) は理由の
    箇条の先頭に回す. 答えが出なかった行があれば, 頭を「推論した全体では」
    でなく「答えが出た」にする (補足が「推論した 21 日 … 答えが出たのは
    20 日」と書くので, 何の数かを合わせるため). 元の箇条はここでは切らない
    (箇条の数の上限は, 結果を返す前に trimmed_points が 1 か所で決める).
    答え合わせの文 (answer_check) はそのまま

    Parameters
    ----------
    brief: dict[str, Any]
        要約
    latest: Optional[dict[str, Any]]
        最新の行の答え (ml_provide.latest の latest_of. 無ければ None)
    total: Optional[str] = None
        箇条の先頭に回す, 推論した全ての行の集計の常体の文 (plain_total.
        頭まで含む. None なら total_head の頭と decided)

    Returns
    ----------
    brief: dict[str, Any]
        decided, headline, headline_note を最新の答えにし, latest を足した
        要約 (latest が無ければ元のまま)
    """
    if latest is None:
        return brief
    points = list(brief.get("points") or [])
    decided = str(brief.get("decided") or "").strip()
    first = total or (f"{total_head(latest)}{decided}" if decided else None)
    if first:
        points.insert(0, first)
    found = {
        **brief,
        "decided": f"{latest['text']}。", "headline": latest["text"],
        "headline_note": latest["note"], "points": points,
        "latest": latest,
    }

    return found


def ahead_check_lines(
    meta: dict[str, Any], check: dict[str, Any], ahead: dict[str, Any],
    unit: str
) -> tuple[str, str, Optional[bool], str]:
    """
    答え合わせの, 実際の値で数えた確認の文を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    check: dict[str, Any]
        実際の値で数えた check
    ahead: dict[str, Any]
        ahead (target, horizon, freq)
    unit: str
        数え方

    Returns
    ----------
    lines: tuple[str, str, Optional[bool], str]
        比べた数と値の文, 基準との比べの文, 基準より良いか (同じなら
        None), 基準の値だけの文 (元の実験の判定を結論にしたときに, 比べの
        文の代わりに出す)
    """
    target = ahead.get("target") or meta.get("check_target")
    rows = count_text(check.get("rows"))
    value, baseline = float(check["value"]), float(check["baseline"])
    head = f"{target} を {later_text(ahead)}の実際の値と比べた {rows} {unit}"
    name = check.get("baseline_name")
    rival = particle_ready(str(name)) if name else None
    better: Optional[bool]
    acting = check.get("acting")
    # 相手の名前がある確認は, 相手の値を先に言い, 「この値」と比べる
    # (名前の括弧と値の括弧が続くと, 数の役割が読めないため)
    if check.get("metric") == CLASS_METRIC:
        accuracy = spaced_name(CLASS_METRIC)
        right = count_text(math.floor(value * float(check["rows"]) + 0.5))
        line = (
            f"{head}のうち、{right} {unit}が当たりました "
            f"({point_percent(value)})。"
        )
        base = f"常に同じ答えを選ぶ場合 ({point_percent(baseline)}) "
        stated = (
            f"{rival}の{accuracy}は {point_percent(baseline)} です。"
            if rival else ""
        )
        # 行動で数えた accuracy は, 当たりの数から出したと分かるように書く
        if isinstance(acting, bool):
            verb, negative, _ = action_words(meta)
            line = (
                f"行動で数えた{accuracy}は、当たりの {right} {unit}を答え合わせ"
                f"できた {rows} {unit}で割った {point_percent(value)} です。"
            )
            base = (
                f"常に{verb if acting else negative}場合 "
                f"({point_percent(baseline)}) "
            )
            stated = ""
        # 基準の値だけの文 (「常に傘を持っていかない場合 (80%) 」を
        # 「常に傘を持っていかない場合の accuracy は 80% です。」に)
        named = base.rstrip().rsplit(" (", 1)[0]
        rival_line = stated or (
            f"{named}の{accuracy}は {point_percent(baseline)} です。"
        )
        if stated:
            base = "モデルは、この値"
        better = (
            None if value == baseline
            else beats(CLASS_METRIC, value, baseline)
        )
        compare = stated + (
            f"{base}と同じく全て当たったので、差がありません。"
            if better is None and value == 1
            else f"{base}と同じなので、差がありません。" if better is None
            else f"{base}よりよく当たります。" if better
            else f"{base}より当たりません。"
        )
    else:
        mae = spaced_name(AMOUNT_METRIC)
        line = (
            f"{head}で、{spaced_name(AMOUNT_METRIC, lead=False)}は "
            f"{two_text(value)} です。"
        )
        stated = (
            f"{rival}の{mae}は {two_text(baseline)} です。" if rival else ""
        )
        base = (
            "モデルは、この値" if rival
            else f"常に平均を答える場合 ({two_text(baseline)}) "
        )
        rival_line = stated or (
            f"常に平均を答える場合の{mae}は {two_text(baseline)} です。"
        )
        better = (
            None if value == baseline
            else beats(AMOUNT_METRIC, value, baseline)
        )
        compare = stated + (
            f"{base}と同じくずれが無いので、差がありません。"
            if better is None and value == 0
            else f"{base}と同じずれなので、差がありません。"
            if better is None
            else f"{base}よりずれが小さいです。" if better
            else f"{base}よりずれが大きいです。"
        )
    lines = (line, compare, better, rival_line)

    return lines


def ahead_brief(
    meta: dict[str, Any], tally: dict[str, Any], ahead: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    先の日の答えを, 答えの日の実際の値と比べた答え合わせの判定と理由を
    返す関数

    損を数えられた振り分けは損で, それ以外は実際の値で数えた check で
    決める. 比べた数が少ないか, 行動が必要だった行が無ければ, まだ判断
    できないとして黄 (差がはっきりしない) か灰 (判定できない) にする

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    tally: dict[str, Any]
        ahead_tally (rows, pending, missing, outcomes, loss)
    ahead: dict[str, Any]
        ahead (horizon, part, time, freq, target, others)

    Returns
    ----------
    found: Optional[dict[str, Any]]
        verdict, reason, next, points (比べる行があるのに check も損も
        無ければ None)
    """
    verb, negative, unit = action_words(meta)
    rows = int(tally.get("rows") or 0)
    pending = int(tally.get("pending") or 0)
    missing = int(tally.get("missing") or 0)

    # 数えなかった行と, 比べなかった列の箇条
    notes = []
    if pending:
        notes.append(
            f"まだ分からない {count_text(pending)} {unit}は数えていません "
            "(答えの日の実際の値が、渡した表にまだ無いため)。"
        )
    if missing:
        notes.append(
            f"答えの日の行が表に無いか、実際の値が空の "
            f"{count_text(missing)} {unit}は数えていません。"
        )
    others = [str(name) for name in ahead.get("others") or []]
    if others:
        notes.append(f"{'、'.join(others)} は実際の値と比べていません。")
    if rows == 0:
        found: Optional[dict[str, Any]] = {
            "verdict": "unknown",
            "reason": (
                "答えの日の実際の値が、渡した表にまだありません。"
            ),
            "next": (
                "答えの日が過ぎたら、その日までの表で推論し直すと"
                "答え合わせできます。"
            ),
            "points": notes or ["答えの日の実際の値が、渡した表にありません。"],
            "check_level": "unknown",
        }
        return found

    # 損を数えられた振り分けは, 損の差を学習・評価の判定と同じ検定で見る
    # (損得から決めた答えのため. 日数の下限は置かず, 少ない日数は差が
    # はっきりしない黄になる)
    told = told_text(tally, unit)
    outcomes = mapping(tally.get("outcomes"))
    loss = mapping(tally.get("loss"))
    rows_table = loss_rows(outcomes, loss, verb, negative, unit)
    if rows_table is not None:
        judged = decision_verdict(rows_table, "test")
        level = judged.level
        verdict = LEVEL_VERDICTS[level]
        actual = float(loss["actual"])
        always, never = float(loss["always"]), float(loss["never"])
        text = judged.text or ""
        losses = (
            f"見逃しと空振りの損は {value_text(actual)} です。常に{verb}"
            f"場合は {value_text(always)}、常に{negative}場合は "
            f"{value_text(never)} です。"
        )
        found = {
            "verdict": verdict,
            "reason": f"{head_of(verdict)}{text}"
            + (judged.reason or ""),
            "next": level_next(level, AHEAD_NEXT, ahead=True),
            "points": [
                *([text] if text else []),
                *([judged.chance] if judged.chance else []),
                *([told] if told else []),
                losses,
                *notes,
            ],
            "check_level": level, **few_rows(rows),
            # 元の実験の判定を結論にしたときの箇条 (損の差の判定の文と偶然
            # の見込みを外し, 損の数の後に参考であることを添える)
            "reference_points": [
                *([told] if told else []), losses, REFERENCE_POINT, *notes,
            ],
        }
        behind = behind_text(rows_table, judged, rows, unit)
        if behind is not None:
            found["behind"] = behind
        return found

    # それ以外は, 実際の値で数えた確認 (損が行ごとに違う振り分けも)
    check = meta.get("check")
    if not isinstance(check, dict):
        return None
    line, compare, _, rival_line = ahead_check_lines(meta, check, ahead, unit)
    method = (
        "見逃しと空振りの損が行ごとに違うので、損でなく"
        f"{spaced_name(CLASS_METRIC)}で判定しました。"
        if outcomes else ""
    )
    level = check_level(check)
    verdict = LEVEL_VERDICTS[level]
    closing = level_ending(level)
    found = {
        "verdict": verdict,
        "reason": (
            f"{head_of(verdict)}{method}{line}{compare}{closing}"
        ),
        "next": level_next(level, AHEAD_NEXT, ahead=True),
        "points": [
            *([told] if told else []), line, compare,
            *([closing] if closing else []),
            *rival_points(check), *notes,
        ],
        "check_level": level, **few_rows(check.get("rows")),
        # 元の実験の判定を結論にしたときの箇条 (大小の文と結びの代わりに,
        # 相手の値だけの文と参考であることの文)
        "reference_points": [
            *([told] if told else []), line, rival_line, REFERENCE_POINT,
            *rival_points(check), *notes,
        ],
    }

    return found


def loss_rows(
    outcomes: dict[str, Any], loss: dict[str, Any], verb: str,
    negative: str, unit: str
) -> Optional[list[dict[str, Any]]]:
    """
    答え合わせの 4 つの数と損から, ML-Quest の損の差の表の行を作る関数

    Parameters
    ----------
    outcomes: dict[str, Any]
        hit, miss, false_alarm, pass の数
    loss: dict[str, Any]
        actual, always, never (損の合計)
    verb: str
        行動の言葉 (「傘を持っていく」)
    negative: str
        行動しない言葉 (「傘を持っていかない」)
    unit: str
        数え方 (「日」)

    Returns
    ----------
    rows: Optional[list[dict[str, Any]]]
        いつも行動する場合と, いつも行動しない場合の 2 行. 行ごとの損の差
        (モデル − 相手) を値ごとの数 (diff_counts) で持つ. 数か損が数で
        ないか, 行が無ければ None
    """
    names = ("hit", "miss", "false_alarm", "pass")
    if not all(
        is_number(outcomes.get(name)) for name in names
    ) or not all(
        is_number(loss.get(key)) for key in ("actual", "always", "never")
    ):
        return None
    hit, miss, alarm, spared = (int(outcomes[name]) for name in names)
    total = hit + miss + alarm + spared
    if total == 0:
        return None
    actual = float(loss["actual"])
    # 1 日あたりの損 (常に行動する場合は空振りの日の数, しない場合は行動が
    # 必要だった日の数で割る. 日が無ければ差に効かないので 0)
    alarm_cost = (
        float(loss["always"]) / (alarm + spared) if alarm + spared else 0.0
    )
    miss_cost = float(loss["never"]) / (hit + miss) if hit + miss else 0.0
    # 相手ごとの, 損の差の値と日の数 (差の無い日は 0 に数える)
    pairs = {
        f"いつも{verb}場合": (
            float(loss["always"]),
            [(miss_cost, miss), (-alarm_cost, spared), (0.0, hit + alarm)],
        ),
        f"いつも{negative}場合": (
            float(loss["never"]),
            [(-miss_cost, hit), (alarm_cost, alarm), (0.0, miss + spared)],
        ),
    }
    rows: list[dict[str, Any]] = []
    for name, (rival, counts) in pairs.items():
        mean = sum(value * count for value, count in counts) / total
        square = sum(
            (value - mean) ** 2 * count for value, count in counts
        )
        # 同じ値の組はまとめる (損が 0 の日の差は 0 と重なりうる)
        merged: dict[float, int] = {}
        for value, count in counts:
            key = round(value, 9)
            merged[key] = merged.get(key, 0) + count
        rows.append({
            "rows": total, "value": actual, "trivial_name": name,
            "trivial_value": rival, "diff_mean": mean,
            "diff_sd": math.sqrt(square / (total - 1)) if total > 1 else 0.0,
            "diff_counts": [[value, count] for value, count in merged.items()],
            "better": "lower", "unit": unit, "where": "答え合わせできた",
        })

    return rows


def behind_text(
    table: list[dict[str, Any]], judged: Any, rows: int, unit: str
) -> Optional[str]:
    """
    答え合わせで結論どおりの損が相手より大きいのに, 差がはっきりしない
    ときの根拠の文を返す関数

    結論の判定がテスト用の分割で「当てになる」でも, 答え合わせで負けて
    いることを隠さないため

    Parameters
    ----------
    table: list[dict[str, Any]]
        loss_rows の行
    judged: Any
        表の判定 (ml_quest.verdict.Verdict)
    rows: int
        答え合わせできた行の数
    unit: str
        数え方

    Returns
    ----------
    text: Optional[str]
        「答え合わせできた 11 日では、結論どおりの損がいつも傘を持っていく
        場合より大きいですが、日数が少なく差があるとは言えません。」.
        判定が黄でないか, 最も手強い相手より損が大きくなければ None
    """
    if judged.level != "unclear":
        return None
    # 判定と同じ, 最も手強い相手 (手強さは, 相手ごとの判定を先に見て, 同じ
    # 判定の中を確率で並べた数)
    judged_rows = [judge_decision_row(row, "test") for row in table]
    usable = [
        (row, strength)
        for row, (found, strength) in zip(table, judged_rows, strict=True)
        if found.level != "unknown"
    ]
    if not usable:
        return None
    row = max(usable, key=lambda pair: pair[1])[0]
    if not float(row["value"]) > float(row["trivial_value"]):
        return None
    text = (
        f"答え合わせできた {count_text(rows)} {unit}では、結論どおりの損が"
        f"{row['trivial_name']}より大きいですが、{unit}数が少なく差がある"
        "とは言えません。"
    )

    return text


def level_next(level: str, good: str, ahead: bool = False) -> str:
    """
    判定の色ごとの次にすることを返す関数

    Parameters
    ----------
    level: str
        判定の色
    good: str
        緑のときの次にすること
    ahead: bool = False
        答え合わせの判定か (黄と灰で, 推論し直して続けることを勧める)

    Returns
    ----------
    text: str
        次にすること
    """
    if level == "good":
        return good
    if level == "bad":
        return RETRAIN_NEXT
    if ahead:
        return (
            "差がはっきりしないので、答えの日が過ぎるたびにその日までの表で"
            "推論し直して、続けて確認してください。"
        )
    text = UNCLEAR_NEXT if level == "unclear" else RECHECK_NEXT

    return text


def untested_title(
    brief: Optional[dict[str, Any]]
) -> Optional[dict[str, Any]]:
    """
    問題の設定で答えた比べる相手と比べずに「当てになる」とした要約に,
    何を上回ったかの見出し (title) を足す関数

    見出しは ML-Quest の判定と同じ UNTESTED_TITLES の文 (「この結果: 良い」
    だけでは, 答えた相手にも勝ったと読めるため). 比べていないかは, 理由の
    箇条に UNTESTED_NAMED の文があるかで見る. 判定 (verdict) と色は変えない

    Parameters
    ----------
    brief: Optional[dict[str, Any]]
        要約 (要約を持たない結果は None)

    Returns
    ----------
    found: Optional[dict[str, Any]]
        見出しを足した要約 (当てにならない, 黄か灰, 答えた相手と比べた
        要約は元のまま)
    """
    if brief is None or brief.get("verdict") != "reliable":
        return brief
    head = UNTESTED_NAMED.split("{", 1)[0]
    untested = any(
        isinstance(item, str) and item.startswith(head)
        for item in brief.get("points") or []
    )
    if not untested:
        return brief
    found = {**brief, "title": UNTESTED_TITLES["good"]}

    return found


def brief_of(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    結果の画面の頭の 3 行の要約 (決めたこと, 確かさ, 次にすること) を返す関数

    判定はここだけで決める (画面とスマホで食い違わないように)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        decided (決めたこと), verdict (reliable, unreliable, unknown),
        reason (判定の言葉から始まる理由), next (次にすること), points
        (理由の箇条. 画面の箇条書きの「、」「。」の文),
        headline と headline_note (結論のカードの常体の 1 文と補足).
        答えた比べる相手と比べずに当てになるとした要約は, 判定のラベルの
        見出し title (untested_title) も. 要約を持たない結果は None
    """
    brief = typed_brief(meta)
    if brief is None:
        # 分類と量の結果は, 意思決定があれば決めたことを意思決定の後の答えに
        checked = check_brief(meta)
        brief = decided_brief(meta, checked) if checked is not None else (
            output_brief(meta)
        )
    brief = untested_title(chain_brief(meta, brief))

    return brief


def typed_brief(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    分類と量でも, 列の出力でもない型 (効果, 値段, 需要, 異常, グループ
    分け, 検索, ランキング) の結果の要約を返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        型ごとの要約 (どの型にも当たらなければ None)
    """
    brief = (
        uplift_brief(meta) or price_brief(meta) or demand_brief(meta)
        or anomaly_brief(meta) or cluster_brief(meta) or search_brief(meta)
        or ranking_brief(meta)
    )

    return brief


def plain_output(meta: dict[str, Any]) -> bool:
    """
    要約が列の出力でない結果の要約 (output_brief) になる結果かを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    plain: bool
        型ごとの要約も, 正解と比べた確認の要約も無く, output_brief の要約
        がある結果なら真 (値段とグループ分けは型ごとの要約があるので偽)
    """
    plain = (
        output_brief(meta) is not None and typed_brief(meta) is None
        and check_brief(meta) is None
    )

    return plain


def safe_brief(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    結果の要約を返し, 形の壊れた中身 (数でない check の値など) では None を
    返す関数 (1 つの結果のために一覧の全体をエラーにしないため)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    brief: Optional[dict[str, Any]]
        要約 (要約を持たないか, 決められない結果は None)
    """
    try:
        brief = brief_of(meta)
    except (KeyError, TypeError, ValueError, AttributeError):
        LOGGER.warning("結果の要約を決められません")
        brief = None

    return brief


def same_measure(verdict: dict[str, Any], meta: dict[str, Any]) -> bool:
    """
    渡した表で正解と比べた accuracy が, 学習のときの評価と同じ数かを返す
    関数

    件数, モデルの accuracy, 比べる相手の accuracy が全て同じなら, 同じ
    行で測った同じ数と見なす (同じ説明を理由の箇条に 2 回出さないため).
    相手の accuracy は, 判定の文のうち, モデルの数より後で最初に ML-Quest
    の相手の数の形 (RIVAL_SHOWN) に当たる割合と比べる. その割合より前に
    数え直せない相手の名前があれば, 同じ数と見なさない (頭だけ学習した
    モデルなど別の相手の数を, 数え直した相手の数と取り違えないため. 名前に
    「。」や割合が入っても, 名前の書き方が ML-Quest と違っても読めるように,
    文の終わりの形で見る).
    答え合わせの check は答えの日の実際の値で数えるので, 学習のときの
    評価と同じ行にはならない. 数がたまたま同じでも同じ数と見なさない
    (見なすと, 箇条の先頭の答え合わせの 2 つの文を外してしまうため)

    Parameters
    ----------
    verdict: dict[str, Any]
        元の実験の判定 (rows と, 数を入れた 1 文の text)
    meta: dict[str, Any]
        result.yaml の中身 (check は正解と比べた確認. ahead_tally があれば
        答え合わせの結果)

    Returns
    ----------
    same: bool
        同じ数なら True
    """
    if isinstance(meta.get("ahead_tally"), dict):
        return False
    text = verdict.get("text")
    found = mapping(meta.get("check"))
    rows, value = found.get("rows"), found.get("value")
    baseline = found.get("baseline")
    counted = verdict.get("rows")
    if (
        found.get("metric") != CLASS_METRIC or not isinstance(text, str)
        or not is_number(rows) or not is_number(value)
        or not is_number(baseline) or not is_number(counted)
        or float(counted) != float(rows)
    ):
        return False
    # 学習のときの評価の文は ML-Quest の形 (「91.7% (11/12)」「75.0%」)
    right = math.floor(value * rows + 0.5)
    model = f"{value:.1%} ({right}/{int(rows)})"
    if model not in text:
        return False
    rest = text.split(model, 1)[1]
    shown = RIVAL_SHOWN.search(rest)
    before = rest[:shown.start()] if shown is not None else ""
    uncounted = [
        str(item) for item in found.get("uncounted") or []
        if isinstance(item, str) and item
    ]
    same = (
        shown is not None
        and next(item for item in shown.groups() if item) == f"{baseline:.1%}"
        and not any(item in before for item in uncounted)
    )

    return same


def aligned_brief(
    brief: Optional[dict[str, Any]], verdict: dict[str, Any],
    meta: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """
    結果の要約の判定を結論の判定の順で決め, 理由の文の頭を判定の色の
    言葉にそろえる関数

    色は judged_brief が決める. 理由の文の頭は色から決め, ラベルのキー
    (verdict) からは決めない (黄と灰はキーがどちらも unknown のため. 灰は
    頭を付けない)

    Parameters
    ----------
    brief: Optional[dict[str, Any]]
        brief_of の要約 (要約を持たない結果は None)
    verdict: dict[str, Any]
        元の実験の判定 (result_verdicts.result_verdict)
    meta: Optional[dict[str, Any]] = None
        result.yaml の中身 (省くと, 段をつないだかと決め直した損得を見ない)

    Returns
    ----------
    aligned: Optional[dict[str, Any]]
        決めた要約. 判定の色 level (good, unclear, bad, unknown) を持ち,
        reason は色の言葉から始まる (灰は頭の言葉を持たない)
    """
    judged = judged_brief(brief, verdict, meta)
    if judged is None:
        return judged
    if judged.get("level") not in ("good", "unclear", "bad", "unknown"):
        judged = with_level(judged) or judged
    judged = unscaled_brief(judged, meta or {})
    # 正解の列の番号の読み方と, その他の指標の断りは, 判定をそろえた後に足す
    # (どの判定の道でも落ちず, 画面とスマホが同じ箇条を読むため)
    read = codes_read(meta or {})
    others = [*([read] if read else []), *other_points(meta)]
    if others:
        judged = {
            **judged, "points": list(judged.get("points") or []) + others
        }
    reason = judged.get("reason")
    if not isinstance(reason, str):
        return judged
    aligned = {**judged, "reason": headed_reason(reason, judged["level"])}

    return aligned


def unscaled_brief(
    brief: dict[str, Any], meta: dict[str, Any]
) -> dict[str, Any]:
    """
    数値の配列の予測が元の単位の値と言えない結果の要約に, そのことを足す関数

    元の単位の値でないと分かっている結果は, 学習のときの評価が良くても値を
    そのまま使えないので, 判定できない (灰) にする. 灰にしたら, 学習のときの
    評価で判定したという文と, その数を判定に使ったという印を外す. 標準化して
    学習したかが分からない結果は, 正しい値のこともあるので, 判定を変えずに
    断りだけを足す. 学習のときの評価が赤の結果は, 赤のままにし, 次にすることも
    学び直す文のままにする (元の単位に直しても, 使えるモデルにはならないため)

    Parameters
    ----------
    brief: dict[str, Any]
        判定の色を決めた要約
    meta: dict[str, Any]
        result.yaml の中身 (value_unit は予測の値の単位)

    Returns
    ----------
    found: dict[str, Any]
        足した要約 (元の単位の値の結果と, 配列でない結果はそのまま)
    """
    unit = str(meta.get("value_unit"))
    points = list(brief.get("points") or [])
    if unit == UNSURE:
        return {**brief, "points": [UNIT_NOTES[UNSURE]["text"], *points]}
    why = UNSCALED_WHY.get(unit)
    if why is None:
        return brief
    reason = UNSCALED_REASON.format(why=why)
    # 先頭の理由と同じ訳を 2 度言わない
    kept = [
        str(point) for point in points
        if not str(point).startswith(UNSCALED_TRUTH.format(why=why))
    ]
    found = {
        **{key: value for key, value in brief.items() if key != "title"},
        "points": [reason, *kept],
    }
    if brief.get("level") == "bad":
        return found
    found.pop("basis", None)
    found.update(
        verdict="unknown", level="unknown", reason=reason,
        next=UNIT_NOTES[unit]["next"],
        points=[reason, *(
            OUTPUT_UNCOMPARED if point == OUTPUT_REFERENCE
            else point.removesuffix(TRUTH_REFERENCE) for point in kept
        )],
    )
    if "measures" in brief:
        found["measures"] = [
            {**item, "role": "other"} for item in brief["measures"]
        ]

    return found


def other_points(meta: Optional[dict[str, Any]]) -> list[str]:
    """
    最良を選ぶ指標をその他かテンプレートが記録しない表の指標にした段ごとに,
    記録していないことの断りの箇条を作る関数

    Parameters
    ----------
    meta: Optional[dict[str, Any]]
        result.yaml の中身 (無ければ断りも無い)

    Returns
    ----------
    points: list[str]
        断りの箇条 (problem_info.others が無いか空なら空. 前に保存した結果
        も空). 成功の基準を書いた問題では, 基準を判定できないことも添える
    """
    info = mapping((meta or {}).get("problem_info"))
    others = info.get("others")
    if not isinstance(others, list):
        return []
    success = info.get("success")
    points: list[str] = []
    for other in others:
        item = mapping(other)
        name, stand_in = item.get("name"), item.get("stand_in")
        if not isinstance(name, str) or not isinstance(stand_in, str):
            continue
        part = item.get("part")
        head = (OTHER_METRIC_PART.format(part=part)
                if isinstance(part, str) and part else OTHER_METRIC_HEAD)
        form = LISTED_METRIC if item.get("listed") is True else OTHER_METRIC
        text = form.format(head=head, name=name, stand_in=stand_in)
        if isinstance(success, str) and success.strip():
            text += OTHER_METRIC_SUCCESS.format(name=name)
        points.append(text)

    return points


def judged_brief(
    brief: Optional[dict[str, Any]], verdict: dict[str, Any],
    meta: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """
    結果の要約の判定を, 結論の判定の順で決める関数

    分類と量の結果 (正解か実際の値と比べた判定 check_level を持つ要約) は,
    次の順で決める. 段をつないだ結果は, 答え合わせの判定にする. 決め直した
    損得が学習のときと違い, 元の実験を損の差で判定したときは灰にする.
    元の実験の判定が緑, 黄, 赤なら, その色をラベルにする. 正解か実際の値と
    比べた判定は, 赤のときだけ結論を下げる (数え直せない相手が残っていても
    下げる. 学習のときに今のやり方と比べていないので黄の実験も, ここで比べて
    勝っただけでは上げない). 他は数を参考として並べ, 判定の文は外す
    (reference_points). 元の実験の判定が無い (灰) ときは, 正解か実際の値と
    比べた判定にする (緑は, 比べていない相手があるか, 学習に使った件が
    混ざっているかもしれなければ灰). 比べた件が
    FEW_ROWS より少なければ, 比べた判定は使わない. 検索, 効果,
    需要, 異常の結果は, 元の実験の判定が緑, 黄, 赤ならその色にする
    (followed_brief. 決め直した損得が学習のときと違い, 元の実験を損の差
    で判定したときは灰). 他の結果は,
    lowered_brief で下げる向きだけそろえる. 元の実験の判定を結論にする
    とき, 答え合わせで負けた文 (behind) は緑か黄の結論にだけ添える. 推論
    した表で上回ったという箇条 (better_point) は, 分類と量では結論の色に
    よらず外し, 他の結果では緑でない結論から外す

    Parameters
    ----------
    brief: Optional[dict[str, Any]]
        brief_of の要約 (要約を持たない結果は None)
    verdict: dict[str, Any]
        元の実験の判定 (result_verdicts.result_verdict)
    meta: Optional[dict[str, Any]] = None
        result.yaml の中身 (省くと, 段をつないだかと決め直した損得を見ない)

    Returns
    ----------
    aligned: Optional[dict[str, Any]]
        決めた要約. 判定の色 level (good, unclear, bad, unknown) を足す
    """
    if brief is None:
        return brief
    # 1 件も推論できなかった結果は, 学習のときの評価が何色でも灰のまま
    if brief.get("reason") == NOTHING_REASON:
        return with_level(brief)
    own = brief.get("check_level")
    behind = brief.get("behind")
    better_point = brief.get("better_point")
    reference = brief.get("reference_points")
    few = brief.get("few_rows")
    brief = {
        key: value for key, value in brief.items() if key not in (
            "behind", "better_point", "reference_points", "few_rows"
        )
    }
    # 元の実験の判定がある検索, 効果, 需要, 異常の結果の, その色での結論
    # (同じ評価で学習・評価の段階が判定するため)
    rule = followed_rule(mapping(meta))
    # 決め直した損得は, 学習のときの損の差の判定と違う決め方になる (需要の
    # 発注の損など)
    if rule is not None and verdict.get("measure") == "decision" and (
        decision_changed(mapping(meta))
    ):
        return changed_brief(brief)
    if rule is not None and (
        verdict.get("level") in ("good", "unclear", "bad")
    ):
        return followed_brief(
            brief, verdict, mapping(meta), rule, better_point, reference
        )
    if not isinstance(own, str):
        lowered = lowered_brief(brief, verdict, meta)
        return with_level(lowered)
    meta = meta or {}
    level = verdict.get("level")

    # 今のやり方をデータの上の決まりで答えたのに, 学習の評価でも, 渡した表
    # でも比べていなければ, 当てになるとは言わない
    uncompared = uncompared_current(verdict, meta)
    # 段をつないだ結果は, この段だけの判定でなく答え合わせで決める
    doubt = meta.get("learned_doubt")
    # (数件では偶然でも差が付くので, 良いとも悪いとも言い切らない)
    unsure = few is not None and own in ("good", "bad")
    if isinstance(meta.get("chain"), dict):
        if unsure:
            return few_brief(brief, reference, few, verdict)
        if own == "good" and uncompared:
            return uncompared_brief(brief, reference, uncompared, verdict)
        if own == "good" and doubt:
            return doubted_brief(brief, reference, doubt, verdict)
        return {**brief, "level": own}
    # 決め直した損得は, 学習のときの損の差の判定と違う決め方になる
    if verdict.get("measure") == "decision" and decision_changed(meta):
        return changed_brief(brief)
    # 推論した表か答え合わせで, 比べた相手の 1 つに明らかに負ければ, 数え
    # 直せない相手や, 元の単位に戻せずに外した相手が残っていても結論を下げる
    if own == "bad" and not unsure:
        return with_measures({**brief, "level": "bad"}, verdict, "other")
    # 元の実験の判定が無ければ, 正解か実際の値と比べた判定のまま. 比べて
    # いない相手があるか, 学習に使った件が混ざっているかもしれなければ, 良い
    # とは言い切れないので灰
    if level not in ("good", "unclear", "bad"):
        check = mapping(meta.get("check"))
        if check.get("uncounted"):
            return uncounted_brief(brief, reference, UNCOUNTED_REASON)
        if check.get("unrestored"):
            return uncounted_brief(brief, reference, UNRESTORED_REASON)
        if unsure:
            return few_brief(brief, reference, few, verdict)
        if own == "good" and uncompared:
            return uncompared_brief(brief, reference, uncompared, verdict)
        if own == "good" and doubt:
            return doubted_brief(brief, reference, doubt, verdict)
        return with_measures({**brief, "level": own}, verdict, "other")
    # 答え合わせで負けた文は, 緑か黄の結論の根拠にだけ添える
    if own != "unclear" or level == "bad":
        behind = None
    # 推論した表の判定の文は, 結論の色を決めないので外し, 数は参考の数に
    # する (reference_points の無い要約は, 上回ったことの箇条を緑でない
    # 結論から外す)
    if isinstance(reference, list):
        brief = {**brief, "points": reference}
    elif level != "good" and isinstance(better_point, str):
        brief = {**brief, "points": [
            point for point in brief.get("points") or []
            if point != better_point
        ]}
    # 比べた結果で結論を変えなかった訳
    kept = FEW_POINT.format(count=few) if few is not None else (
        given_point(verdict, meta) if own == "good" else None
    )
    if kept is not None:
        # (今のやり方の数は given_point の訳にもあるので, 1 回だけ出す)
        repeated = () if few is not None else current_heads(verdict, meta)
        brief = {**brief, "points": [
            *(point for point in brief.get("points") or []
              if not any(head in point for head in repeated)), kept
        ]}
    aligned = experiment_brief(brief, verdict, meta, behind)

    return aligned


def uncompared_current(
    verdict: dict[str, Any], meta: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    今のやり方をデータの上の決まりで答えたのに, 学習の評価でも渡した表でも
    比べていない訳を返す関数

    Parameters
    ----------
    verdict: dict[str, Any]
        元の実験の判定
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    absent: Optional[dict[str, Any]]
        相手の name, 理由 reason, 比べるためにすること next (どちらかで
        比べたか, データの上の決まりで答えていなければ None)
    """
    learned = verdict.get("level") in ("good", "unclear", "bad")
    if learned and not lacks_current(verdict):
        return None
    absent = absent_current(
        mapping(meta.get("check")), mapping(meta.get("rivals"))
    )
    if absent is not None and split_decides(meta):
        absent = {**absent, "next": SPLIT_AGAIN}

    return absent


def split_again(meta: dict[str, Any]) -> bool:
    """
    テスト用の分割で推論し直すだけで, 今のやり方と比べられる結果かを返す
    関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    again: bool
        テスト用の分割で今のやり方と比べるようになる前に保存した分割の
        結果 (比べたかを残していない) で, 今のやり方をデータの上の決まり
        で答えていて, 比べておらず, データセットが学習のときのままなら True
        (split_state は開くときに足す. result_verdicts.with_split_state)
    """
    check = mapping(meta.get("check"))
    absent = absent_current(check, mapping(meta.get("rivals"))) or {}
    again = (
        fresh_split(meta) and bool(check) and "current_name" not in check
        and absent.get("next") in (GIVE_COLUMN, GIVE_PAST)
    )

    return again


def split_decides(meta: dict[str, Any]) -> bool:
    """
    テスト用の分割で推論し直せば, 今のやり方より良いかを判定できる結果かを
    返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    decides: bool
        分割なら今のやり方と比べられて (split_again か split_compares),
        数え直せない相手も, 元の単位に戻せずに外した相手も無ければ True (相手
        は学習の評価の表で決まり, 分割でも同じように外すため)
    """
    check = mapping(meta.get("check"))
    decides = (
        split_again(meta) or meta.get("split_compares") is True
    ) and not check.get("uncounted") and not check.get("unrestored")

    return decides


def uncompared_brief(
    brief: dict[str, Any], reference: Any, absent: dict[str, Any],
    verdict: dict[str, Any]
) -> dict[str, Any]:
    """
    今のやり方とどこでも比べていない結果の要約 (灰) を返す関数

    Parameters
    ----------
    brief: dict[str, Any]
        正解か実際の値と比べた要約
    reference: Any
        要約の reference_points
    absent: dict[str, Any]
        今のやり方と比べていない訳 (uncompared_current)
    verdict: dict[str, Any]
        元の実験の判定

    Returns
    ----------
    found: dict[str, Any]
        灰の要約. 理由は比べていないこと, 次にすることは比べるためにする
        こと
    """
    learned = verdict.get("level") in ("good", "unclear", "bad")
    reason = ("" if learned else UNJUDGED) + absent_text(
        ABSENT_REASON, absent
    )
    found = uncounted_brief(
        brief, reference, reason, str(absent.get("next"))
    )

    return found


def doubted_brief(
    brief: dict[str, Any], reference: Any, doubt: Any, verdict: dict[str, Any]
) -> dict[str, Any]:
    """
    渡した表か, 学習の後に書き出し直した分割に, 学習に使った件が混ざっている
    かもしれず, 学習のときの判定で決められない結果の要約 (灰) を返す関数

    Parameters
    ----------
    brief: dict[str, Any]
        正解か実際の値と比べた要約
    reference: Any
        要約の reference_points
    doubt: Any
        混ざっていないと言い切れない理由 (trained_rows.mark_trained_rows か
        DOUBT_SPLIT)
    verdict: dict[str, Any]
        元の実験の判定

    Returns
    ----------
    found: dict[str, Any]
        灰の要約
    """
    learned = verdict.get("level") in ("good", "unclear", "bad")
    reason = CHANGED_REASON if doubt == DOUBT_SPLIT else DOUBT_REASON
    found = uncounted_brief(
        brief, reference, ("" if learned else UNJUDGED) + reason,
        DOUBT_STEPS.get(str(doubt), DOUBT_STEPS[DOUBT_ROWS])
    )

    return found


def few_brief(
    brief: dict[str, Any], reference: Any, few: Any, verdict: dict[str, Any]
) -> dict[str, Any]:
    """
    正解と比べた件が少なく, 学習のときの判定で決められない結果の要約 (灰) を
    返す関数

    Parameters
    ----------
    brief: dict[str, Any]
        正解か実際の値と比べた要約
    reference: Any
        要約の reference_points
    few: Any
        正解と比べた件の数
    verdict: dict[str, Any]
        元の実験の判定

    Returns
    ----------
    found: dict[str, Any]
        灰の要約
    """
    learned = verdict.get("level") in ("good", "unclear", "bad")
    found = uncounted_brief(
        brief, reference,
        ("" if learned else UNJUDGED) + FEW_REASON.format(count=few), FEW_NEXT
    )

    return found


def given_point(
    verdict: dict[str, Any], meta: dict[str, Any]
) -> Optional[str]:
    """
    ここで比べると今のやり方より良くても, 学習のときの判定のままにした訳の箇条を
    返す関数

    Parameters
    ----------
    verdict: dict[str, Any]
        元の実験の判定
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    point: Optional[str]
        今のやり方とモデルの数を入れた GIVEN_POINT. 学習のときに今のやり方と
        比べていないので黄の実験でないか, 元の実験と同じ数え方で今のやり方と
        比べていなければ None
    """
    check = mapping(meta.get("check"))
    counts = current_counts(check)
    if counts is None or not lacks_current(verdict) or (
        not same_scoring(verdict, meta)
    ):
        return None
    measure, current, value = counts
    row = mapping(check.get("current_row"))
    # (今のやり方の値がある行だけで比べたときは, その件数も言う)
    part = f"値がある {count_text(row['rows'])} 件で、" if (
        row and row.get("rows") != check.get("rows")
    ) else ""
    point = part + GIVEN_POINT.format(
        name=particle_ready(str(check["current_name"])),
        measure=spaced_measure(measure), current=current, value=value,
        why=FRESH_WHY if fresh_split(meta) else UNSURE_WHY
    )

    return point


def same_scoring(verdict: dict[str, Any], meta: dict[str, Any]) -> bool:
    """
    推論した表を, 元の実験の判定と同じ数え方で比べたかを返す関数

    Parameters
    ----------
    verdict: dict[str, Any]
        元の実験の判定
    meta: dict[str, Any]
        result.yaml の中身 (check は正解と比べた確認)

    Returns
    ----------
    same: bool
        損で判定した実験は損で, 指標で判定した実験は同じ指標で比べて
        いれば True
    """
    check = mapping(meta.get("check"))
    lost = check.get("metric") == "loss"
    same = lost if verdict.get("measure") == "decision" else not (
        lost or check.get("chosen_metric")
        or mapping(meta.get("rivals")).get("other_metric")
    )

    return same


def lacks_current(verdict: dict[str, Any]) -> bool:
    """
    学習のときに今のやり方と十分に比べていないので黄になった実験かを返す
    関数

    Parameters
    ----------
    verdict: dict[str, Any]
        元の実験の判定

    Returns
    ----------
    lacks: bool
        黄の判定の文が, 比べるまでは良いと言えないこと (UNTESTED_UNCLEAR)
        か, 前の学習のスクリプトで一部の行としか比べられなかったこと
        (PARTIAL_TAIL) を言っていれば True
    """
    text = str(verdict.get("text") or "")
    lacks = verdict.get("level") == "unclear" and (
        UNTESTED_UNCLEAR in text or PARTIAL_TAIL in text
    )

    return lacks


def absent_text(form: str, absent: dict[str, Any]) -> str:
    """
    今のやり方と比べていないことの文を, 相手の名前と理由を入れて返す関数

    Parameters
    ----------
    form: str
        文の形 (ABSENT_POINT か ABSENT_REASON)
    absent: dict[str, Any]
        確認の absent (name, reason, next)

    Returns
    ----------
    text: str
        文
    """
    text = form.format(
        name=particle_ready(str(absent.get("name"))),
        reason=absent.get("reason")
    )

    return text


def from_split(meta: dict[str, Any]) -> bool:
    """
    元のデータセットのテスト用の分割を推論した結果かを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (ids はテスト用の分割の結果だけが持つ)

    Returns
    ----------
    split: bool
        テスト用の分割の結果なら True
    """
    return isinstance(meta.get("ids"), dict)


def fresh_split(meta: dict[str, Any]) -> bool:
    """
    学習に使っていない行だけだと確かめたテスト用の分割の結果かを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    fresh: bool
        データセットが学習のときのままの分割の結果なら True. 学習の後に
        書き出し直していれば, 学習に使った行が混ざっているかもしれないので
        False. 確かめられない分割と, 確かめる前の版の結果も False
    """
    return from_split(meta) and meta.get("split_state") == SPLIT_SAME


def split_words(
    brief: dict[str, Any], meta: dict[str, Any]
) -> dict[str, Any]:
    """
    テスト用の分割の結果の要約で, 渡していない表を「渡した表」と言わない
    ようにする関数

    Parameters
    ----------
    brief: dict[str, Any]
        要約
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    found: dict[str, Any]
        理由, 次にすること, 箇条, 数の文の「渡した表」を「テスト用の分割」に
        した要約 (渡した表の結果はそのまま)
    """
    if not from_split(meta):
        return brief
    found = dict(brief)
    for key in ("reason", "next"):
        if isinstance(brief.get(key), str):
            found[key] = brief[key].replace(GIVEN, SPLIT)
    if isinstance(brief.get("points"), list):
        found["points"] = [
            str(point).replace(GIVEN, SPLIT) for point in brief["points"]
        ]
    if isinstance(brief.get("measures"), list):
        found["measures"] = [
            {**row, "text": str(row.get("text")).replace(GIVEN, SPLIT)}
            for row in brief["measures"]
        ]

    return found


def untested_next(verdict: dict[str, Any]) -> Optional[str]:
    """
    学習のときの評価に足りない所があるので黄になった実験の, 次にすることを
    返す関数

    データを増やしても比べる相手より良いかは分からないので, 足りない所を
    埋めるためにすることを出す

    Parameters
    ----------
    verdict: dict[str, Any]
        元の実験の判定

    Returns
    ----------
    text: Optional[str]
        判定の文にある, 学習し直すためにすることの文 (「ください。」で終わる
        文) を, 足りない所ごとに並べたもの. 今のやり方と比べるための文が
        無ければ LEARN_AGAIN. 予測を使わずに決める場合と比べていないときは,
        何と比べるのかを補った PLAIN_NEXT. 差が偶然の範囲なので黄になった
        実験と, することの文が無い判定は None
    """
    text = str(verdict.get("text") or "")
    lacks = lacks_current(verdict)
    if not lacks and (
        verdict.get("level") != "unclear"
        or str(verdict.get("title")).endswith(NO_GAP_TITLE)
    ):
        return None
    steps: list[str] = []
    if lacks:
        told = current_advice(text)
        head, longer = ADVICE_HEADS
        steps.append(
            longer + told.removeprefix(head) if told.startswith(head)
            else told or LEARN_AGAIN
        )
        # (他の足りない所の文は, 今のやり方と比べていないことの文の後)
        text = text.partition(
            UNTESTED_UNCLEAR if UNTESTED_UNCLEAR in text else PARTIAL_TAIL
        )[2]
    if verdict.get("title") == PLAIN_TITLE:
        # (前にある, 今のやり方の問いに答える勧めは, 黄の理由ではないので外す)
        text = PLAIN_NEXT + text.partition(PLAIN_UNCLEAR)[2]
    steps += [f"{sentence}。" for sentence in text.split("。")
              if sentence.endswith("ください")]
    # することが同じで「比べるには、」などの頭だけが違う文は, 1 つにする
    advice = {step.rsplit("には、", 1)[-1]: step for step in steps}

    return "".join(advice.values()) or None


def current_advice(text: str) -> str:
    """
    判定の文から, 今のやり方と比べるためにすることの文を取り出す関数

    Parameters
    ----------
    text: str
        元の実験の判定の文

    Returns
    ----------
    advice: str
        UNTESTED_UNCLEAR の前の, 「ください。」で終わる文 (無ければ空)
    """
    before, found, _ = text.partition(UNTESTED_UNCLEAR)
    last = before.removesuffix("。").rsplit("。", 1)[-1]
    advice = f"{last}。" if found and last.endswith("ください") else ""

    return advice


def uncounted_brief(
    brief: dict[str, Any], reference: Any, reason: str,
    next_step: str = UNCOUNTED_NEXT
) -> dict[str, Any]:
    """
    学習・評価の相手の一部と渡した表で比べておらず, 元の実験の判定も無い
    結果の要約 (灰) を返す関数

    Parameters
    ----------
    brief: dict[str, Any]
        正解か実際の値と比べた要約
    reference: Any
        要約の reference_points (判定の文を外し, 数と参考であることの文に
        した箇条. 無ければ要約の箇条のまま)
    reason: str
        理由の文 (UNCOUNTED_REASON, UNRESTORED_REASON か, 今のやり方と
        比べていないことの文)
    next_step: str = UNCOUNTED_NEXT
        次にすること

    Returns
    ----------
    found: dict[str, Any]
        灰の要約. 理由は足りないものと次にすることから始める
    """
    # 学習のときの評価で出したと言う参考の文は, 判定が無いことと食い違う
    # ので外す. 理由の文は箇条に重ねない
    points = [
        point for point in (
            reference if isinstance(reference, list)
            else brief.get("points") or []
        ) if point != REFERENCE_POINT and point not in reason
    ]
    found = {
        **{key: value for key, value in brief.items() if key != "title"},
        "verdict": "unknown", "level": "unknown",
        "reason": reason,
        "next": next_step,
        "points": points,
    }

    return found


def chain_verdict(
    meta: dict[str, Any], verdict: dict[str, Any]
) -> Optional[dict[str, Any]]:
    """
    段をつないだ結果の結論の判定を, result.yaml にコピーする形で返す関数

    判定は aligned_brief で決めたものをコピーするだけにする (学習・評価の段階が
    このアプリを読み込まずに, 結論の画面と同じ判定と文を出すため)

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身
    verdict: dict[str, Any]
        元の実験の判定 (result_verdicts.result_verdict)

    Returns
    ----------
    found: Optional[dict[str, Any]]
        level (判定の色), verdict (ラベルのキー), label (色の言葉. 緑,
        黄, 赤は理由の文の頭の言葉, 灰はバッジの語の「判定できない」),
        heading (理由の箇条の見出し), reason (理由の文). 段をつないだ
        結果でないか,
        要約を決められなければ None
    """
    if not isinstance(meta.get("chain"), dict):
        return None
    brief = aligned_brief(safe_brief(meta), verdict, meta)
    if brief is None:
        return None
    key, level = brief.get("verdict"), brief.get("level")
    reason = brief.get("reason")
    if (
        key not in LEVEL_VERDICTS.values() or not isinstance(reason, str)
        or level not in REASON_HEADINGS
    ):
        return None
    found = {
        "level": level, "verdict": key,
        "label": REASON_HEADS.get(level, LEVEL_BADGES[level]),
        "heading": REASON_HEADINGS[level], "reason": reason,
    }

    return found


def with_level(brief: Optional[dict[str, Any]]) -> Optional[dict[str, Any]]:
    """
    要約に, ラベルから判定の色 (level) を足す関数

    Parameters
    ----------
    brief: Optional[dict[str, Any]]
        要約

    Returns
    ----------
    found: Optional[dict[str, Any]]
        level を足した要約 (当てになるは good, 当てにならないは bad, 他は
        unknown. 色を決めた要約 (黄に下げた要約など) は level をそのまま)
    """
    if brief is None:
        return brief
    if brief.get("level") in ("good", "unclear", "bad", "unknown"):
        return brief
    found = {**brief, "level": VERDICT_LEVELS.get(str(brief.get("verdict")),
                                                  "unknown")}

    return found


def with_measures(
    brief: dict[str, Any], verdict: dict[str, Any], role: str,
    use: Optional[str] = None
) -> dict[str, Any]:
    """
    要約の測った数に, 学習のときの評価の数を足す関数

    Parameters
    ----------
    brief: dict[str, Any]
        要約
    verdict: dict[str, Any]
        元の実験の判定
    role: str
        学習のときの評価の数の役割 (判定に使った数なら basis, 他は other)
    use: Optional[str] = None
        判定に使ったデータの呼び方 (experiment_measure)

    Returns
    ----------
    found: dict[str, Any]
        学習のときの評価の数と列ごとの結果を足した要約. basis なら先頭に,
        他の数を other にして並べる
    """
    found = experiment_measure(verdict, use)
    if found is None:
        return brief
    measures = [
        dict(item) for item in brief.get("measures") or []
        if isinstance(item, dict)
    ]
    added = [
        {"text": found, "role": role},
        *({"text": text, "role": "other"}
          for text in column_measures(verdict)),
    ]
    if role == "basis":
        measures = [*added, *({**item, "role": "other"} for item in measures)]
    else:
        measures = [*measures, *added]
    result = {**brief, "measures": measures}

    return result


def decision_changed(meta: dict[str, Any]) -> bool:
    """
    結果の意思決定の損得か境目が, 学習のときの決め方と違うかを返す関数

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身 (decision と, 推論パッケージの決め方の
        trained_decision)

    Returns
    ----------
    changed: bool
        件数と費用の上限 (LIMIT_KEYS) を除いた項目が 1 つでも違えば真.
        どちらかの決め方が無い結果は偽
    """
    decided = mapping(meta.get("decision")).get("decision")
    trained = meta.get("trained_decision")
    if not isinstance(decided, dict) or not isinstance(trained, dict):
        return False
    keys = (set(decided) | set(trained)) - LIMIT_KEYS
    for key in keys:
        mine, theirs = decided.get(key), trained.get(key)
        if is_number(mine) and is_number(theirs):
            if float(mine) != float(theirs):
                return True
        elif mine != theirs:
            return True

    return False


def changed_brief(brief: dict[str, Any]) -> dict[str, Any]:
    """
    決め直した損得の結果の要約を, 判定できない (灰) にする関数

    Parameters
    ----------
    brief: dict[str, Any]
        要約

    Returns
    ----------
    found: dict[str, Any]
        灰 (判定できない) にし, 理由と次にすることを決め直した損得の文に
        した要約
        (元の理由の箇条は根拠として後ろに残す)
    """
    found = {
        **{key: value for key, value in brief.items() if key != "title"},
        "verdict": "unknown", "level": "unknown",
        "reason": f"{CHANGED_REASON}",
        "next": CHANGED_NEXT,
        "points": [CHANGED_REASON, *(brief.get("points") or [])],
    }

    return found


def experiment_brief(
    brief: dict[str, Any], verdict: dict[str, Any], meta: dict[str, Any],
    behind: Any = None, use: Optional[str] = None
) -> dict[str, Any]:
    """
    元の実験の判定 (緑, 黄, 赤) を結論の判定にした要約を返す関数

    Parameters
    ----------
    brief: dict[str, Any]
        正解か実際の値と比べた要約 (check_level が赤でない)
    verdict: dict[str, Any]
        元の実験の判定
    meta: dict[str, Any]
        result.yaml の中身
    behind: Any = None
        答え合わせで結論どおりの損が相手より大きく, 差がはっきりしない
        ときの文 (behind_text. 無ければ None)
    use: Optional[str] = None
        判定に使ったデータの呼び方 (experiment_measure)

    Returns
    ----------
    found: dict[str, Any]
        verdict と level を元の実験の判定の色にし, 理由を学習の評価の見出し
        と数を入れた 1 文にした要約. 理由の箇条は, 答え合わせで負けた文,
        学習のときの評価の文, 元の箇条の順. basis は experiment (画面が
        バックテストの欄の断りを出すかを決める)
    """
    level = str(verdict.get("level"))
    changed = LEVEL_VERDICTS[level]
    title = verdict.get("title")
    text = verdict.get("text")
    detail = text if isinstance(text, str) and text else ""
    found_text = experiment_measure(verdict, use)

    # 箇条の先頭は, 答え合わせで負けたこと, 判定に使った数の順
    points: list[Any] = []
    if isinstance(behind, str) and behind:
        unit = action_words(meta)[2]
        where = SPLIT_USES_SHORT.get(str(verdict.get("split")), "テスト用の")
        rows = verdict.get("rows")
        points.append(
            f"{behind}判定は{where} {count_text(rows)} {unit}で出しています。"
            if is_number(rows) else behind
        )
    points.append(found_text if found_text is not None else (
        f"学習の評価の判定は「{title}」です。"
    ))
    # 渡した表の数が学習のときの評価と同じ数なら, 同じ説明になるので
    # 元の箇条の 2 つ (渡した表の数と, 同じ件の比べる相手の数) を外す.
    # 数え直せた相手の箇条も, 数を出さないので外す
    before = list(brief.get("points") or [])
    same = found_text is not None and same_measure(verdict, meta)
    if same:
        before = [
            point for point in before[2:]
            if not (isinstance(point, str) and point.startswith(COUNTED_HEAD))
        ]
    # 渡した表の数が参考であることの文は, その数を続けないときと, 答え
    # 合わせで負けた文が判定に使った数を言うときは添えない
    if same or (isinstance(behind, str) and behind):
        before = [point for point in before if point != REFERENCE_POINT]
    points.extend(before)

    # 次にすること (緑は元の要約が当てになるならその文)
    good_next = brief.get("next") if brief.get("verdict") == "reliable" else (
        AHEAD_NEXT if isinstance(meta.get("ahead_tally"), dict)
        else "新しい表でも同じように当たるか確認してから使ってください。"
    )
    found = {
        **{key: value for key, value in brief.items() if key != "title"},
        "verdict": changed, "level": level, "basis": "experiment",
        "reason": f"{head_of(changed)}学習の評価で{title}。{detail}",
        "next": untested_next(verdict) or level_next(level, str(good_next)),
        "points": points,
    }
    # 問題の設定で答えた相手と比べずに上回ったときは, ML-Quest の見出し
    if level == "good" and isinstance(title, str) and title != TITLES["good"]:
        found["title"] = title
    found = with_measures(found, verdict, "basis", use)

    return found


def followed_rule(meta: dict[str, Any]) -> Optional[dict[str, Any]]:
    """
    元の実験の判定の色を結論にする, 分類と量でない結果の決まりを返す関数

    検索, 効果, 異常, ランキングのテンプレートは, 評価に比べる相手との差の列を
    書き, 需要のテンプレートは損の差の表 (decision_<分割>) を書くので, 学習・評価
    の段階が緑, 黄, 赤を出す. 要約は, 同じ評価を
    基準と比べるだけ (検索, 効果, 需要, 異常) か, 比べる基準を持たない
    (ランキング) ので, 結論はその判定の色にそろえる. 列の出力でない結果
    (領域, 文, 配列など. 文字起こしの微調整は微調整の前のモデルと比べる)
    は, 要約が渡したデータを正解の列と比べないので, 学習・評価の段階の
    判定をそのまま結論にする

    Parameters
    ----------
    meta: dict[str, Any]
        result.yaml の中身

    Returns
    ----------
    rule: Optional[dict[str, Any]]
        use (判定に使ったデータの呼び方. None なら分割の名前から
        SPLIT_USES で, 辞書なら分割の名前からその辞書で引く),
        good, unclear, bad (判定の色ごとの次にすること), points (箇条の
        置き換え. 元の箇条から替える文への辞書), note (理由の文の最後に
        足す断り). 当たらない結果は None
    """
    kind = meta.get("kind")
    rule: Optional[dict[str, Any]]
    if isinstance(meta.get("search"), dict):
        # 学習しない検索のテンプレートの, 学び直す文を出さない扱い
        rule = {"use": SEARCH_USE, "good": SEARCH_NEXT,
                "unclear": SEARCH_NEXT, "bad": SEARCH_RETRY_NEXT}
    elif kind == "uplift":
        # 効果は当てになるとき以外も, 試験と効果の見える列を勧める文
        rule = {"use": None, "good": UPLIFT_NEXT,
                "unclear": UPLIFT_RETRY_NEXT, "bad": UPLIFT_RETRY_NEXT}
    elif kind == "demand":
        rule = {"use": None, "good": DEMAND_NEXT,
                "unclear": UNCLEAR_NEXT, "bad": RETRAIN_NEXT}
    elif kind == "anomaly":
        rule = {"use": None, "good": ANOMALY_NEXT,
                "unclear": UNCLEAR_NEXT, "bad": RETRAIN_NEXT}
    elif meta.get("output_form") == "ranking":
        # 人気順と比べた学習の評価で決めるので, 渡した表の割合は参考.
        # 正解の反応の表を渡していない緑は, 表を選ぶ案内のまま
        good = (
            RANKING_NEXT if ranking_share(meta) is not None
            else RANKING_TABLE_NEXT
        )
        rule = {"use": None, "good": good,
                "unclear": RANKING_RETRY_NEXT, "bad": RANKING_RETRY_NEXT,
                "points": {RANKING_UNJUDGED: RANKING_REFERENCE}}
    elif plain_output(meta):
        # 列の出力でない結果 (領域, 文, 配列など) は, 渡したデータを正解の
        # 列と比べないので, 学習のときの評価の判定だけで決める. そのことは
        # 箇条で断る (理由の文にも足すと, 先頭の 1 行と箇条で 2 度出るため).
        # 文, 時間の区間, 音声で渡したデータの正解と比べた数か比べなかった
        # 理由があれば, その箇条に参考であることを添える
        point = next(
            (text for text in truth_texts(meta) if text is not None), None
        )
        swaps = (
            {point: f"{point}{TRUTH_REFERENCE}"} if point is not None
            else {uncompared_point(meta): OUTPUT_REFERENCE}
        )
        rule = {"use": OUTPUT_USES, "good": output_next(meta),
                "unclear": OUTPUT_UNCLEAR_NEXT, "bad": OUTPUT_RETRY_NEXT,
                "points": swaps}
    else:
        rule = None

    return rule


def followed_brief(
    brief: dict[str, Any], verdict: dict[str, Any], meta: dict[str, Any],
    rule: dict[str, Any], better_point: Any = None, reference: Any = None
) -> dict[str, Any]:
    """
    検索, 効果, 需要, 異常, ランキング, 列の出力でない結果の要約を, 元の
    実験の判定 (緑, 黄, 赤) の色にする関数

    元の実験の判定は, 評価を比べる相手との差の表として読んだもの (検索は
    Recall@K と NDCG@K の悪い方, 効果は Qini 係数, 需要は損の差の表の
    最も手強い相手との発注の損,
    異常は Precision@K, ランキングは人気順と比べた Recall@K, NDCG などの
    悪い方). 効果で渡した表を使って数え直した
    Qini 係数が 0 以下なら, 緑の結論を黄に下げる (どちらの値にも検定が
    無く, 渡した表は結論を使う場面に近いため)

    Parameters
    ----------
    brief: dict[str, Any]
        型ごとの要約 (better_point を除いたもの)
    verdict: dict[str, Any]
        元の実験の判定 (level が good, unclear, bad のどれか)
    meta: dict[str, Any]
        result.yaml の中身
    rule: dict[str, Any]
        followed_rule の決まり
    better_point: Any = None
        上回ったことの箇条 (緑でない結論では外す)
    reference: Any = None
        渡した表の判定が結論の色を変えないときの箇条 (効果の
        reference_points. 渡した表の判定の文を外し, 数と参考であることの
        文にしたもの. 無ければ None)

    Returns
    ----------
    found: dict[str, Any]
        experiment_brief で決めた要約. 判定に使ったデータは決まりの use で
        呼び, 次にすることは決まりの判定の色ごとの文にする. 決まりに断り
        (note) があれば理由の文の最後に足す
    """
    level = str(verdict.get("level"))
    # 効果の渡した表で数え直した判定 (赤と, 信頼区間の無い 0 以下は, 結論を
    # 下げることがある)
    measured = (
        measured_level(meta) if meta.get("kind") == "uplift" else None
    )
    lowered = (measured == "bad" and level != "bad") or (
        measured == "untested" and level == "good"
    )
    # 渡した表の判定が結論の色を変えないときは, その判定の文を外して数を
    # 参考の数にする
    if isinstance(reference, list) and not lowered:
        brief = {**brief, "points": reference}
    # 上回ったことの箇条は, 緑でない結論と食い違うので外す
    if level != "good" and isinstance(better_point, str):
        brief = {**brief, "points": [
            point for point in brief.get("points") or []
            if point != better_point
        ]}
    # 型ごとの箇条の置き換え (ランキングの比べる基準が無いことの文など)
    swaps = rule.get("points") or {}
    if swaps:
        brief = {**brief, "points": [
            swaps.get(point, point) if isinstance(point, str) else point
            for point in brief.get("points") or []
        ]}
    use = rule["use"]
    if isinstance(use, dict):
        use = use.get(str(verdict.get("split")))
    found = experiment_brief(brief, verdict, meta, use=use)
    # 型ごとの次にすること (学習しない検索で学び直す文を出さないため)
    found["next"] = rule[level]
    # 効果で, 渡した表で数え直した Qini 係数の信頼区間が全て 0 より下のときの
    # 赤への引き下げ (分類と量の推論した表の判定が赤のときと同じ扱い. 信頼区間が
    # 0 を含むときは偶然の範囲なので色を変えない)
    if measured == "bad" and level != "bad":
        found = {
            **{key: value for key, value in found.items() if key != "title"},
            "verdict": "unreliable", "level": "bad",
            "reason": (
                f"{head_of('unreliable')}{UPLIFT_MEASURED_BAD}"
            ),
            "next": UPLIFT_RETRY_NEXT,
            # 箇条の最後の数え直しの文は, 先頭の文と同じ中身なので外す.
            # 分けて残した行で良いという箇条も, 赤の結論の色を決めなかった
            # 判定の文なので外す
            "points": [UPLIFT_MEASURED_BAD, *(
                point for point in found.get("points") or []
                if point not in (UPLIFT_MEASURED_POINT, better_point)
            )],
        }
    # 信頼区間の無い結果で, 緑なのに数え直した Qini 係数が 0 以下のときの黄への
    # 引き下げ (検定の無い 2 つの値が逆の向きを示し, 片方だけで当てになる
    # とは言えないため)
    if measured == "untested" and level == "good":
        found = {
            **{key: value for key, value in found.items() if key != "title"},
            "verdict": "unknown", "level": "unclear",
            "reason": f"{UPLIFT_MEASURED_WORSE}",
            "next": UPLIFT_RETRY_NEXT,
            # 箇条の最後の数え直しの文は, 先頭の文と同じ中身なので外す.
            # 分けて残した行で良いという箇条も, 黄に下げた結論と食い違う
            # ので外す
            "points": [UPLIFT_MEASURED_WORSE, *(
                point for point in found.get("points") or []
                if point not in (UPLIFT_MEASURED_POINT, better_point)
            )],
        }

    return found


def lowered_brief(
    brief: Optional[dict[str, Any]], verdict: dict[str, Any],
    meta: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """
    分類と量でない結果の要約の確かさを, 元の実験の結果の良し悪しの判定に
    そろえる関数

    そろえるのは確かさを下げる向きだけ. 赤の実験の結果は「当てに
    ならない」(赤), 黄の実験の「当てになる」は「差がはっきりしない」(黄)
    にする.
    緑と判定できない実験と, 判定より確かさの低い要約はそのまま (推論した
    表の正解と比べて当てにならないと分かった結果を, 学習の評価で当てに
    なるとは言わないため)

    Parameters
    ----------
    brief: Optional[dict[str, Any]]
        brief_of の要約 (要約を持たない結果は None)
    verdict: dict[str, Any]
        元の実験の判定 (result_verdicts.result_verdict)
    meta: Optional[dict[str, Any]] = None
        result.yaml の中身 (渡した表の数が学習のときの評価と同じかを
        見るため. 省くと見ない)

    Returns
    ----------
    aligned: Optional[dict[str, Any]]
        そろえた要約. 変えたときの理由は判定の言葉, 学習の評価の見出しと
        数を入れた 1 文の順
    """
    level = verdict.get("level")
    if brief is None:
        return brief
    # 学習のときの評価の数も, どのデータで測ったかを添えて並べる
    found = experiment_measure(verdict)
    measures = [
        dict(item) for item in brief.get("measures") or []
        if isinstance(item, dict)
    ]
    if found is not None:
        measures.append({"text": found, "role": "other"})
        # 列ごとの結果を後ろに並べる (全ての列が緑のとき, 判定の文は列ごと
        # の結果を見るように促す文で終わるため)
        measures.extend({"text": text, "role": "other"}
                        for text in column_measures(verdict))
    if measures:
        brief = {**brief, "measures": measures}
    if level not in ("bad", "unclear"):
        return brief
    if level == "bad" and brief["verdict"] != "unreliable":
        changed, next_step = "unreliable", RETRAIN_NEXT
    elif level == "unclear" and brief["verdict"] == "reliable":
        changed, next_step = "unknown", TARGET_NEXT
    else:
        return brief
    # 確かさを下げたときは, 学習のときの評価の数が判定に使った数
    if found is not None:
        brief = {**brief, "measures": [
            {"text": found, "role": "basis"},
            *(
                {**item, "role": "other"} for item in measures
                if item.get("text") != found
            ),
        ]}
    text = verdict.get("text")
    detail = f"{text}" if isinstance(text, str) and text else ""
    # 箇条の先頭は判定に使った数 (学習のときの評価の文. スマホは箇条を
    # そのまま出すので, スマホでも判定に使った数が見える). 文が無ければ
    # 学習の評価の判定の見出し. 続きは元の箇条の 2 つまで (渡した表の数と,
    # 同じ件で比べる相手の数. 3 つ目の「よく当たる」は下げた確かさと
    # 食い違うので外す)
    before = [item for item in brief.get("points") or []]
    points = [found] if found is not None else [
        f"学習の評価の判定は「{verdict.get('title')}」です。"
    ]
    # 渡した表の数が学習のときの評価と同じ数なら, 同じ説明になるので
    # 学習のときの評価の文だけを残す
    if found is None or meta is None or not same_measure(verdict, meta):
        points.extend(before[:2])
    # 学習に使った件を見分けられない注意と, 何と比べたかは, 外さずに残す
    points.extend(
        item for item in before[2:]
        if isinstance(item, str) and item.startswith(
            (UNCHECKED_HEAD, CHANGED_HEAD, *RIVAL_HEADS)
        )
    )
    # 見出し (untested_title) は「当てになる」のときだけのものなので外す
    aligned = {
        **{key: value for key, value in brief.items() if key != "title"},
        "verdict": changed, "level": level,
        "reason": (
            f"{head_of(changed)}学習の評価で"
            f"{verdict.get('title')}。{detail}"
        ),
        "next": next_step,
        "points": points,
    }

    return aligned
