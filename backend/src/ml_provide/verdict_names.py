"""
この結果の判定 (要約の level) の名前の表

判定の色 (level の good, unclear, bad, unknown) は briefs.py が決めるので,
理由の文の頭と理由の見出しもここに 1 つだけ置く. 色ごとの語は ML-Studio の
docs/DESIGN.md の R33 の「判定の定義」の表のとおり. 「この結果: <語>」の語は
ML-Quest の LEVEL_BADGES が持つ. このアプリの画面は /api/names から,
ML-Studio は import して読む
"""

from ml_quest.verdict import LEVEL_BADGES

# 理由の文 (要約の reason) の頭の言葉. 画面はこの言葉に色を付ける. 灰
# (unknown) は頭を付けず, 理由の文を何が足りないかから始める (バッジの
# 「判定できない」と同じ語を続けて並べないため)
REASON_HEADS = {
    "good": "当てになる",
    "unclear": "差がはっきりしない",
    "bad": "当てにならない",
}

# 結論のカードと結果の一覧のラベル (「この結果: <バッジの語>」)
VERDICT_NAMES = {
    level: f"この結果: {badge}" for level, badge in LEVEL_BADGES.items()
}

# 理由の箇条書きの見出し. 灰は失敗でなく, 判定に使う数がそろっていない
# ことなので「当てにできない」とは書かない
REASON_HEADINGS = {
    "good": "当てにできる理由",
    "unclear": "差がはっきりしない理由",
    "bad": "なぜ当てにできないか",
    "unknown": "なぜ判定できないか",
}
