"""
この結果の判定 (要約の verdict) の名前の表

値 (reliable, unreliable, unknown) は briefs.py が決めるので, 名前もここに
1 つだけ置く. このアプリの画面は /api/names から, ML-Studio は import して
読む. どこからでも軽く読めるように, このモジュールは他のモジュールを読まない
"""

# 判定の言葉. 理由の文 (要約の reason) の頭に付き, 画面はこの言葉に色を付ける
VERDICT_LABELS = {
    "reliable": "当てになる",
    "unreliable": "当てにならない",
    "unknown": "確認できない",
}

# 結論のカードと結果の一覧のラベル
VERDICT_NAMES = {
    "reliable": "この結果: 良い",
    "unknown": "この結果: 注意",
    "unreliable": "この結果: 失敗",
}

# 理由の箇条書きの見出し. 確認できない (unknown) のは失敗でなく, まだ
# 確認できないことなので「当てにできない」とは書かない. 結論の判定の色が
# 黄 (要約の level が unclear) の見出しは unclear のキー
REASON_HEADINGS = {
    "reliable": "当てにできる理由",
    "unknown": "なぜ確認できないか",
    "unreliable": "なぜ当てにできないか",
    "unclear": "差がはっきりしない理由",
}
