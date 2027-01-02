import type { DecisionResult } from '../api/types'
import type { Brief } from '../api/types'
import {
  actionCellText,
  actionCountText,
  conclusionNote,
  conclusionSentence,
  chainCriteriaLines,
  criteriaLines,
  labelText,
  premiseTiles,
  reasonPoints,
  TERMS_PARTICLES,
  termsHint,
  totalHead,
  triedPoints,
  triedReasonsNote,
} from './conclusion'
import shared from './conclusion-cases.json'

const triage = {
  decision: { type: 'triage', positive: 'yes', miss_cost: 9, false_alarm_cost: 1 },
  summary: { rows: 1200, acting: 30, expected_cost: 2500.5 },
  sentences: [],
  notes: [],
} as unknown as DecisionResult

describe('結論の 1 文と前提', () => {
  it('件数は 3 桁ごとに区切り, 数え方が問題の言葉に無ければ件で書く', () => {
    expect(conclusionSentence(triage, null)).toBe('1,200 件のうち 30 件を回す。')
    expect(conclusionSentence(triage, null, { action: 'に確認する', unit: null })).toBe(
      '1,200 件のうち 30 件を回す。',
    )
    const select = { ...triage, decision: { type: 'select' } } as unknown as DecisionResult
    expect(conclusionSentence(select, null)).toBe('1,200 件のうち 30 件を選ぶ。')
    expect(conclusionSentence(triage, null, { action: 'に確認する', unit: '台' })).toBe(
      '1,200 台のうち 30 台に確認する。',
    )
  })

  it('量を決める意思決定は量を足す件数を言い, 補足は足す量', () => {
    const quantity = {
      decision: { type: 'quantity', under_cost: 3, over_cost: 1 },
      summary: { rows: 48, acting: 40, amount: 1234.5 },
      sentences: [],
      notes: [],
    } as unknown as DecisionResult
    expect(conclusionSentence(quantity, null)).toBe('48 件のうち 40 件に量を足す。')
    expect(conclusionNote(quantity)).toBe('足す量は合わせて 1,235。')
    // 推論のときに先の行を足したら、件数に入ることを後ろに添える
    expect(conclusionNote(quantity, null, false, null, 1)).toBe(
      '足す量は合わせて 1,235。このうち 1 件は先の日の答えのために足した行。',
    )
    // 学習した値の範囲の外の行があることは前に添える
    expect(conclusionNote(quantity, null, false, null, 1, '範囲の外の行があります。')).toBe(
      '範囲の外の行があります。足す量は合わせて 1,235。このうち 1 件は先の日の答えのために足した行。',
    )
    // 試している間に補足が無くても、足した行の文は出す
    expect(conclusionNote(triage, null, true, null, 2)).toBe(
      'このうち 2 件は先の日の答えのために足した行。',
    )
  })

  it('振り分けの補足は見込みの損とその内訳で, 上限の無い前提は「上限なし」', () => {
    expect(conclusionNote(triage)).toBe(
      '見込みの損は 2,501。見逃し 1 件の損を 9、空振り 1 件の損を 1 として、予測の確率から見積もった。',
    )
    // 問題の言葉があれば数え方を合わせる
    expect(conclusionNote(triage, null, false, { action: 'を読む', unit: '本' })).toBe(
      '見込みの損は 2,501。見逃し 1 本の損を 9、空振り 1 本の損を 1 として、予測の確率から見積もった。',
    )
    // 損の重さが列の名前なら、行ごとに違うので内訳を書かない
    const byColumn = {
      ...triage,
      decision: { ...triage.decision, miss_cost: 'loss' },
    } as unknown as DecisionResult
    expect(conclusionNote(byColumn)).toBe('見込みの損は合わせて 2,501。')
    // 試している間は見込みの損を出さない
    expect(conclusionNote(triage, null, true)).toBeNull()
    expect(premiseTiles(triage.decision)).toEqual([
      { key: 'miss_cost', label: '当たりを見逃す損', value: '9' },
      { key: 'false_alarm_cost', label: '外れを回す損', value: '1' },
      { key: 'capacity', label: '回せる件数の上限', value: '上限なし' },
    ])
  })

  it('問題の言葉に損の単位があれば, 見込みの損と前提の値に添える', () => {
    const words = { action: 'を読む', unit: '本', loss_unit: '分' }
    expect(conclusionNote(triage, null, false, words)).toBe(
      '見込みの損は 2,501 分。見逃し 1 本の損を 9 分、空振り 1 本の損を 1 分として、予測の確率から見積もった。',
    )
    const byColumn = {
      ...triage,
      decision: { ...triage.decision, miss_cost: 'loss' },
    } as unknown as DecisionResult
    expect(conclusionNote(byColumn, null, false, words)).toBe('見込みの損は合わせて 2,501 分。')
    const select = {
      decision: { type: 'select', value: 10, cost: 2 },
      summary: { rows: 20, acting: 5, amount: 10, expected_gain: 40 },
      sentences: [],
      notes: [],
    } as unknown as DecisionResult
    expect(conclusionNote(select, null, false, { loss_unit: '円' })).toBe(
      '費用は合わせて 10 円、見込みの得は 40 円。',
    )
    expect(premiseTiles({ ...triage.decision, capacity: 30 }, words)).toEqual([
      { key: 'miss_cost', label: '見逃し 1 本の損', value: '9 分' },
      { key: 'false_alarm_cost', label: '空振り 1 本の損', value: '1 分' },
      { key: 'capacity', label: '読む本数の上限', value: '30 本' },
    ])
    // 英字の単位は空白を挟んで続ける (「1 USDとして」にしない)
    expect(conclusionNote(triage, null, false, { ...words, loss_unit: 'USD' })).toBe(
      '見込みの損は 2,501 USD。見逃し 1 本の損を 9 USD、空振り 1 本の損を 1 USD として、予測の確率から見積もった。',
    )
    // 数え方は行動の言い方もあるときだけ (結論の 1 文と同じ)
    expect(premiseTiles({ ...triage.decision, capacity: 30 }, { unit: '本' })[2]?.value).toBe('30')
  })

  it('助詞の組が, ML-Quest と backend の組と同じかを, 共通の表で確認する', () => {
    expect(TERMS_PARTICLES).toBe(shared.particles)
  })

  it('列の名前の前提は「行ごと (列「x」)」, 確率の差の効果は数のまま書く', () => {
    const tiles = premiseTiles({
      type: 'select',
      value: 'ltv',
      cost: 100,
      effect: 0.05,
      effect_kind: 'uplift',
    })
    expect(tiles[0]).toEqual({
      key: 'value',
      label: '当たり 1 件の価値',
      value: '行ごと (列「ltv」)',
    })
    expect(tiles[2]).toEqual({ key: 'effect', label: '確率の差', value: '0.05' })
    expect(tiles.map((tile) => tile.key)).not.toContain('budget_cost')
  })

  it('意思決定が無ければ, 決めたことの括弧の中身を補足にする', () => {
    const brief = {
      decided: '3 行のうち 1 行を「良い」と判断しました (保留 1 行は accuracy に数えません)。',
      verdict: 'unknown',
      reason: '',
      next: '',
    } as const
    expect(conclusionSentence(null, brief)).toBe('3 行のうち 1 行を「良い」と判断しました')
    expect(conclusionNote(null, brief)).toBe('保留 1 行は accuracy に数えません。')
    expect(conclusionNote(null, { ...brief, decided: '3 行を予測しました。' })).toBeNull()
  })

  it('意思決定のまとめに件数が無ければ, 要約の 1 文と補足に戻す', () => {
    const broken = { ...triage, summary: { acting: 3 } } as unknown as DecisionResult
    const brief = {
      decided: '',
      verdict: 'unknown',
      reason: '',
      next: '',
      headline: '12 件のうち 9 件を「no」と判断した',
      headline_note: null,
    } as const
    expect(conclusionSentence(broken, brief)).toBe('12 件のうち 9 件を「no」と判断した')
    expect(conclusionNote(broken, brief)).toBeNull()
    expect(conclusionSentence(broken, null)).toBeNull()
  })
})

describe('結論の文の行動の言い方', () => {
  it('助詞から始まらなければ「に」を補い, 助詞だけの答えは無いものとして扱う', () => {
    expect(conclusionSentence(triage, null, { action: '確認する', unit: '台' })).toBe(
      '1,200 台のうち 30 台に確認する。',
    )
    expect(conclusionSentence(triage, null, { action: 'を発注する', unit: '品' })).toBe(
      '1,200 品のうち 30 品を発注する。',
    )
    // 助詞だけ (後ろが空) は型ごとの動詞 (数え方は問題の言葉のまま)
    for (const action of ['に', ' を ', 'で']) {
      expect(conclusionSentence(triage, null, { action, unit: '品' })).toBe(
        '1,200 品のうち 30 品を回す。',
      )
    }
  })
})

describe('行ごとの答えの行動', () => {
  const terms = { action: 'に連絡する', unit: '人', verb: '連絡する', negative: '連絡しない' }

  it('行動の言い方があれば, 選ぶか回すかの値を言い方で書く', () => {
    expect(actionCellText(true, 'triage', terms)).toBe('連絡する')
    expect(actionCellText('False', 'select', terms)).toBe('連絡しない')
    // 否定を作れない言葉は肯定も含めて値のまま
    expect(
      actionCellText(true, 'select', { action: 'に送る', verb: '送る', negative: null }),
    ).toBeNull()
  })

  it('言葉が無いか, 量を決める意思決定か, 真偽でない値は書き換えない', () => {
    expect(actionCellText(true, 'triage', null)).toBeNull()
    expect(actionCellText(true, 'triage', { unit: '人' })).toBeNull()
    expect(actionCellText(3, 'quantity', terms)).toBeNull()
    expect(actionCellText(3, 'select', terms)).toBeNull()
  })
})

describe('reasonPoints', () => {
  it('根拠の箇条に結論の文を含めない (1 枚に書き出すときに結論の文が混ざらないため)', () => {
    const brief = {
      decided: '40 行のうち 34 行を「四角」と判断しました。',
      headline: '40 件のうち 34 件を「四角」と判断した',
      verdict: 'reliable',
      reason: '当てになります。accuracy は 80 % です。',
      next: '確認する。',
      points: ['accuracy は 80 %。', '基準は 35 %。'],
    } as unknown as Brief
    const points = reasonPoints(brief)
    expect(points).toEqual(['accuracy は 80 %。', '基準は 35 %。'])
    expect(points.join('')).not.toContain('判断')
    // 箇条の無い前の API でも, 決めたことの文は入らない
    const old = reasonPoints({ ...brief, points: undefined })
    expect(old.join('')).not.toContain('判断')
  })

  it('最新の答えの結果は全体の集計を足した箇条を全て出す (答え合わせの損の比べを落とさないため)', () => {
    const points = [
      '推論した全体では、14 日のうち 4 日に傘を持っていく。',
      '答え合わせできた日が 11 日と少ないので、まだ判断できません。',
      '答え合わせできた 11 日のうち、当たり 9 日、見逃し 2 日、空振り 0 日。',
      '見逃しと空振りの損は 10。いつも傘を持っていく場合は 8、いつも傘を持っていかない場合は 15。',
    ]
    const brief = {
      decided: '2026-12-12 は傘を持っていく。',
      verdict: 'unknown',
      points,
    } as unknown as Brief
    expect(reasonPoints(brief)).toEqual(points)
  })

  it('5 つ以上の箇条も切らずに全て出す (数の上限と必ず残す箇条はバックエンドが決めるため)', () => {
    const points = [
      '推論した全体では、40 日の値を予測した (平均 16.2)。',
      'temp_mean を 3 日後の実際の値と比べた 37 日で、MAE は 1.01 です。',
      '常に平均値 (16.4) を返すモデルの MAE は 1.20 です。',
      '比べる相手は学習・評価の判定と同じ「常に平均値 (16.4) を返すモデル」です。',
      '問題の設定で答えた比べる相手「3 日後も前の日と同じと答える」とは比べていません。',
      'まだ分からない 3 日は数えていません (答えの日の実際の値が、渡した表にまだ無いため)。',
    ]
    const brief = {
      decided: '2026-12-12 の temp_mean は 16.0。',
      verdict: 'reliable',
      points,
    } as unknown as Brief
    expect(reasonPoints(brief)).toEqual(points)
  })
})

describe('triedPoints', () => {
  it('試している間は, 推論した全体の集計の箇条だけを試した決め方の文に替える', () => {
    const points = [
      '推論した全体では、14 日のうち 4 日に傘を持っていく。',
      '見逃しと空振りの損は 10。',
    ]
    expect(triedPoints(points, '14 日のうち 11 日に傘を持っていく。')).toEqual([
      '推論した全体では、14 日のうち 11 日に傘を持っていく。',
      '見逃しと空振りの損は 10。',
    ])
    // 試していないときと, 集計の箇条が無いときは替えない
    expect(triedPoints(points, null)).toEqual(points)
    expect(
      triedPoints(['見逃しと空振りの損は 10。'], '14 日のうち 11 日に傘を持っていく。'),
    ).toEqual(['見逃しと空振りの損は 10。'])
  })

  it('答えが出なかった行がある結果は「答えが出た」の頭のまま数え直す', () => {
    const points = ['答えが出た 20 日のうち 1 日に傘を持っていく。', '見逃しと空振りの損は 10。']
    expect(triedPoints(points, '20 日のうち 5 日に傘を持っていく。')).toEqual([
      '答えが出た 20 日のうち 5 日に傘を持っていく。',
      '見逃しと空振りの損は 10。',
    ])
    expect(totalHead(points[0])).toBe('答えが出た ')
    expect(totalHead('推論した全体では、14 日のうち 4 日に傘を持っていく。')).toBe(
      '推論した全体では、',
    )
    expect(totalHead('見逃しと空振りの損は 10。')).toBeNull()
    // 意思決定の無い量の結果の, 頭を付けない集計は替えない
    const amount = ['15 件の答えが出た (平均 12.5)。']
    expect(totalHead(amount[0])).toBeNull()
    expect(triedPoints(amount, '15 件のうち 3 件に傘を持っていく。')).toEqual(amount)
  })
})

describe('triedReasonsNote', () => {
  it('試している間だけ, 判定の印と箇条が動かす前の前提の数だと, 画面の文字で断る', () => {
    expect(triedReasonsNote(false, false, false, 'この結果: 注意')).toBeNull()
    expect(triedReasonsNote(true, false, false, 'この結果: 注意')).toBe(
      '結論の「この結果: 注意」の印と下の箇条は動かす前の前提で数えたもの。試した前提で数え直した数は結論と「前提を変えて試す」に出ている。',
    )
    // 推論した全体の集計を数え直したときは, それ以外の箇条だと言う
    expect(triedReasonsNote(true, true, false, 'この結果: 注意')).toBe(
      '結論の「この結果: 注意」の印と、「推論した全体では」以外の箇条は動かす前の前提で数えたもの。試した前提で数え直した数は結論と「前提を変えて試す」に出ている。',
    )
    // 画面に無い「判定」の語は使わない. 印が無ければ箇条だけを言う
    expect(triedReasonsNote(true, true, false, 'この結果: 良い')).not.toContain('判定')
    expect(triedReasonsNote(true, false)).toBe(
      '下の箇条は動かす前の前提で数えたもの。試した前提で数え直した数は結論と「前提を変えて試す」に出ている。',
    )
    // 書き出す 1 枚には「前提を変えて試す」が無いので, 断りだけにする
    expect(triedReasonsNote(true, false, true)).toBe('根拠は動かす前の前提で数えたもの。')
    expect(triedReasonsNote(true, true, true)).toBe(
      '根拠のうち「推論した全体では」以外の箇条は動かす前の前提で数えたもの。',
    )
    // 集計の頭が「答えが出た」なら, その文字で指す
    const first = '答えが出た 20 日のうち 5 日に傘を持っていく。'
    expect(triedReasonsNote(true, true, false, null, first)).toBe(
      '「答えが出た」以外の箇条は動かす前の前提で数えたもの。試した前提で数え直した数は結論と「前提を変えて試す」に出ている。',
    )
    expect(triedReasonsNote(true, true, true, null, first)).toBe(
      '根拠のうち「答えが出た」以外の箇条は動かす前の前提で数えたもの。',
    )
  })
})

describe('理由のカードの先頭の基準と比べる相手', () => {
  const decided = {
    decision: { type: 'triage', positive: '関係する', miss_cost: 10, false_alarm_cost: 1 },
    summary: { rows: 150, acting: 30, expected_cost: 86.5 },
    sentences: [],
    notes: [],
  } as unknown as DecisionResult
  const actions = { rows: 150, positives: 38, caught: 28, missed: 10, false_alarms: 2 }

  it('書いた基準と比べる相手をそのまま出し, 確認できることとできないことを並べる', () => {
    expect(
      criteriaLines({
        success: '見逃しがキーワードの一致より少なく、読むのは週 30 本以下',
        baseline: 'キーワードの一致。',
        decided,
        actions,
        check: { metric: 'accuracy', baseline_label: '関係しない' },
      }),
    ).toEqual([
      '成功の基準 (問題の設定): 見逃しがキーワードの一致より少なく、読むのは週 30 本以下。',
      'この基準に届いたかは、アプリでは判定していない。この画面の数を見て、自分で確かめる。',
      '比べる相手 (問題の設定): キーワードの一致。',
      'この画面で確認できること (正解と比べた 150 件): 回す 30 件の内訳は、当たりが 28 件、空振りが 2 件。見逃し (「関係する」が正解なのに、回す方に入らなかった件) は 10 件。',
      'この画面は上の比べる相手とは比べていない。比べているのは常に「関係しない」と答える決め方との差。',
    ])
  })

  it('学習・評価と同じ相手の名前を持つ確認は, 比べていないことの文を重ねない', () => {
    const lines = criteriaLines({
      baseline: '前の日と同じ気温。',
      check: {
        metric: 'mae',
        baseline_label: null,
        baseline_name: '常に中央値 (16.6) を返すモデル',
      },
    })
    expect(lines).toEqual(['比べる相手 (問題の設定): 前の日と同じ気温。'])
  })

  it('行動で数えた答え合わせはいつも行動するかしないかとの差と言う', () => {
    const lines = criteriaLines({
      baseline: 'いつも天気予報で決める。',
      check: { metric: 'accuracy', baseline_label: null, acting: false },
      terms: { verb: '傘を持っていく', negative: '傘を持っていかない' },
    })
    expect(lines.at(-1)).toBe(
      'この画面は上の比べる相手とは比べていない。比べているのは常に傘を持っていかない場合との差。',
    )
  })

  it('損が数の答え合わせは accuracy の基準でなく損の小さい方の行動と比べると言う', () => {
    // 見逃しの損 5, 空振りの損 1. 当たり 5, 見逃し 3, 空振り 2, 見送り 30
    // (accuracy の基準はいつも持っていかないが, 損はいつも持っていく方が小さい)
    const lines = criteriaLines({
      baseline: 'いつも天気予報で決める。',
      check: { metric: 'accuracy', baseline_label: null, acting: false },
      loss: { always: 32, never: 40 },
      terms: { verb: '傘を持っていく', negative: '傘を持っていかない' },
    })
    expect(lines.at(-1)).toBe(
      'この画面は上の比べる相手とは比べていない。比べているのは常に傘を持っていく場合との損の差。',
    )
  })

  it('基準も比べる相手も無ければ出さず, 行動の数が無ければ件数だけ', () => {
    expect(criteriaLines({ decided, actions })).toEqual([])
    expect(criteriaLines({ success: '週 30 本以下', decided })).toEqual([
      '成功の基準 (問題の設定): 週 30 本以下。',
      'この基準に届いたかは、アプリでは判定していない。この画面の数を見て、自分で確かめる。',
      'この画面で確認できること: 回すのは 30 件。',
    ])
  })

  it('行動する行が無ければ, 内訳の代わりに 0 件と言い, 見逃しは全て正解が陽性の行', () => {
    const none = { rows: 150, positives: 38, caught: 0, missed: 38, false_alarms: 0 }
    expect(criteriaLines({ success: '週 30 本以下', decided, actions: none })).toContain(
      'この画面で確認できること (正解と比べた 150 件): 回すのは 0 件。見逃し (「関係する」が正解なのに、回す方に入らなかった件) は 38 件。',
    )
  })

  it('問題の言葉があれば, 行動の言い方と数え方を使う', () => {
    expect(
      criteriaLines({
        success: '週 30 本以下',
        decided,
        actions,
        terms: { action: '要旨を読む', unit: '本', verb: '要旨を読む' },
      }),
    ).toContain(
      'この画面で確認できること (正解と比べた 150 本): 要旨を読む 30 本の内訳は、当たりが 28 本、空振りが 2 本。見逃し (「関係する」が正解なのに、要旨を読む方に入らなかった本) は 10 本。',
    )
  })
})

describe('段をつないだ結果で, 理由のカードの先頭に出す基準と比べる数', () => {
  const words = { unit: '日', verb: '傘を持っていく', negative: '傘を持っていかない' }
  const tally = { rows: 40, loss: { actual: 12, always: 8, never: 15 } }

  it('書いた基準をそのまま出し, すぐ下に答え合わせの損をいつも同じ答えの場合と並べる', () => {
    expect(
      chainCriteriaLines({
        success: '損が、いつも傘を持っていく場合より小さい',
        tally,
        words,
      }),
    ).toEqual([
      '成功の基準 (問題の設定): 損が、いつも傘を持っていく場合より小さい。',
      'この基準に届いたかは、アプリでは判定していない。この画面の数を見て、自分で確かめる。',
      '損 (答え合わせできた 40 日): この結論どおりにした場合 12、常に傘を持っていく場合 8、常に傘を持っていかない場合 15。',
    ])
  })

  it('損の単位があれば数に添え, 損が無ければ基準の文だけ, 基準が無ければ何も出さない', () => {
    expect(chainCriteriaLines({ success: '基準', tally, words, lossUnit: '円' })[2]).toBe(
      '損 (答え合わせできた 40 日): この結論どおりにした場合 12 円、常に傘を持っていく場合 8 円、常に傘を持っていかない場合 15 円。',
    )
    expect(chainCriteriaLines({ success: '基準', tally: { rows: 40, loss: null }, words })).toEqual(
      [
        '成功の基準 (問題の設定): 基準。',
        'この基準に届いたかは、アプリでは判定していない。この画面の数を見て、自分で確かめる。',
      ],
    )
    expect(chainCriteriaLines({ success: ' ', tally, words })).toEqual([])
  })
})

// backend の briefs.py の action_count_text と同じ表で確認する (片方だけ直して食い違わないため)
describe('正解の列と比べた行動の数の文を, backend と共通の表で確認する', () => {
  it.each(shared.counts)('$expected', ({ type, positive, total, actions, terms, expected }) => {
    const decided = {
      decision: { type, positive },
      summary: { rows: total, acting: actions.caught + actions.false_alarms },
      sentences: [],
      notes: [],
    } as unknown as DecisionResult
    expect(actionCountText(decided, actions, terms)).toBe(expected)
  })

  it('対象を選ぶか振り分ける意思決定でないか, 数が無ければ出さない', () => {
    const actions = { rows: 10, positives: 3, caught: 2, missed: 1, false_alarms: 0 }
    const quantity = {
      decision: { type: 'quantity' },
      summary: { rows: 10, acting: 2 },
      sentences: [],
      notes: [],
    } as unknown as DecisionResult
    expect(actionCountText(quantity, actions)).toBeNull()
    expect(actionCountText(triage, null)).toBeNull()
    // 効果を確率の差で渡した選ぶ型は, 正解が陽性かで行動の良し悪しが決まらないので数えない
    const uplift = {
      decision: { type: 'select', positive: 'yes', effect: 0.1, effect_kind: 'uplift' },
      summary: { rows: 10, acting: 2 },
      sentences: [],
      notes: [],
    } as unknown as DecisionResult
    expect(actionCountText(uplift, actions)).toBeNull()
  })

  it('陽性のクラスは 1 と 1.0 と "1.0" を同じ「1」にする (backend の label_text と同じ)', () => {
    expect(labelText(1)).toBe('1')
    expect(labelText(1.0)).toBe('1')
    expect(labelText('1.0')).toBe('1')
    expect(labelText('1.5')).toBe('1.5')
    expect(labelText('関係する')).toBe('関係する')
    // 真偽の値は backend の str(True) と同じ
    expect(labelText(true)).toBe('True')
    expect(labelText(false)).toBe('False')
  })
})

// backend の briefs.py の decision_headline と同じ表で確認する (片方だけ直して食い違わないため)
describe('結論の 1 文を, backend と共通の表で確認する', () => {
  it.each(shared.cases)('$expected', ({ type, rows, acting, terms, expected }) => {
    const decided = {
      decision: { type },
      summary: { rows, acting },
      sentences: [],
      notes: [],
    } as unknown as DecisionResult
    expect(conclusionSentence(decided, null, terms)).toBe(`${expected}。`)
  })
})

describe('termsHint', () => {
  const select = {
    decision: { type: 'select', positive: 'yes', budget: 20 },
    summary: { rows: 80, acting: 20, amount: 10000, expected_gain: 27601 },
    sentences: [],
    notes: [],
  } as unknown as DecisionResult

  it('答えていない問いだけを挙げ、結論にどう出るかを言う', () => {
    expect(termsHint(select, null)).toBe(
      '問題の設定で行動の言い方、数え方と損得の値の単位に答えると、結論に何をするかと単位が出ます。',
    )
    expect(termsHint(select, { action: 'に連絡する', unit: '人' })).toBe(
      '問題の設定で損得の値の単位に答えると、結論の数に単位が付きます。',
    )
    expect(termsHint(select, { unit: '人', loss_unit: '円' })).toBe(
      '問題の設定で行動の言い方に答えると、結論に何をするかが出ます。',
    )
  })

  it('全て答えたか、言葉を使わない結論なら出さない', () => {
    expect(termsHint(select, { action: 'に連絡する', unit: '人', loss_unit: '円' })).toBeNull()
    expect(termsHint(null, null)).toBeNull()
    const treat = { ...select, decision: { type: 'treat' } } as unknown as DecisionResult
    expect(termsHint(treat, null)).toBeNull()
  })

  it('量を決める意思決定と、試した振り分けは損得の単位を聞かない', () => {
    const quantity = { ...select, decision: { type: 'quantity' } } as unknown as DecisionResult
    expect(termsHint(quantity, { action: 'を足す', unit: '品' })).toBeNull()
    const triage = {
      ...select,
      decision: { type: 'triage' },
      summary: { rows: 80, acting: 20, expected_cost: 30 },
    } as unknown as DecisionResult
    expect(termsHint(triage, { action: 'を回す', unit: '件' }, true)).toBeNull()
    expect(termsHint(triage, { action: 'を回す', unit: '件' })).toBe(
      '問題の設定で損得の値の単位に答えると、結論の数に単位が付きます。',
    )
  })
})
