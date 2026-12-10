import type { DecisionResult } from '../api/types'
import type { Brief } from '../api/types'
import {
  actionCellText,
  conclusionNote,
  conclusionSentence,
  premiseTiles,
  reasonPoints,
  triedPoints,
} from './conclusion'
import shared from './conclusion-cases.json'

const triage = {
  decision: { type: 'triage', positive: 'yes', miss_cost: 9, false_alarm_cost: 1 },
  summary: { rows: 1200, acting: 30, expected_cost: 2500.5 },
  sentences: [],
  notes: [],
} as unknown as DecisionResult

describe('結論の 1 文と前提', () => {
  it('件数は 3 桁ごとに区切り, 問題の言葉が片方だけなら件で書く', () => {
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

  it('量を決める意思決定は, 量を足す件数を言い, 補足は足す量', () => {
    const quantity = {
      decision: { type: 'quantity', under_cost: 3, over_cost: 1 },
      summary: { rows: 48, acting: 40, amount: 1234.5 },
      sentences: [],
      notes: [],
    } as unknown as DecisionResult
    expect(conclusionSentence(quantity, null)).toBe('48 件のうち 40 件に量を足す。')
    expect(conclusionNote(quantity)).toBe('足す量は合わせて 1,235。')
  })

  it('振り分けの補足は見込みの損で, 上限の無い前提は「上限なし」', () => {
    expect(conclusionNote(triage)).toBe('見込みの損は合わせて 2,501。')
    expect(premiseTiles(triage.decision)).toEqual([
      { key: 'miss_cost', label: '当たりを見逃す損', value: '9' },
      { key: 'false_alarm_cost', label: '外れを回す損', value: '1' },
      { key: 'capacity', label: '回せる件数の上限', value: '上限なし' },
    ])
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
    expect(tiles[2]).toEqual({ key: 'effect', label: '行動での確率の差', value: '0.05' })
    expect(tiles.map((tile) => tile.key)).not.toContain('budget_cost')
  })

  it('意思決定が無ければ, 決めたことの括弧の中身を補足にする', () => {
    const brief = {
      decided: '3 行のうち 1 行を「良い」と判断しました (保留 1 行は正解率に数えません)。',
      verdict: 'unknown',
      reason: '',
      next: '',
    } as const
    expect(conclusionSentence(null, brief)).toBe('3 行のうち 1 行を「良い」と判断しました')
    expect(conclusionNote(null, brief)).toBe('保留 1 行は正解率に数えません。')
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
    // 助詞だけ (後ろが空) は今の言葉
    for (const action of ['に', ' を ', 'で']) {
      expect(conclusionSentence(triage, null, { action, unit: '品' })).toBe(
        '1,200 件のうち 30 件を回す。',
      )
    }
  })
})

describe('行ごとの答えの行動', () => {
  const terms = { action: 'に連絡する', unit: '人', verb: '連絡する', negative: '連絡しない' }

  it('行動の言い方があれば, 選ぶか回すかの値を言い方で書く', () => {
    expect(actionCellText(true, 'triage', terms)).toBe('連絡する')
    expect(actionCellText('False', 'select', terms)).toBe('連絡しない')
    // 否定を作れない言葉は、肯定も含めて値のまま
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
      reason: '当てになります。正解率は 80 % です。',
      next: '確認する。',
      points: ['正解率は 80 %。', '基準は 35 %。'],
    } as unknown as Brief
    const points = reasonPoints(brief)
    expect(points).toEqual(['正解率は 80 %。', '基準は 35 %。'])
    expect(points.join('')).not.toContain('判断')
    // 箇条の無い前の API でも, 決めたことの文は入らない
    const old = reasonPoints({ ...brief, points: undefined })
    expect(old.join('')).not.toContain('判断')
  })

  it('最新の答えの結果は, 全体の集計を足した 4 つの箇条を全て出す (答え合わせの損の比べを落とさないため)', () => {
    const points = [
      '推論した全体では、14 日のうち 4 日に傘を持っていく。',
      '答え合わせできた日が 11 日と少ないので、まだ判断できない。',
      '答え合わせできた 11 日のうち、当たり 9 日、見逃し 2 日、空振り 0 日。',
      '見逃しと空振りの損は 10。いつも傘を持っていく場合は 8、傘を持っていかない場合は 15。',
    ]
    const brief = {
      decided: '2026-12-12 は傘を持っていく。',
      verdict: 'unknown',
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
})

// backend の briefs.py の decision_headline と同じ表で確かめる (片方だけ直して食い違わないため)
describe('結論の 1 文を backend と同じ表で確かめる', () => {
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
