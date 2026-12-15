import type { AheadTally, DecisionResult, Result } from '../api/types'
import {
  aheadWords,
  checkText,
  laterText,
  missingText,
  othersText,
  outcomeCounts,
  percentApart,
  triageRuleText,
  triageThreshold,
} from './ahead'

const tally: AheadTally = {
  rows: 7,
  pending: 3,
  missing: 1,
  outcomes: null,
  loss: null,
}

const rule = { horizon: 3, part: null, time: 'date', freq: '1D', target: 'temp_mean', others: [] }

describe('答え合わせの文', () => {
  it('問題の言葉が無ければ「回す」「回さない」「件」で書き、行動しないで当たった数も並べる', () => {
    const words = aheadWords({ problem_terms: null })
    expect(words).toEqual({ verb: '回す', negative: '回さない', unit: '件' })
    const counts = outcomeCounts(
      { ...tally, outcomes: { hit: 1, miss: 2, false_alarm: 0, pass: 4 } },
      words,
    )
    expect(counts.map((item) => `${item.label} ${item.count}`)).toEqual([
      '「回す」で当たり 1',
      '「回さない」で当たり 4',
      '見逃し 2',
      '空振り 0',
      'まだ分からない 3',
    ])
    expect(counts[3]?.meaning).toBe('回す必要が無かったのに、回すと答えた件')
  })

  it('4 つに分けられないときは、どの列を何日後と比べたかと、accuracy か MAE を書く', () => {
    const accuracy = {
      ahead: { ...rule, target: 'umbrella' },
      check: { metric: 'accuracy', value: 5 / 7, baseline: 0.5, baseline_label: '0', rows: 7 },
    } as unknown as Result
    expect(checkText(accuracy, tally)).toBe(
      'umbrella を 3 日後の実際の値と比べた 7 件のうち、5 件が当たりでした (71.4%)。',
    )
    const amount = {
      ahead: { ...rule, others: ['humidity', 'pressure'] },
      check: { metric: 'mae', value: 1.4295, baseline: 2, baseline_label: null, rows: 7 },
    } as unknown as Result
    expect(checkText(amount, tally)).toBe(
      'temp_mean を 3 日後の実際の値と比べた 7 件で、MAE は 1.43 でした。',
    )
    expect(othersText(amount.ahead)).toBe('humidity、pressure は実際の値と比べていません。')
    expect(checkText({ ...amount, check: null }, { ...tally, rows: 0 })).toBe(
      'temp_mean を 3 日後の実際の値と比べられる行は、まだありません。',
    )
    expect(missingText(tally, '件')).toBe(
      '答えの日の行が表に無いか、実際の値が空の 1 件は数えていません。',
    )
    expect(laterText(2, '1H')).toBe('2 時間後')
    expect(laterText(2, '3D')).toBe('2 期先')
  })

  it('しきい値と確率が同じ文字にならない桁で書き、件数の上限があれば、しきい値を出さない', () => {
    expect(percentApart(0.1666, 1 / 6)).toBe('16.66%')
    expect(percentApart(1 / 6, 0.1666)).toBe('16.67%')
    expect(percentApart(0.175, 1 / 6)).toBe('17.5%')
    const decision = {
      decision: { type: 'triage', positive: '1', miss_cost: 5, false_alarm_cost: 1, capacity: 2 },
      summary: { rows: 4, acting: 2, threshold_min: 0.2, threshold_max: 0.2 },
      sentences: [],
      notes: [],
    } as unknown as DecisionResult
    const threshold = {
      type: 'triage',
      measure: 'probability',
      value: 1 / 6,
      inclusive: true,
      name: '回す確率のしきい値',
    } as const
    expect(triageRuleText(decision, threshold, aheadWords({ problem_terms: null }), 0.3)).toBe(
      '見逃しの損と空振りの損から、行ごとに決めた。',
    )
    // 上限が無ければ, backend が返した境目を出す (画面で式を持たない)
    const open = { ...decision, decision: { ...decision.decision, capacity: null } }
    expect(triageThreshold(open, threshold)).toBe(1 / 6)
    expect(triageThreshold(open, null)).toBeNull()
    expect(triageRuleText(open, threshold, aheadWords({ problem_terms: null }), 0.3)).toContain(
      '確率が 16.7% 以上なら回すと決めた。',
    )
  })
})
