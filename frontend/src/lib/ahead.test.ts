import type { AheadTally, DecisionResult, Result } from '../api/types'
import { aheadWords, checkText, leftText, outcomeCounts, triageRuleText } from './ahead'

const tally: AheadTally = {
  rows: 7,
  pending: 3,
  missing: 1,
  outcomes: null,
  loss: null,
}

describe('答え合わせの文', () => {
  it('問題の言葉が無ければ「回す」「回さない」「件」で書く', () => {
    const words = aheadWords({ problem_terms: null })
    expect(words).toEqual({ verb: '回す', negative: '回さない', unit: '件' })
    const counts = outcomeCounts(
      { ...tally, outcomes: { hit: 1, miss: 2, false_alarm: 0, pass: 4 } },
      words,
    )
    expect(counts.map((item) => item.label)).toEqual([
      '当たり',
      '見逃し',
      '空振り',
      'まだ分からない',
    ])
    expect(counts[2]?.meaning).toBe('回す必要が無かったのに、回すと答えた件')
  })

  it('4 つに分けられないときは、比べた数と正解率かずれの平均を書く', () => {
    const accuracy = {
      ahead: { horizon: 3, part: null, time: 'date' },
      check: { metric: 'accuracy', value: 5 / 7, baseline: 0.5, baseline_label: '0', rows: 7 },
    } as unknown as Result
    expect(checkText(accuracy, tally)).toBe(
      '3 期先の行の正解と比べた 7 件のうち、5 件が当たり (71.4%)。',
    )
    const amount = {
      ahead: { horizon: 3, part: null, time: 'date' },
      check: { metric: 'mae', value: 1.25, baseline: 2, baseline_label: null, rows: 7 },
    } as unknown as Result
    expect(checkText(amount, tally)).toBe('3 期先の行の正解と比べた 7 件で、ずれの平均は 1.25。')
    expect(checkText({ ...amount, check: null }, { ...tally, rows: 0 })).toBe(
      '3 期先の行の正解と比べられる行は、まだありません。',
    )
    expect(leftText(tally, '件')).toBe(
      'まだ分からない 3 件と、答えの日付の行か実際の値が無い 1 件は数えていない。',
    )
  })

  it('件数の上限があれば、しきい値を出さない', () => {
    const decision = {
      decision: { type: 'triage', positive: '1', miss_cost: 5, false_alarm_cost: 1, capacity: 2 },
      summary: { rows: 4, acting: 2, threshold_min: 0.2, threshold_max: 0.2 },
      sentences: [],
      notes: [],
    } as unknown as DecisionResult
    expect(triageRuleText(decision, aheadWords({ problem_terms: null }))).toBe(
      '見逃しの損と空振りの損から、行ごとに決めた。',
    )
  })
})
