import { describe, expect, it } from 'vitest'

import { splitReason, worstVerdict } from './brief'

describe('worstVerdict', () => {
  it('この結果の赤は、学習の評価の黄と赤より先に選ぶ', () => {
    expect(worstVerdict({ verdict: 'unreliable' }, { level: 'unclear' })).toEqual({
      source: 'result',
      bad: true,
    })
    expect(worstVerdict({ verdict: 'unreliable' }, { level: 'bad' })).toEqual({
      source: 'result',
      bad: true,
    })
  })

  it('この結果が赤でなければ、学習の評価の赤か黄を選ぶ', () => {
    expect(worstVerdict({ verdict: 'unknown' }, { level: 'bad' })).toEqual({
      source: 'training',
      bad: true,
    })
    expect(worstVerdict({ verdict: 'reliable' }, { level: 'unclear' })).toEqual({
      source: 'training',
      bad: false,
    })
    expect(worstVerdict(null, { level: 'unclear' })).toEqual({ source: 'training', bad: false })
  })

  it('黄より良ければ選ばない (灰は比べない)', () => {
    expect(worstVerdict({ verdict: 'reliable' }, { level: 'good' })).toBeNull()
    expect(worstVerdict({ verdict: 'unknown' }, { level: 'unknown' })).toBeNull()
    expect(worstVerdict(null, null)).toBeNull()
  })
})

describe('splitReason', () => {
  it('新しい言葉でも古い「です・ます」の言葉でも, 判定の言葉と続きに分ける', () => {
    expect(splitReason({ verdict: 'reliable', reason: '当てになる。理由' })).toEqual([
      '当てになる',
      '。理由',
    ])
    expect(splitReason({ verdict: 'unreliable', reason: '当てになりません. 理由' })).toEqual([
      '当てにならない',
      '. 理由',
    ])
  })
})
