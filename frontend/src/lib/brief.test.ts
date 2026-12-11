import { describe, expect, it } from 'vitest'

import { cautionText, splitReason, worstVerdict } from './brief'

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

describe('cautionText', () => {
  it('「確認できない」の結果は、理由の文から判定の言葉を除いた続きを返す', () => {
    expect(
      cautionText({
        verdict: 'unknown',
        reason: '確認できない。ただし、答え合わせできた日が 16 日と少ないので、まだ判断できない。',
      }),
    ).toBe('ただし、答え合わせできた日が 16 日と少ないので、まだ判断できない。')
  })

  it('「確認できない」でない結果と、続きの無い理由と、要約の無い結果は null', () => {
    expect(cautionText({ verdict: 'reliable', reason: '当てになる。よく当たる。' })).toBeNull()
    expect(
      cautionText({ verdict: 'unreliable', reason: '当てにならない。外れが多い。' }),
    ).toBeNull()
    expect(cautionText({ verdict: 'unknown', reason: '確認できない。' })).toBeNull()
    expect(cautionText(null)).toBeNull()
  })
})
