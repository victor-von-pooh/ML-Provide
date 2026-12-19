import { describe, expect, it } from 'vitest'

import {
  cautionText,
  cutSentences,
  distinctPoints,
  shortCaution,
  splitReason,
  splitSentences,
  worstVerdict,
} from './brief'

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
  const long =
    '差がはっきりしない。答え合わせできた 16 日で損を数えると、この答えは 15、いつも傘を持っていく場合は 12 で、答えの方が損が大きい。ただし、答え合わせできた日が 16 日と少ないので、まだ判断できません。'

  it('箇条に「…まだ判断できません。」があれば、その箇条を返す', () => {
    expect(
      cautionText({
        verdict: 'unknown',
        level: 'unclear',
        reason: long,
        points: [
          '推論した全体では、19 日のうち 1 日に傘を持っていく。',
          '答え合わせできた日が 16 日と少ないので、まだ判断できません。',
          '見逃しと空振りの損は 15。',
        ],
      }),
    ).toBe('答え合わせできた日が 16 日と少ないので、まだ判断できません。')
  })

  it('箇条が無ければ、長い理由の文から「ただし、」の後ろの理由だけを切り出し、「ただし、」を外す', () => {
    expect(cautionText({ verdict: 'unknown', level: 'unclear', reason: long })).toBe(
      '答え合わせできた日が 16 日と少ないので、まだ判断できません。',
    )
  })

  it('理由の文が「ただし、」で始まっても外す', () => {
    expect(
      cautionText({
        verdict: 'unknown',
        level: 'unclear',
        reason: '差がはっきりしない。ただし、基準と差が無いので、まだ判断できません。',
        points: [],
      }),
    ).toBe('基準と差が無いので、まだ判断できません。')
  })

  it('「ただし、」も合う箇条も無ければ、理由の文から判定の言葉を除いた続きを返す', () => {
    expect(
      cautionText({
        verdict: 'unknown',
        level: 'unclear',
        reason: '差がはっきりしない。渡した表に正解の列がありません。',
        points: ['渡した表に正解の列がありません。'],
      }),
    ).toBe('渡した表に正解の列がありません。')
  })

  it('灰の理由の文は頭の言葉を持たないので、全文を返す', () => {
    expect(
      cautionText({
        verdict: 'unknown',
        level: 'unknown',
        reason: '渡した表に正解の列がありません。',
        points: [],
      }),
    ).toBe('渡した表に正解の列がありません。')
  })

  it('黄と灰でない結果と、続きの無い理由と、要約の無い結果は null', () => {
    expect(cautionText({ verdict: 'reliable', reason: '当てになる。よく当たる。' })).toBeNull()
    expect(
      cautionText({ verdict: 'unreliable', reason: '当てにならない。外れが多い。' }),
    ).toBeNull()
    expect(
      cautionText({ verdict: 'unknown', level: 'unclear', reason: '差がはっきりしない。' }),
    ).toBeNull()
    expect(cautionText(null)).toBeNull()
  })
})

// 会員の解約の結果の箇条 (学習の評価が黄で「差がはっきりしない」にそろえた要約)
const named = '問題の設定で答えた比べる相手「問い合わせが多い会員に連絡する」とは比べていません。'
const training = `学習のときの評価 (学習に使っていない行): テスト用の 12 行で、accuracy は 91.7% (11/12) でした。同じ 12 行で、常に「no」を返すモデルは 75.0% です。${named}その相手とも比べるには、「今のやり方をデータでどう書きますか」に答えて学習し直してください。`
const untested = `${named}その相手とも比べるには、学習・評価の段階で「今のやり方をデータでどう書きますか」に答えて学習し直し、推論パッケージを作り直してください。`

describe('splitSentences', () => {
  it('「。」ごとに分け、かぎ括弧の中の「。」では分けない', () => {
    expect(splitSentences('「a。b」を選ぶ。次の文。残り')).toEqual([
      '「a。b」を選ぶ。',
      '次の文。',
      '残り',
    ])
  })
})

describe('distinctPoints', () => {
  it('別の箇条の頭の文が途中にあれば、そこから後ろを除く', () => {
    expect(distinctPoints([training, '同じ 12 件で測った。', untested])).toEqual([
      '学習のときの評価 (学習に使っていない行): テスト用の 12 行で、accuracy は 91.7% (11/12) でした。同じ 12 行で、常に「no」を返すモデルは 75.0% です。',
      '同じ 12 件で測った。',
      untested,
    ])
  })

  it('頭の文だけ同じで、続きが別の箇条に無ければ切らない', () => {
    const other = `${named}比べるには、問題の設定の相手を学習・評価の段階で選んでください。`
    const points = [`前の文。${named}この結果は、別の相手とは比べています。`, other]
    expect(distinctPoints(points)).toEqual([
      `前の文。${named}この結果は、別の相手とは比べています。`,
      // 頭の文は前の箇条に出したので外す. 続きは違う文なので残す
      '比べるには、問題の設定の相手を学習・評価の段階で選んでください。',
    ])
  })

  it('数が違う文は、頭の句が同じでも削らない', () => {
    const lead = '同じ 12 行で、常に「no」を返すモデルは 75.0% です。'
    const points = [
      `前の文。${named}${lead}`,
      `${named}同じ 12 行で、常に「yes」を返すモデルは 40% です。`,
    ]
    const found = distinctPoints(points)
    expect(found.join('')).toContain(lead)
    expect(found.join('')).toContain('同じ 12 行で、常に「yes」を返すモデルは 40% です。')
  })

  it('頭の句が短い接続の語だけ同じ文は、同じ事柄と見なさない', () => {
    const points = [`前の文。${named}ただし、数は少ない。`, `${named}ただし、相手は 1 つ。`]
    expect(distinctPoints(points)[0]).toBe(`前の文。${named}ただし、数は少ない。`)
  })

  it('前の箇条か箇条の外に出した文と同じ文を除き、空になった箇条は外す', () => {
    expect(distinctPoints(['a。b。', 'c。b。', 'd。'], ['d。'])).toEqual(['a。b。', 'c。'])
  })

  it('重なりが無ければ、元の箇条のまま返す', () => {
    const points = ['a。 b。', 'c。']
    expect(distinctPoints(points)).toEqual(points)
  })
})

describe('shortCaution', () => {
  it('続きの文が全て箇条にあれば、頭の 1 文だけにする', () => {
    const caution = `学習の評価で常に同じ値を返すモデルと差があるとは言えません。テスト用の 12 行で、accuracy は 91.7% (11/12) でした。${named}`
    expect(shortCaution(caution, [training, untested])).toEqual({
      text: '学習の評価で常に同じ値を返すモデルと差があるとは言えません。',
      short: true,
    })
  })

  it('重なりを除いた後の箇条と、distinctPoints が切った文で見る', () => {
    const caution = `学習の評価で差があるとは言えません。${named}その相手とも比べるには、「今のやり方をデータでどう書きますか」に答えて学習し直してください。`
    const points = [training, untested]
    // 切った続きの文は別の箇条が言うので、言われていると見なす
    expect(shortCaution(caution, distinctPoints(points), cutSentences(points))?.short).toBe(true)
    // 切った文を渡さなければ、画面の箇条に無い文があるので削らない
    expect(shortCaution(caution, distinctPoints(points))?.short).toBe(false)
  })

  it('頭の句だけ同じで数が違う文は、言われていると見なさず削らない', () => {
    const caution = '差があるとは言えません。同じ 12 行で、常に「no」を返すモデルは 75.0% です。'
    const points = ['同じ 12 行で、常に「yes」を返すモデルは 40% です。']
    expect(shortCaution(caution, points, cutSentences(points))).toEqual({
      text: caution,
      short: false,
    })
  })

  it('箇条に無い文があるか、1 文だけなら、削らない', () => {
    expect(shortCaution('a。b。', ['a。'])).toEqual({ text: 'a。b。', short: false })
    expect(shortCaution('a。', ['a。'])).toEqual({ text: 'a。', short: false })
    expect(shortCaution(null, [])).toBeNull()
  })
})
