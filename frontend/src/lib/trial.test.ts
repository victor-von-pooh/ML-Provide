import { describe, expect, it } from 'vitest'

import { isMoved, niceStep, trialDecision, trialFields } from './trial'

describe('niceStep', () => {
  it('範囲の 100 分の 1 を 1, 2, 5 のべきに丸める', () => {
    expect(niceStep(100)).toBe(1)
    expect(niceStep(150)).toBe(2)
    expect(niceStep(400)).toBe(5)
    expect(niceStep(900)).toBe(10)
    expect(niceStep(3)).toBe(0.05)
    expect(niceStep(0)).toBe(1)
  })
})

describe('trialFields', () => {
  it('選ぶ型は数の項目だけを範囲つきで出す', () => {
    const fields = trialFields(
      { type: 'select', value: 300, cost: 'cost_col', effect: 0.3, budget: 20 },
      12,
    )
    expect(fields.map((field) => field.key)).toEqual(['value', 'effect', 'budget'])
    const [value, effect, budget] = fields
    expect([value?.min, value?.max, value?.step]).toEqual([0, 900, 10])
    // 防げる割合は % で書く
    expect([effect?.min, effect?.max, effect?.scale, effect?.unit]).toEqual([0, 1, 100, '%'])
    // 件数は今の値が行の数より大きければ今の値まで
    expect([budget?.min, budget?.max, budget?.step]).toEqual([0, 20, 1])
  })

  it('確率の差は -1 から 1 で倍率を掛けない', () => {
    const [effect] = trialFields({ type: 'select', effect: 0.1, effect_kind: 'uplift' }, 10)
    expect([effect?.min, effect?.max, effect?.scale]).toEqual([-1, 1, 1])
  })

  it('値が 0 の損は 100 までにする. 振り分ける型と量を決める型も出す', () => {
    expect(trialFields({ type: 'quantity', under_cost: 0, over_cost: 2 }, 5)[0]?.max).toBe(100)
    const triage = trialFields(
      { type: 'triage', miss_cost: 9, false_alarm_cost: 1, capacity: 4 },
      8,
    )
    expect(triage.map((field) => field.key)).toEqual(['miss_cost', 'false_alarm_cost', 'capacity'])
    expect(triage[2]?.max).toBe(8)
  })

  it('問題の言葉があれば、前提のタイルと同じ課題の言葉の名前と数え方にする', () => {
    const decision = { type: 'triage' as const, miss_cost: 9, false_alarm_cost: 1, capacity: 4 }
    const named = trialFields(decision, 8, { action: 'を読む', unit: '本', loss_unit: '分' })
    expect(named.map((field) => field.label)).toEqual([
      '見逃し 1 本の損',
      '空振り 1 本の損',
      '読む本数の上限',
    ])
    expect(named[2]?.unit).toBe(' 本')
    // 言葉が無ければ元の名前
    expect(trialFields(decision, 8).map((field) => field.label)).toEqual([
      '当たりを見逃す損',
      '外れを回す損',
      '回せる件数の上限',
    ])
    // 行動の言い方だけで数え方が無ければ, 結論の 1 文と同じく元の名前と数え方のまま
    const unitless = trialFields(decision, 8, { action: 'を読む', unit: null })
    expect(unitless.map((field) => field.label)).toEqual([
      '当たりを見逃す損',
      '外れを回す損',
      '回せる件数の上限',
    ])
    expect(unitless[2]?.unit).toBe(trialFields(decision, 8)[2]?.unit)
    const select = trialFields({ type: 'select', value: 10, cost: 2, budget: 3 }, 8, {
      action: 'に連絡する',
      unit: '人',
    })
    expect(select.map((field) => field.label)).toEqual([
      '当たり 1 人の価値',
      '1 人あたりの費用',
      '連絡する人数の上限',
    ])
  })

  it('名前は前提のタイルと同じく ML-Quest の表から引き, 効果は渡し方の名前にする', () => {
    const quantity = trialFields({ type: 'quantity', under_cost: 3, over_cost: 1 }, 5)
    expect(quantity.map((field) => field.label)).toEqual([
      '1 単位足りないときの損',
      '1 単位余ったときの損',
    ])
    const select = trialFields({ type: 'select', value: 10, cost: 2, effect: 0.2 }, 8)
    expect(select.map((field) => field.label)).toEqual([
      '当たり 1 件の価値',
      '行動 1 件の費用',
      '防げる割合',
    ])
    const uplift = trialFields({ type: 'select', effect_kind: 'uplift', effect: -0.1 }, 8)
    expect(uplift.map((field) => field.label)).toEqual(['確率の差'])
  })

  it('動かせる項目が無ければ空', () => {
    expect(trialFields({ type: 'quantity', under_cost: 'a', over_cost: 'b' }, 5)).toEqual([])
  })
})

describe('trialDecision と isMoved', () => {
  it('動かした値を重ね, 違いがあるときだけ動いたとみなす', () => {
    const decision = { type: 'select' as const, value: 300, cost: 10 }
    const fields = trialFields(decision, 10)
    expect(trialDecision(decision, { cost: 20 })).toEqual({ ...decision, cost: 20 })
    expect(isMoved(fields, { value: 300, cost: 10 })).toBe(false)
    expect(isMoved(fields, { value: 300, cost: 20 })).toBe(true)
  })
})
