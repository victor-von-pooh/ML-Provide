import { afterEach } from 'vitest'

import names from '../test/names.json'
import {
  baselineText,
  DECISION_TYPES,
  fromDecisionForm,
  toDecisionForm,
  visibleFields,
} from './decision'
import { setNames } from './labels'

describe('意思決定の編集', () => {
  afterEach(() => {
    setNames(names)
  })

  it('欄と選択肢の名前は, モジュールを読んだ後に置いた名前の表から引く (起動の後に /api/names を読むため)', () => {
    setNames({})
    const triage = DECISION_TYPES.triage.fields
    expect(triage[0]?.label).toBe('miss_cost')
    setNames(names)
    expect(triage[0]?.label).toBe('当たりを見逃す損')
    expect(triage[1]?.label).toBe('外れを回す損 (空振り)')
    const goal = DECISION_TYPES.select.fields.find((field) => field.key === 'effect_goal')
    expect(goal?.choices?.[0]?.label).toBe('当たりを減らす (解約など)')
  })

  it('欄の無い型 (効果の推論パッケージの配る判断) は意思決定しない欄として読む', () => {
    const treat = { type: 'treat', budget: 8 } as unknown as Parameters<typeof toDecisionForm>[0]
    const form = toDecisionForm(treat)
    expect(form).toEqual({ type: '', positive: '', values: {} })
    expect(visibleFields(form)).toEqual([])
    expect(fromDecisionForm(form, []).decision).toBeNull()
  })

  it('欄のある型の読み方は変わらない', () => {
    expect(toDecisionForm({ type: 'triage', capacity: 3 })).toMatchObject({
      type: 'triage',
      values: { capacity: '3' },
    })
    expect(toDecisionForm({ type: 'quantity', under_cost: 3, over_cost: 1 })).toMatchObject({
      type: 'quantity',
      values: { under_cost: '3', over_cost: '1' },
    })
  })

  it('数と列の名前を分けて渡す', () => {
    const form = {
      type: 'quantity' as const,
      positive: '',
      values: { under_cost: '3', over_cost: '1', stock: '在庫' },
    }
    expect(fromDecisionForm(form, [])).toEqual({
      decision: { type: 'quantity', under_cost: 3, over_cost: 1, stock: '在庫' },
      problems: [],
    })
  })

  it('省けない欄、当たりのクラス、数だけの欄を確認する', () => {
    const form = { type: 'select' as const, positive: '', values: { value: '100', budget: 'x' } }
    const { problems } = fromDecisionForm(form, ['いる', 'いない'])
    expect(problems).toContain('当たりのクラスを選ぶ。')
    expect(problems.some((p) => p.includes('費用'))).toBe(true)
    expect(problems.some((p) => p.includes('数で書く'))).toBe(true)
  })

  it('問題の設定の今のやり方の決まりは、列を書かなければそのまま渡す', () => {
    const rule = { type: 'lag' as const, periods: 7, time: 'date', by: ['shop'] }
    const decision = { type: 'quantity' as const, under_cost: 3, over_cost: 1, current: rule }
    const form = toDecisionForm(decision)
    expect(form.values.current).toBeUndefined()
    expect(baselineText(form.baseline!)).toBe('7 期前の値と同じ量')
    expect(fromDecisionForm(form, []).decision).toEqual(decision)
    // 列を書けば列, 使わないなら外す, 型を変えれば渡さない
    const typed = { ...form, values: { ...form.values, current: 'now' } }
    expect(fromDecisionForm(typed, []).decision?.current).toBe('now')
    expect(fromDecisionForm({ ...form, baseline: null }, []).decision?.current).toBeUndefined()
    const triage = { ...form, type: 'triage' as const, positive: 'a', values: {} }
    expect(fromDecisionForm(triage, ['a', 'b']).decision?.current).toBeUndefined()
    // 量でない型の列の決まりは列の名前の欄に入る
    const flagged = toDecisionForm({
      type: 'triage',
      positive: 'a',
      current: { type: 'column', column: 'done' },
    })
    expect(flagged.values.current).toBe('done')
    expect(flagged.baseline).toBeNull()
  })

  it('行き来できる', () => {
    const decision = { type: 'triage' as const, positive: 'yes', miss_cost: 9, false_alarm_cost: 1 }
    expect(fromDecisionForm(toDecisionForm(decision), ['no', 'yes']).decision).toEqual(decision)
  })

  it('全角の数字とカンマをそろえ、範囲と整数を確認する', () => {
    const form = {
      type: 'select' as const,
      positive: 'いる',
      values: { value: '１２,０００', cost: '3000', effect: '1.5', budget: '2.5' },
    }
    const { decision, problems } = fromDecisionForm(form, ['いる', 'いない'])
    expect(decision?.value).toBe(12000)
    expect(problems.some((p) => p.includes('0 から 1'))).toBe(true)
    expect(problems.some((p) => p.includes('整数'))).toBe(true)
  })

  it('効果を確率の差で渡すときは向きを求め、負の差も通す', () => {
    const base = { value: '1000', cost: '50', effect: '-0.2', effect_kind: 'uplift' }
    const form = { type: 'select' as const, positive: 'いる', values: base }
    const { problems } = fromDecisionForm(form, ['いる', 'いない'])
    expect(problems).toEqual(['「効果の向き (減らすなら差が負、増やすなら正が得)」を書く。'])
    const done = fromDecisionForm({ ...form, values: { ...base, effect_goal: 'reduce' } }, [
      'いる',
      'いない',
    ])
    expect(done).toEqual({
      decision: {
        type: 'select',
        positive: 'いる',
        value: 1000,
        cost: 50,
        effect: -0.2,
        effect_kind: 'uplift',
        effect_goal: 'reduce',
      },
      problems: [],
    })
    expect(visibleFields(form).some((f) => f.key === 'effect_goal')).toBe(true)
  })

  it('防げる割合では向きを渡さず、負の効果はエラー', () => {
    const values = { value: '1000', cost: '50', effect: '-0.2', effect_goal: 'reduce' }
    const form = { type: 'select' as const, positive: 'いる', values }
    const { decision, problems } = fromDecisionForm(form, ['いる', 'いない'])
    expect(decision?.effect_goal).toBeUndefined()
    expect(problems.some((p) => p.includes('0 以上'))).toBe(true)
    expect(visibleFields(form).some((f) => f.key === 'effect_goal')).toBe(false)
  })

  it('選ばなければ意思決定しない', () => {
    expect(fromDecisionForm(toDecisionForm(null), [])).toEqual({ decision: null, problems: [] })
  })
})
