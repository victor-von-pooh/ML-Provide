import type { BacktestGuard } from '../api/types'
import { guardAmount, guardLine, guardValue, guardVerdict } from './guard'

const base: BacktestGuard = {
  name: '欠品の率',
  unit: null,
  counted: 'shortage_rate',
  description: '足りなかった行の割合',
  value: 0.1234,
  line: 0.1,
  better: 'lower',
  kept: false,
  note: null,
}

describe('ガードレール指標の出し方', () => {
  it('割合は値も線も % で出す', () => {
    expect(guardAmount(base, base.value)).toBe('12.3 %')
    expect(guardLine(base)).toBe('10 % 以下')
    expect(guardVerdict(base)).toBe('未達')
  })

  it('割合でない量は単位を添え、大きな値は整数にする', () => {
    const guard = { ...base, counted: 'shortage', unit: '個', value: 12345.6, line: 20000 }
    expect(guardAmount(guard, guard.value)).toBe('12,346 個')
    expect(guardLine({ ...guard, better: 'higher' })).toBe('20,000 個 以上')
  })

  it('期間あたりの線は、全体で数えた値に単位を付けず、判定しない', () => {
    const guard = {
      ...base,
      counted: 'false_alarms',
      unit: '件 (1 日あたり)',
      value: 0,
      line: 1,
      kept: null,
      per_period: true,
    }
    expect(guardValue(guard)).toBe('0 (渡したデータの全体)')
    expect(guardLine(guard)).toBe('1 件 (1 日あたり) 以下')
    expect(guardVerdict(guard)).toBe('判定しない (しきい値は期間あたりのため)')
  })

  it('線が無いか数えなければそう書く', () => {
    expect(guardLine({ ...base, line: null })).toBe('-')
    expect(guardVerdict({ ...base, line: null, kept: null })).toBe('判定不可 (しきい値が無いため)')
    const uncounted = { ...base, counted: null, value: null, kept: null, note: '課題の場で数える' }
    expect(guardAmount(uncounted, uncounted.value)).toBe('-')
    expect(guardVerdict(uncounted)).toBe('対象外')
  })
})
