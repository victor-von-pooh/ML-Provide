import { render } from '@testing-library/react'
import { expect, test } from 'vitest'

import { ArrayPanel } from './array-view'
import type { ArrayViewData } from './array-view-utils'
import { colorize, rangeLabels, viewTone } from './array-view-utils'

const TURN = { min: -Math.PI, max: Math.PI }

/** 位相 1 つの色 ([r, g, b]) */
function phaseColor(value: number, dark: boolean): number[] {
  return [...colorize([[value]], TURN, 'phase', dark)].slice(0, 3)
}

test.each([
  ['ライト', false],
  ['ダーク', true],
])('位相の色は一周し, -π と π が同じ色になる (%s)', (_name, dark) => {
  expect(phaseColor(-Math.PI, dark)).toEqual(phaseColor(Math.PI, dark))

  // 一周を 60 に分けて順に見ても, 境目を含めて急に変わる所は無い
  const colors = Array.from({ length: 61 }, (_, at) =>
    phaseColor(-Math.PI + (2 * Math.PI * at) / 60, dark),
  )
  colors.slice(1).forEach((color, at) => {
    const gap = Math.max(...color.map((part, side) => Math.abs(part - colors[at]![side]!)))
    expect(gap).toBeGreaterThan(0)
    expect(gap).toBeLessThan(40)
  })

  // 4 分の 1 周の進みと遅れは, 青と赤で分ける
  const [lateRed, , lateBlue] = phaseColor(-Math.PI / 2, dark)
  const [earlyRed, , earlyBlue] = phaseColor(Math.PI / 2, dark)
  expect(lateBlue).toBeGreaterThan(lateRed!)
  expect(earlyRed).toBeGreaterThan(earlyBlue!)
})

test('位相の切り口は, 呼ぶ側の指定に関わらず位相の色と目盛りにする', () => {
  const view = { part: 'phase' } as ArrayViewData
  expect(viewTone(view)).toBe('phase')
  expect(viewTone(view, 'diff')).toBe('phase')
  expect(viewTone({ part: 'magnitude' } as ArrayViewData)).toBe('values')
  expect(rangeLabels(TURN, 'phase')).toEqual({ min: '-π', max: 'π' })
  expect(rangeLabels({ min: 0, max: 2 }, 'values')).toEqual({ min: '0', max: '2' })
})

test('位相の線は, -π と π の境目をまたぐ所だけで切り, 1 つだけの点も描く', () => {
  const view: ArrayViewData = {
    form: 'array',
    shape: [1, 7],
    channels: ['x の大きさ', 'x の位相'],
    view: 'line',
    slice: null,
    values: [1, 2, 3, -3, 3, 1.5, -1.5],
    min: -Math.PI,
    max: Math.PI,
    reduced: false,
    part: 'phase',
  }
  /** 描いた線の区間ごとの, 点の数 */
  const pieces = (data: ArrayViewData) => {
    const { container, unmount } = render(<ArrayPanel title="入力" data={data} channel={1} />)
    const line = container.querySelector('path[stroke-linejoin="round"]')?.getAttribute('d') ?? ''
    unmount()
    return line
      .split('M')
      .slice(1)
      .map((piece) => piece.split('L').length)
  }
  // 3 から -3, -3 から 3 は境目をまたぐ. 1.5 から -1.5 は 0 を通るのでつなぐ
  expect(pieces(view)).toEqual([3, 1, 3])
  expect(pieces({ ...view, part: 'magnitude' })).toEqual([7])
})
