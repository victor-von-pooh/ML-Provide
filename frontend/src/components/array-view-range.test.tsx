import { render, screen, within } from '@testing-library/react'
import { expect, test } from 'vitest'

import { ArrayCompare } from './array-view'
import type { ArrayViewData } from './array-view-utils'

/** 1 行の値の切り口 */
function line(values: number[]): ArrayViewData {
  return {
    form: 'array',
    shape: [1, values.length],
    channels: ['x'],
    view: 'line',
    slice: null,
    values,
    min: Math.min(...values),
    max: Math.max(...values),
    reduced: false,
  }
}

test('並べた図は目盛りの範囲をそろえ, 説明には図ごとの値の範囲を書く', () => {
  const panels = [
    { key: 'truth', title: '正解', data: line([-3, 0, 4]), channel: 0, group: 'y' },
    { key: 'guess', title: '予測', data: line([2, 2, 2]), channel: 0, group: 'y' },
  ]
  render(<ArrayCompare label="比べる" panels={panels} />)
  const figure = (name: string) => within(screen.getByRole('figure', { name }))

  for (const name of ['正解', '予測']) {
    expect(figure(name).getByText('4')).toBeInTheDocument()
    expect(figure(name).getByText('-3')).toBeInTheDocument()
  }
  expect(figure('正解').getByText('値の範囲 -3 から 4')).toBeInTheDocument()
  expect(figure('正解').queryByText('全ての値が同じです。')).not.toBeInTheDocument()
  expect(figure('予測').getByText('値の範囲 2 から 2')).toBeInTheDocument()
  expect(figure('予測').getByText('全ての値が同じです。')).toBeInTheDocument()
})
