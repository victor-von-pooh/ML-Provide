import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { EMPTY_OUTPUT } from '../../lib/bundleForm'
import { setNames } from '../../lib/labels'
import names from '../../test/names.json'
import { AutoDetails, OutputFields } from './CreateBundleFields'

/** 欄の details 要素 */
function details(): HTMLDetailsElement {
  return screen.getByText('入力の欄').closest('details') as HTMLDetailsElement
}

/** 開き閉じをユーザーが切り替える (onToggle は details の toggle の通知) */
function toggle(open: boolean) {
  details().open = open
  fireEvent(details(), new Event('toggle'))
}

const view = (wantOpen: boolean, problems: number) => (
  <AutoDetails summary="入力の欄" wantOpen={wantOpen} problems={problems}>
    <input aria-label="入力の名前" />
  </AutoDetails>
)

describe('AutoDetails', () => {
  it('エラーが 0 から 1 以上になると開き、中の入力が見え、エラーが消えても閉じない', () => {
    const { rerender } = render(view(false, 0))
    expect(details().open).toBe(false)
    rerender(view(false, 1))
    expect(details().open).toBe(true)
    expect(screen.getByLabelText('入力の名前')).toBeVisible()
    rerender(view(false, 0))
    expect(details().open).toBe(true)
  })

  it('ユーザーの開き閉じをコピー、エラーが続く間は開き直さない', () => {
    const { rerender } = render(view(false, 1))
    toggle(false)
    rerender(view(false, 2))
    expect(details().open).toBe(false)
    // 一度消えてから出直すと開く
    rerender(view(false, 0))
    rerender(view(false, 1))
    expect(details().open).toBe(true)
  })

  it('wantOpen が真になると開き、偽になっても閉じない', () => {
    const { rerender } = render(view(false, 0))
    rerender(view(true, 0))
    expect(details().open).toBe(true)
    rerender(view(false, 0))
    expect(details().open).toBe(true)
  })
})

describe('OutputFields', () => {
  afterEach(() => {
    setNames(names)
  })

  const fields = (
    <OutputFields
      role=""
      onRole={() => {}}
      form=""
      onForm={() => {}}
      fields={EMPTY_OUTPUT}
      onFields={() => {}}
      noData={false}
    />
  )

  /** 選択肢の文 (先頭の既定の行を除く) */
  function options(label: string): string[] {
    const select = screen.getByLabelText(label) as HTMLSelectElement
    return Array.from(select.options)
      .slice(1)
      .map((option) => option.textContent ?? '')
  }

  it('役割と出力の形の選択肢を、受け取った名前で出す', () => {
    render(fields)
    expect(options('役割')).toEqual(['生成する', 'ランキング', 'クラスタリング', '効果を見積もる'])
    expect(options('出力の形 (正解の無いデータセットでは選ぶ)')).toContain('分布')
  })

  it('名前の表が空でも、役割と出力の形をキーのまま選べる', () => {
    setNames({})
    render(fields)
    expect(options('役割')).toEqual(['generate', 'rank', 'group', 'effect'])
    expect(options('出力の形 (正解の無いデータセットでは選ぶ)')).toEqual([
      'class',
      'value',
      'distribution',
      'mask',
      'point_cloud',
      'vector',
      'text',
      'image',
      'ranking',
      'cluster',
      'position',
    ])
  })
})
