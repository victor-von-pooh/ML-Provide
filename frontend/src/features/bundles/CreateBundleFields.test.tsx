import { fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import type { LearnedScale } from '../../api/types'
import { EMPTY_OUTPUT, planArrayUnit, type ArrayUnit } from '../../lib/bundleForm'
import { setNames } from '../../lib/labels'
import names from '../../test/names.json'
import { ArrayUnitFields, AutoDetails, OutputFields } from './CreateBundleFields'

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
      arrayTarget={false}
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

  it('正解が数値の配列のデータセットだけ、数値の配列を既定にし、他のデータセットの選択肢には出さない', () => {
    const view = (arrayTarget: boolean) => (
      <OutputFields
        role=""
        onRole={() => {}}
        form=""
        onForm={() => {}}
        fields={EMPTY_OUTPUT}
        onFields={() => {}}
        noData={false}
        arrayTarget={arrayTarget}
      />
    )
    const label = '出力の形 (正解の無いデータセットでは選ぶ)'
    const names = () =>
      Array.from((screen.getByLabelText(label) as HTMLSelectElement).options).map(
        (option) => option.textContent,
      )
    const { rerender } = render(view(true))
    expect(names()[0]).toBe('数値の配列 (既定)')
    const others = names().slice(1)
    rerender(view(false))
    expect(names()).toEqual(['タスクから決める', ...others])
    expect(others).not.toContain('数値の配列')
  })
})

describe('ArrayUnitFields', () => {
  const none = { center: null, scale: null }
  const fields = (
    learned: LearnedScale | null,
    channels: string[],
    picked: ArrayUnit | null = null,
    reading = false,
  ) => (
    <ArrayUnitFields
      plan={learned && planArrayUnit(learned, channels, picked)}
      reading={reading}
      learned={learned}
      onUnit={() => {}}
      centers=""
      onCenters={() => {}}
      scales=""
      onScales={() => {}}
      channels={channels}
    />
  )

  it('重みを選ぶ前と、学習の記録を読んでいる間は、選び方を出さない', () => {
    const { rerender } = render(fields(null, ['y']))
    expect(screen.getByRole('status')).toHaveTextContent(/^実験のフォルダか重みのファイルを選ぶと/)
    rerender(fields(null, ['y'], null, true))
    expect(screen.getByRole('status')).toHaveTextContent('学習の記録を確認しています。')
    expect(screen.queryByRole('radio')).toBeNull()
  })

  it('学習の記録にある値は、どのチャンネルの値かが分かるように書く', () => {
    const { rerender } = render(
      fields({ state: 'scaled', center: [300, 0], scale: [18.137, 0.00927] }, ['y0', 'y1']),
    )
    const radio = screen.getByRole('radio', { name: '学習の記録にある値で、元の単位に戻す' })
    expect(radio).toBeChecked()
    expect(radio).toHaveAccessibleDescription(
      '学習のコードが正解から引いた値と、割った値を使います (y0 は 300 と 18.14、y1 は 0 と 0.00927)。',
    )
    // 標準化したと分かっていれば, 値を書く選び方は出さない. 戻さないなら, 注意を出す
    expect(screen.getAllByRole('radio')).toHaveLength(2)
    expect(screen.getByRole('radio', { name: '戻さない' })).toHaveAccessibleDescription(
      '標準化されたままの値で使うときだけ選びます。',
    )
    rerender(fields({ state: 'scaled', center: [300], scale: [18.137] }, ['y'], 'none'))
    expect(screen.getByText(/^標準化されたままの値が出ます/)).toBeInTheDocument()
  })

  it('標準化せずに学習したと分かれば、選ばせずに、戻さないことだけを伝える', () => {
    render(fields({ state: 'plain', ...none }, ['y']))
    expect(screen.getByRole('status')).toHaveTextContent(
      /標準化せずに学習したモデルです。.*戻しません。$/,
    )
    expect(screen.queryByRole('radio')).toBeNull()
  })

  it('分からなければ、どれも選ばずに出し、戻さないと決めたら注意を出す', () => {
    const { rerender } = render(fields({ state: 'unknown', ...none }, ['y']))
    for (const radio of screen.getAllByRole('radio')) expect(radio).not.toBeChecked()
    expect(screen.queryByText(/標準化されたままの値が出ます/)).toBeNull()
    rerender(fields({ state: 'unknown', ...none }, ['y'], 'none'))
    expect(screen.getByText(/標準化されたままの値が出ます/)).toBeInTheDocument()
  })

  it('値を書く欄は書くと決めたときだけ出し、チャンネルの順を示す', () => {
    const unknown = { state: 'unknown' as const, ...none }
    const { rerender } = render(fields(unknown, ['y0', 'y1'], 'train'))
    expect(screen.queryByLabelText(/^引いた値/)).toBeNull()
    rerender(fields(unknown, ['y0', 'y1'], 'given'))
    expect(screen.getByLabelText('引いた値 (y0, y1 の順にカンマ区切り)')).toBeInTheDocument()
    expect(screen.getByLabelText('割った値 (y0, y1 の順にカンマ区切り)')).toBeInTheDocument()
    rerender(fields(unknown, ['y'], 'given'))
    expect(screen.getByLabelText('引いた値')).toBeInTheDocument()
  })
})
