import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'

import type { Remeasure, Result } from '../../api/types'
import { RemeasureCard } from './RemeasureCard'

// 来店数の見本の過去のデータ (目的の列あり) の結果
const result: Result = {
  id: 'r1',
  bundle: { name: '来店数', path: '/bundles/shop' },
  bundle_id: 'b1',
  source: 'past.csv',
  created_at: null,
  task: 'regression',
  summary: null,
  sentences: [],
  columns: ['shop', 'a', 'visitors', 'prediction'],
  has_target: true,
}

// 店ごとに分けて測った確かめの結果
const view: Remeasure = {
  rows: 120,
  before: { coverage: { '80': 0.8, '90': 0.9 } },
  sentences: ['shop ごとの予測誤差を 3 種類で測った'],
  written: false,
  copied_to: null,
}

const remeasure = vi.fn(
  (_id: string, _write: boolean, _horizon?: number, _time?: string, _groups?: string) =>
    Promise.resolve(view),
)

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      remeasure: (id: string, write: boolean, horizon?: number, time?: string, groups?: string) =>
        remeasure(id, write, horizon, time, groups),
    },
  }),
)

/** 確かめの欄を描く関数 */
function show(groupColumns: string[]) {
  const client = new QueryClient({ defaultOptions: { mutations: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <RemeasureCard result={result} bundleAlive forecastable={false} groupColumns={groupColumns} />
    </QueryClientProvider>,
  )
}

describe('予測誤差の確認の分ける列', () => {
  beforeEach(() => remeasure.mockClear())

  it('選んだ列を測り直しに渡し, 種類ごとの文を出す', async () => {
    show(['shop', 'a'])
    const select = screen.getByLabelText(/予測誤差を分ける列/)
    // 分けない選択肢は「-」で, 欄の下の説明で分けないことを書く
    expect(within(select).getByRole('option', { name: '-' })).toBeInTheDocument()
    expect(select).toHaveAccessibleDescription('分けずに, 全ての行を 1 つにまとめて測ります')
    fireEvent.change(select, { target: { value: 'shop' } })
    expect(select).not.toHaveAccessibleDescription()
    fireEvent.click(screen.getByRole('button', { name: '確認する' }))
    await waitFor(() =>
      expect(remeasure).toHaveBeenCalledWith('r1', false, undefined, undefined, 'shop'),
    )
    expect(await screen.findByText('shop ごとの予測誤差を 3 種類で測った')).toBeInTheDocument()

    // 保存も確かめたときの列で
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    fireEvent.click(screen.getByRole('button', { name: '推論パッケージに反映する' }))
    await waitFor(() =>
      expect(remeasure).toHaveBeenLastCalledWith('r1', true, undefined, undefined, 'shop'),
    )
  })

  it('分けない場合は列を渡さない', async () => {
    show(['shop'])
    fireEvent.click(screen.getByRole('button', { name: '確認する' }))
    await waitFor(() =>
      expect(remeasure).toHaveBeenCalledWith('r1', false, undefined, undefined, undefined),
    )
  })

  it('分けられる列が無ければ (分類の推論パッケージ) 欄を出さない', () => {
    show([])
    expect(screen.queryByLabelText(/予測誤差を分ける列/)).not.toBeInTheDocument()
  })
})
