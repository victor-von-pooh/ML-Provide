import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 元のデータセットのテスト用の分割の結果 (会員の ID の列を戻した. 対象を選ぶ意思決定つき)
const base = {
  id: 'r1',
  bundle: { name: '解約', path: '/bundles/churn' },
  bundle_id: 'b1',
  source: '元のデータセットのテスト用の分割 (/project/data/dataset の test)',
  split: { dataset: '/project/data/dataset', name: 'test' },
  created_at: '2026-01-01T00:00:00',
  task: 'classification',
  classes: ['続く', '解約'],
  rules: {},
  summary: { rows: 2, predicted: 2, skipped: 0 },
  sentences: [],
  overall_count: 2,
  kind: 'table',
  role: 'predict',
  output_form: 'class',
  column_output: true,
} as unknown as Result

// 戻せた結果は ID の列を持つ. 戻せなかった結果は理由だけ
let shown: Result = {
  ...base,
  ids: { columns: ['member_id'], note: null },
  columns: ['member_id', 'plan', 'status', 'prediction', 'decision', 'action'],
}

const withIds: Rows = {
  total: 2,
  offset: 0,
  columns: ['index', 'member_id', 'plan', 'status', 'prediction', 'decision', 'action'],
  rows: [
    {
      index: 0,
      member_id: 'M003',
      plan: 0,
      status: 'ok',
      prediction: '解約',
      decision: '連絡する',
      action: true,
    },
    {
      index: 1,
      member_id: 'M004',
      plan: 1,
      status: 'ok',
      prediction: '続く',
      decision: '連絡しない',
      action: false,
    },
  ],
}
const withoutIds: Rows = {
  ...withIds,
  columns: withIds.columns.filter((name) => name !== 'member_id'),
}
let shownRows: Rows = withIds
// 行の取得を失敗させるか
let failRows = false

beforeEach(() => {
  shown = {
    ...base,
    ids: { columns: ['member_id'], note: null },
    columns: ['member_id', 'plan', 'status', 'prediction', 'decision', 'action'],
  }
  shownRows = withIds
  failRows = false
})

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(shown),
      bundle: () => Promise.reject(new Error('無い')),
      rows: () => (failRows ? Promise.reject(new Error('取れない')) : Promise.resolve(shownRows)),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/results/r1']}>
        <Routes>
          <Route path="/results/:id" element={<ResultPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('元のデータセットの分割の結果の会員の ID の列', () => {
  it('ID の列を行の位置の次に出し、選んだ行を ID で特定できる', async () => {
    renderPage()
    const table = await screen.findByRole('table', { name: '予測と判断の表' })
    const heads = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent)
    expect(heads.slice(0, 2)).toEqual(['#', 'member_id'])
    const body = within(table).getAllByRole('row').slice(1)
    expect(body[0]).toHaveTextContent('M003')
    expect(body[0]).toHaveTextContent('連絡する')
    expect(body[1]).toHaveTextContent('M004')
    // 戻せたので理由は出さない
    expect(screen.queryByText(/ID の列を戻せません/)).not.toBeInTheDocument()
  })

  it('戻せなかった結果は今のまま出し、理由を短く出す', async () => {
    shown = {
      ...base,
      ids: { columns: [], note: 'ID の列を戻せません (問題の設定をつないでいません)' },
      columns: ['plan', 'status', 'prediction', 'decision', 'action'],
    }
    shownRows = withoutIds
    renderPage()
    expect(
      await screen.findByText('ID の列を戻せません (問題の設定をつないでいません)'),
    ).toBeInTheDocument()
    const table = await screen.findByRole('table', { name: '予測と判断の表' })
    await waitFor(() => expect(within(table).getAllByRole('row')).toHaveLength(3))
    const heads = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent)
    expect(heads).not.toContain('member_id')
    expect(heads[0]).toBe('#')
  })

  it('行を取れなくても、戻せなかった理由は結果から出す', async () => {
    shown = {
      ...base,
      ids: { columns: [], note: 'ID の列を戻せません (元のデータがありません)' },
    }
    failRows = true
    renderPage()
    expect(
      await screen.findByText('ID の列を戻せません (元のデータがありません)'),
    ).toBeInTheDocument()
    expect(await screen.findByText('取れない')).toBeInTheDocument()
  })

  it('手元のファイルの結果は ID の列の理由を出さず、元の列の並びのまま', async () => {
    shown = { ...base, split: null, ids: null, source: '/data/churn.csv' }
    shownRows = {
      ...withIds,
      columns: ['index', 'status', 'prediction', 'decision', 'action', 'member_id', 'plan'],
    }
    renderPage()
    const table = await screen.findByRole('table', { name: '予測と判断の表' })
    const heads = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent)
    expect(heads[0]).toBe('#')
    expect(heads.indexOf('member_id')).toBeGreaterThan(heads.indexOf('prediction'))
    expect(screen.queryByText(/ID の列を戻せません/)).not.toBeInTheDocument()
  })
})
