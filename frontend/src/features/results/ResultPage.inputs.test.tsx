import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// ユーザーの CSV に status, level の列がある結果. アプリの status は ML-Inference が足し, 入力の
// status は「(入力)」付きで残る. level はアプリが足さないので, 入力の列のまま
const base = {
  id: 'r1',
  bundle: { name: 'label_classification', path: '/bundles/a', target: 'label' },
  bundle_id: 'b1',
  source: '/data/shops.csv',
  created_at: '2026-01-01T00:00:00',
  task: 'classification',
  classes: ['悪', '良'],
  rules: {},
  summary: { rows: 1, predicted: 1, skipped: 0 },
  sentences: [],
  overall_count: 1,
  kind: 'table',
  role: 'predict',
  output_form: 'class',
  column_output: true,
  columns: ['a', 'status (入力)', 'level', 'status', 'reason', 'prediction'],
  input_columns: ['a', 'status (入力)', 'level'],
} as unknown as Result

let shown: Result = base

const rows: Rows = {
  total: 1,
  offset: 0,
  columns: ['index', 'a', 'status (入力)', 'level', 'status', 'reason', 'prediction'],
  rows: [
    {
      index: 0,
      a: 0.5,
      'status (入力)': 'ok',
      level: 3,
      status: 'ok',
      reason: '',
      prediction: '良',
    },
  ],
}

beforeEach(() => {
  shown = base
})

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(shown),
      bundle: () => Promise.reject(new Error('無い')),
      rows: () => Promise.resolve(rows),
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

/** 予測と判断の表の見出しと, 1 行目のセルを見出しごとに返す */
async function readTable() {
  const table = await screen.findByRole('table', { name: '予測と判断の表' })
  const heads = within(table)
    .getAllByRole('columnheader')
    .map((cell) => cell.textContent ?? '')
  const [, first] = within(table).getAllByRole('row')
  const cells = within(first!)
    .getAllByRole('cell')
    .map((cell) => cell.textContent ?? '')
  return { heads, cell: (head: string) => cells[heads.indexOf(head)] }
}

describe('ユーザーが入れたデータの列', () => {
  it('入力の status と level は、見出しも値もそのまま出す', async () => {
    renderPage()
    const { heads, cell } = await readTable()
    expect(heads).toContain('status (入力)')
    expect(heads).toContain('level')
    expect(heads).not.toContain('足した後の量')
    expect(cell('status (入力)')).toBe('ok')
    expect(cell('level')).toBe('3')
    // アプリが足した status は日本語の見出しと値
    expect(cell('状態')).toBe('予測済み')
  })

  it('入力の列が status という名前でも、書き換えない', async () => {
    shown = {
      ...base,
      columns: ['a', 'status', 'prediction'],
      input_columns: ['a', 'status'],
    }
    rows.columns = ['index', 'a', 'status', 'prediction']
    renderPage()
    const { heads, cell } = await readTable()
    expect(heads).toContain('status')
    expect(heads).not.toContain('状態')
    expect(cell('status')).toBe('ok')
    rows.columns = ['index', 'a', 'status (入力)', 'level', 'status', 'reason', 'prediction']
  })
})

describe('目的の列を残す前の結果', () => {
  // 推論パッケージを読めない (消した) ので, 名前はパンくずの後ろに小さく添える
  it('推論パッケージの名前を言い換えない', async () => {
    shown = { ...base, bundle: { name: 'label_classification', path: '/bundles/a' } }
    renderPage()
    expect(await screen.findByText(/・ label_classification/)).toBeInTheDocument()
    expect(screen.queryByText(/分類の推論パッケージ/)).not.toBeInTheDocument()
  })

  it('目的の列が一致すれば言い換える', async () => {
    renderPage()
    expect(await screen.findByText(/・ 分類の推論パッケージ/)).toBeInTheDocument()
  })
})

describe('結果の画面の見出し', () => {
  it('名前の無い結果は時刻と「の推論の結果」を見出しにする', async () => {
    renderPage()
    expect(
      await screen.findByRole('heading', { level: 1, name: '2026-01-01 00:00 の推論の結果' }),
    ).toBeInTheDocument()
  })

  it('名前を付けた結果は名前を見出しにする', async () => {
    shown = { ...base, title: '湿度と雨の量' } as Result
    renderPage()
    expect(
      await screen.findByRole('heading', { level: 1, name: '湿度と雨の量' }),
    ).toBeInTheDocument()
  })

  it('「消す」は「…」のメニューの中にあり, 赤の文字にする', async () => {
    renderPage()
    const more = await screen.findByRole('button', { name: 'その他の操作' })
    expect(screen.queryByRole('button', { name: '消す' })).not.toBeInTheDocument()
    fireEvent.click(more)
    const item = await screen.findByRole('menuitem', { name: '消す' })
    expect(item).toHaveClass('text-critical-text')
  })
})
