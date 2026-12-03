import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Brief, Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// 図形の写真の仕分け (40 件のうち 34 件を四角と予測した分類の結果)
const sorting = {
  id: 'r1',
  bundle: { name: '図形の仕分け', path: '/bundles/shapes' },
  bundle_id: 'b1',
  source: 'shapes.csv',
  created_at: '2026-01-01T00:00:00',
  task: 'classification',
  classes: ['丸', '四角'],
  rules: {},
  summary: {
    rows: 40,
    predicted: 40,
    skipped: 0,
    decisions: [
      { decision: '四角', count: 34, share: 0.85 },
      { decision: '丸', count: 6, share: 0.15 },
    ],
  },
  sentences: ['40 件のうち 40 件を予測'],
  overall_count: 1,
  kind: 'table',
  role: 'predict',
  output_form: 'class',
  column_output: true,
  has_target: true,
  columns: ['label', 'prediction', 'decision'],
} as unknown as Result

let current: Result = sorting

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(current),
      bundle: () => Promise.reject(new Error('無い')),
      rows: () => Promise.resolve({ total: 0, offset: 0, columns: [], rows: [] } as Rows),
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

/** 要約のバッジの当てになるかの欄 */
async function verdictRow(): Promise<HTMLElement> {
  const card = await screen.findByRole('region', { name: '要約' })
  return within(card).getByText('この結果').nextElementSibling as HTMLElement
}

// バックエンドが決めた要約 (判定は ML-Provide のバックエンドの 1 か所)
const reliable: Brief = {
  decided: '40 行のうち 34 行を「四角」と判断しました.',
  verdict: 'reliable',
  reason:
    '当てになります. 正解の列と比べた正解率は 80 % (32 / 40) で, この表で最も多い答え「四角」を選んだ場合 (35 %) を上回ります.',
  next: '新しい表でも同じ正解率になるか確かめてから使ってください.',
}

describe('結果の要約のカード', () => {
  it('バックエンドの要約の 3 行を出し, 判定の言葉に色を付ける', async () => {
    current = { ...sorting, brief: reliable }
    renderPage()
    const row = await verdictRow()
    expect(row).toHaveAttribute('data-verdict', 'reliable')
    expect(row).toHaveTextContent(reliable.reason)
    expect(within(row).getByText('当てになります')).toHaveClass('text-good-text')
    expect(screen.getByText(reliable.decided)).toBeInTheDocument()
    expect(screen.getByText(reliable.next)).toBeInTheDocument()
    expect(row).not.toHaveTextContent('当てになりません')
  })

  it('当てにならない要約は判定の言葉を警告の色にする', async () => {
    current = {
      ...sorting,
      brief: {
        ...reliable,
        verdict: 'unreliable',
        reason: '当てになりません. 正解率が基準を上回りません.',
        next: '正解の付け方と使う列を見直してから, 学び直してください.',
      },
    }
    renderPage()
    const row = await verdictRow()
    expect(row).toHaveAttribute('data-verdict', 'unreliable')
    expect(within(row).getByText('当てになりません')).toHaveClass('text-critical-text')
    expect(row).toHaveTextContent('当てになりません. 正解率が基準を上回りません.')
    expect(row).not.toHaveTextContent('当てになります')
  })

  it('判定の言葉で始まらない理由も, 言葉の後に続けて出す', async () => {
    current = {
      ...sorting,
      brief: { ...reliable, verdict: 'unknown', reason: '比べる行がありません.' },
    }
    renderPage()
    const row = await verdictRow()
    expect(row).toHaveAttribute('data-verdict', 'unknown')
    expect(row).toHaveTextContent('確認できません 比べる行がありません.')
  })

  it('要約が無い結果にはカードを出さない', async () => {
    current = { ...sorting, brief: null }
    renderPage()
    await screen.findByRole('region', { name: '結論' })
    expect(screen.queryByRole('region', { name: '要約' })).not.toBeInTheDocument()
  })
})
