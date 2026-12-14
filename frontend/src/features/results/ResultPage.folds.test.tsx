import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Result } from '../../api/types'
import { ResultPage } from './ResultPage'

// 40 件の分類の結果と, 対象を選ぶ意思決定 (40 件のうち 7 件)
const result = {
  id: 'r1',
  bundle: { name: '解約', path: '/bundles/churn' },
  bundle_id: 'b1',
  source: 'churn.csv',
  created_at: '2026-01-01T00:00:00',
  task: 'classification',
  classes: ['解約', '継続'],
  rules: {},
  summary: { rows: 40, predicted: 40, skipped: 0, decisions: [] },
  sentences: ['40 件のうち 40 件を予測'],
  overall_count: 1,
  kind: 'table',
  role: 'predict',
  output_form: 'class',
  column_output: true,
  has_target: true,
  columns: ['label', 'prediction', 'decision'],
  decision: {
    decision: { type: 'select', positive: '解約', value: 24000, cost: 1000, budget: 7 },
    summary: { rows: 40, acting: 7, amount: 7000, expected_gain: 3000 },
    sentences: ['40 件のうち 7 件'],
    notes: [],
  },
} as unknown as Result

let current: Result = result

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(current),
      bundle: () => Promise.resolve({ id: 'b1', name: '解約' }),
      rows: () => Promise.resolve({ total: 0, offset: 0, columns: [], rows: [] }),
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

describe('結果の画面の 3 つの欄', () => {
  beforeEach(() => {
    current = result
    // jsdom は scrollIntoView を持たない
    Element.prototype.scrollIntoView = vi.fn()
  })

  it('結論を上に出し、調整と詳しい欄はたたんで始める', async () => {
    renderPage()
    expect(await screen.findByRole('region', { name: '結論' })).toBeVisible()
    const adjust = screen.getByRole('button', { name: /^調整する/ })
    expect(adjust).toHaveAttribute('aria-expanded', 'false')
    expect(adjust).toHaveTextContent('既定のまま')
    expect(screen.getByRole('button', { name: /^詳しく見る/ })).toHaveAttribute(
      'aria-expanded',
      'false',
    )
    // たたんだ欄の中身は描かない
    expect(screen.queryByRole('region', { name: '決めた前提' })).toBeNull()
    expect(screen.queryByRole('region', { name: '詳しく' })).toBeNull()
    // 緑のボタンは置かない (結果の画面は読む画面で, 決め直しはたたんだ欄の中のため)
    fireEvent.click(adjust)
    fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
    expect(
      screen.getAllByRole('button').filter((button) => button.className.includes('bg-primary-bg')),
    ).toEqual([])
  })

  it('名前を付けた結果は、調整する欄のたたんだ行に変えた数を出す', async () => {
    current = { ...result, title: '湿度と雨の量' }
    renderPage()
    expect(await screen.findByRole('button', { name: /^調整する/ })).toHaveTextContent(
      '1 項目を変えた',
    )
  })

  it('前提を直すと、同じ欄の意思決定のカードへ移る', async () => {
    renderPage()
    fireEvent.click(await screen.findByRole('button', { name: /^調整する/ }))
    fireEvent.click(screen.getByRole('button', { name: '前提を直す' }))
    expect(document.activeElement?.id).toBe('result-decision')
    expect(screen.getByRole('region', { name: '意思決定 (だから何をするか)' })).toBeVisible()
    // 表と補足は詳しく見る欄の中
    fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
    expect(screen.getByRole('region', { name: '詳しく' })).toBeVisible()
  })
})
