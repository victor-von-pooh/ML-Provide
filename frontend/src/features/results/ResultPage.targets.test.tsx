import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle, Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// 降水量と気温をまとめて予測した結果 (prediction は最初の列)
const shown = {
  id: 'r1',
  bundle: { name: '3 日後の天気', path: '/bundles/weather' },
  bundle_id: 'w1',
  source: '/data/tokyo.csv',
  created_at: '2026-01-01T00:00:00',
  task: 'forecasting',
  classes: [],
  rules: {},
  summary: { rows: 1, predicted: 1, skipped: 0 },
  sentences: ['1 件のうち 1 件を予測'],
  overall_count: 1,
  kind: 'timeseries',
  role: 'predict',
  output_form: 'value',
  column_output: true,
  columns: ['日付', 'status', 'prediction', 'prediction:降水量', 'prediction:平均気温'],
} as unknown as Result

const rows: Rows = {
  total: 1,
  offset: 0,
  columns: ['index', '日付', 'status', 'prediction', 'prediction:降水量', 'prediction:平均気温'],
  rows: [
    {
      index: 0,
      日付: '2025-12-31',
      status: 'ok',
      prediction: 1.5,
      'prediction:降水量': 1.5,
      'prediction:平均気温': 7.2,
    },
  ],
}

const weather = {
  id: 'w1',
  name: '3 日後の天気',
  path: '/bundles/weather',
  ok: true,
  error: null,
  description: {
    kind: 'timeseries',
    task: 'forecasting',
    target: '降水量',
    targets: ['降水量', '平均気温'],
    classes: [],
    features: [],
    forecastable: false,
    output: { form: 'value' },
    column_output: true,
  },
} as unknown as Bundle

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(shown),
      bundle: () => Promise.resolve(weather),
      rows: () => Promise.resolve(rows),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

describe('正解の列が複数の推論パッケージの結果', () => {
  it('決め直しと理由の操作を隠し, 使えない理由を 1 文で出す', async () => {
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
    expect(
      await screen.findByText(/正解の列が複数なので、何をするかの決め直し/),
    ).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: '意思決定' })).not.toBeInTheDocument()
    expect(screen.queryByText('予測誤差の確認')).not.toBeInTheDocument()
    expect(screen.queryByText('結論の決め方')).not.toBeInTheDocument()
  })
})
