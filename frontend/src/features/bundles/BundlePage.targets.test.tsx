import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle } from '../../api/types'
import { BundlePage } from './BundlePage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 3 日後の降水量と気温をまとめて予測する推論パッケージ (describe_bundle の値)
const weather: Bundle = {
  id: 'w1',
  name: '3 日後の天気',
  path: '/bundles/weather',
  managed: true,
  added_at: '2026-01-01T00:00:00',
  ok: true,
  error: null,
  description: {
    path: '/bundles/weather',
    name: '3 日後の天気',
    created_at: null,
    kind: 'timeseries',
    task: 'forecasting',
    target: '降水量',
    targets: ['降水量', '平均気温'],
    classes: [],
    features: ['降水量_lag1', '平均気温_lag1'],
    text_column: null,
    reading: { loader: 'csv', options: {} },
    steps: [],
    item_steps: [],
    model: { name: 'linear', inputs: {}, output: null, kind: 'value' },
    run: null,
    conclusion: {},
    decision: null,
    forecastable: false,
    check: null,
    notes: [],
    format_version: 3,
    role: 'predict',
    output: { form: 'value' },
    column_output: true,
    target_info: null,
    items: null,
    pretrained: [],
  },
} as unknown as Bundle

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      bundle: () => Promise.resolve(weather),
      results: () => Promise.resolve([]),
      bundleProblem: () =>
        Promise.resolve({ path: null, linked: null, error: null, hint: null, hint_note: null }),
      testSplit: () => Promise.resolve({ split: null }),
      info: () => new Promise(() => {}),
    },
  }),
)

describe('正解の列が複数の推論パッケージの画面', () => {
  it('列ごとの予測を通知し、結論の決め方と意思決定の欄を出さない', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    client.setQueryData(['bundles'], [weather])
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/bundles/w1']}>
          <Routes>
            <Route path="/bundles/:id" element={<BundlePage />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )
    expect(
      await screen.findByText(/2 つの値 \(降水量、平均気温\) をまとめて予測する。/),
    ).toBeInTheDocument()
    expect(screen.queryByRole('region', { name: '意思決定' })).not.toBeInTheDocument()
    expect(screen.queryByRole('region', { name: '結論の決め方' })).not.toBeInTheDocument()
  })
})
