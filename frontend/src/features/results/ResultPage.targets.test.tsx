import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle, Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 降水量と気温をまとめて予測した結果 (prediction は最初の列)
const base = {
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
let shown: Result = base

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

describe('正解の列が複数の推論パッケージの結果', () => {
  beforeEach(() => {
    shown = base
  })

  it('先の行を足した結果は、件数に足した行が入ることを添える', async () => {
    shown = {
      ...base,
      ahead: { horizon: 3, part: null, time: '日付', added: 1 },
    } as unknown as Result
    renderPage()
    expect(
      await screen.findByText(
        'このうち 1 件は、先の日の答えのために足した行。列ごとの予測は「詳しく見る」の表にある。',
      ),
    ).toBeInTheDocument()
  })

  it('学習した値の範囲の外の行があれば、補足の先頭で言う', async () => {
    shown = { ...base, outside_note: '1 行に、学習した値の範囲の外の列があります。' }
    renderPage()
    expect(
      await screen.findByText(
        '1 行に、学習した値の範囲の外の列があります。列ごとの予測は「詳しく見る」の表にある。',
      ),
    ).toBeInTheDocument()
  })

  it('結論の型が最新の答えなら、列ごとの予測を並べた最新の答えを結論にする', async () => {
    const latest = {
      time: '2026-01-04',
      answer: '降水量 1.5、平均気温 7.2',
      text: '2026-01-04 の答えは 降水量 1.5、平均気温 7.2',
      note: '2025-12-31 までの値から出した答え。推論した 1 件のうち、最も新しい件の答え。',
      rows: [],
    }
    shown = {
      ...base,
      brief: {
        decided: `${latest.text}。`,
        verdict: 'unknown',
        reason: '確認できません。',
        next: '',
        points: [],
        headline: latest.text,
        headline_note: latest.note,
        latest,
      },
    } as unknown as Result
    renderPage()
    expect(await screen.findByText(latest.text)).toBeInTheDocument()
    expect(screen.getByText(latest.note)).toBeInTheDocument()
    expect(screen.queryByText(/件で、降水量、平均気温を予測した/)).not.toBeInTheDocument()
  })

  it('決め直しと理由の操作を隠し、使えない理由を 1 文で出す', async () => {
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
