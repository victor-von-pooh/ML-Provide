import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle, Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// 傘の課題の結果 (雨の確率が低くても, 見逃しの損が大きいので傘を持っていく行がある)
const umbrella = {
  id: 'r1',
  bundle: { name: '傘', path: '/bundles/umbrella' },
  bundle_id: 'u1',
  source: '/data/tokyo.csv',
  created_at: '2026-01-01T00:00:00',
  task: 'classification',
  classes: ['0', '1'],
  rules: {},
  summary: { rows: 1, predicted: 1, skipped: 0 },
  sentences: ['1 件のうち 1 件を予測'],
  overall_count: 1,
  kind: 'table',
  role: 'predict',
  output_form: 'class',
  column_output: true,
  columns: ['date', 'status', 'prediction', 'p:0', 'p:1', 'decision', 'action'],
  input_columns: ['date'],
  problem_terms: { verb: '傘を持っていく', negative: '傘を持っていかない' },
  decision: {
    decision: { type: 'triage', positive: '1', miss_cost: 5, false_alarm_cost: 1 },
    summary: { rows: 1, acting: 1 },
    sentences: [],
    notes: [],
  },
} as unknown as Result

const rows: Rows = {
  total: 1,
  offset: 0,
  columns: ['index', 'date', 'status', 'prediction', 'p:0', 'p:1', 'decision', 'action'],
  rows: [
    {
      index: 0,
      date: '2025-12-22',
      status: 'ok',
      prediction: '0',
      'p:0': 0.7,
      'p:1': 0.3,
      decision: '0',
      action: true,
    },
  ],
}

/** 推論パッケージ (正解の列の数を変える) */
function bundleOf(targets: string[]): Bundle {
  return {
    id: 'u1',
    name: '傘',
    path: '/bundles/umbrella',
    ok: true,
    error: null,
    description: {
      kind: 'table',
      task: 'classification',
      target: targets[0],
      targets,
      classes: ['0', '1'],
      features: [],
      forecastable: false,
      output: { form: 'class' },
      column_output: true,
    },
  } as unknown as Bundle
}

let shown: Result = umbrella
let bundle: Bundle = bundleOf(['rain'])

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(shown),
      bundle: () => Promise.resolve(bundle),
      rows: () => Promise.resolve(rows),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

beforeEach(() => {
  shown = umbrella
  bundle = bundleOf(['rain'])
})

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

const NOTE = /迷ったら、上の結論と同じ決め方の「行動」の列を見る。/

describe('予測と判断の表の上の、どの列を見るかの文', () => {
  it('振り分けの結果は、見る列と確率が低くても行動する理由を出し、確率の列を課題の言葉で出す', async () => {
    renderPage()
    await screen.findByRole('table', { name: '予測と判断の表' })
    expect(await screen.findByText(NOTE)).toHaveTextContent(
      '確率が低くても見逃しの損が大きければ「傘を持っていく」になる。',
    )
    expect(
      screen.getByRole('columnheader', { name: '傘を持っていく必要がある確率' }),
    ).toBeInTheDocument()
    // 結論の決め方の欄は、変わるのが「判断」の列だけだと言う
    expect(
      screen.getByText(
        'ここで変わるのは、下の「予測と判断の表」の「判断」の列だけ。結論と「行動」の列は、見逃しと空振りの損で決めているので変わらない。',
      ),
    ).toBeInTheDocument()
  })

  it('正解の列が複数の結果は、結論の決め方の欄が無いので出さない', async () => {
    bundle = bundleOf(['rain', 'temp'])
    renderPage()
    await screen.findByRole('table', { name: '予測と判断の表' })
    expect(screen.queryByText(NOTE)).not.toBeInTheDocument()
  })

  it('効果を確率の差で渡した選ぶ型は、予測が確率の高いクラスと結び付かないので出さない', async () => {
    shown = {
      ...umbrella,
      decision: {
        ...umbrella.decision!,
        decision: { type: 'select', positive: '1', effect_kind: 'uplift', value: 10, cost: 1 },
      },
    }
    renderPage()
    await screen.findByRole('table', { name: '予測と判断の表' })
    expect(screen.queryByText(NOTE)).not.toBeInTheDocument()
  })
})
