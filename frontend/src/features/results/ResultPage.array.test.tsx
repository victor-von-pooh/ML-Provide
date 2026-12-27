import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 元の単位に戻す値を持たない推論パッケージの注意 (バックエンドの文)
const UNIT_NOTE = {
  text: 'この推論パッケージは、予測を元の単位に戻す値を持っていません。',
  next: '標準化して学習した場合は、推論パッケージを作り直してください。',
}

// 単位の違う 2 チャンネルの場を 1 件推論した結果
const result: Result = {
  id: 'r1',
  bundle: { name: '温度と速度', path: '/bundles/fields', target: 'target' },
  bundle_id: 'b1',
  source: '/data/test.npz',
  created_at: '2026-01-01T00:00:00',
  task: 'regression',
  rules: {},
  summary: { rows: 1, predicted: 1, skipped: 0 },
  sentences: ['1 件のうち 1 件を推論。'],
  columns: ['path', 'status', 'reason', 'artifact', 'decision', 'rmse'],
  input_columns: [],
  kind: 'array',
  role: 'predict',
  output_form: 'array',
  column_output: false,
  value_unit: 'unsure',
  unit_note: UNIT_NOTE,
  brief: {
    decided: '1 件を推論しました。',
    verdict: 'unknown',
    level: 'unknown',
    reason: '比べる相手が無いので判定していません。',
    next: '1 件ごとの出力を見てください。',
    points: [UNIT_NOTE.text, '渡したデータの 1 件で測った RMSE は 3.9 です。'],
    headline: '1 件を推論した',
    headline_note: null,
  },
}

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(result),
      bundle: () => Promise.resolve({ id: 'b1', name: '温度と速度', ok: true }),
      bundles: () => Promise.resolve([]),
      rows: () =>
        Promise.resolve({
          total: 0,
          offset: 0,
          columns: ['index', ...(result.columns ?? [])],
          rows: [],
          sort: null,
          title_column: 'path',
          titles: [],
        } as unknown as Rows),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

describe('数値の配列の結果の画面', () => {
  it('予測の値の単位の注意と直し方を上に出し、理由の欄では繰り返さない', async () => {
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
    const note = await screen.findByRole('note', { name: '推論パッケージの注意' })
    expect(note).toHaveTextContent(UNIT_NOTE.text)
    expect(note).toHaveTextContent(UNIT_NOTE.next)
    expect(screen.getAllByText(UNIT_NOTE.text)).toHaveLength(1)
    expect(screen.getByText('渡したデータの 1 件で測った RMSE は 3.9 です。')).toBeInTheDocument()
  })
})
