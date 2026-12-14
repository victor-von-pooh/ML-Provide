import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

const shown = {
  id: 'r1',
  bundle: { name: '解約', path: '/bundles/churn' },
  bundle_id: 'b1',
  source: '手で入れた行',
  created_at: '2026-01-01T00:00:00',
  task: 'classification',
  classes: ['no', 'yes'],
  rules: {},
  summary: {
    rows: 12,
    predicted: 12,
    skipped: 0,
    decisions: [
      { decision: 'no', count: 7, share: 7 / 12 },
      { decision: 'yes', count: 5, share: 5 / 12 },
    ],
  },
  sentences: [],
  overall_count: 12,
  kind: 'table',
  role: 'predict',
  output_form: 'class',
  column_output: true,
  columns: ['prediction', 'decision'],
} as unknown as Result

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(shown),
      bundle: () => Promise.reject(new Error('無い')),
      rows: () => Promise.resolve({ total: 0, offset: 0, columns: [], rows: [] } as Rows),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

describe('結論の判断の内訳の棒', () => {
  it('棒の長さは全体に対する割合で、一番多い判断も全幅にならない', async () => {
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
    const list = await screen.findByRole('list', { name: '判断の内訳' })
    const widths = Array.from(list.querySelectorAll<HTMLElement>('li span[style]')).map(
      (bar) => bar.style.width,
    )
    expect(widths.map((width) => Math.round(parseFloat(width)))).toEqual([58, 42])
  })
})
