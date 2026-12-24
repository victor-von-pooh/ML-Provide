import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle } from '../../api/types'
import { BundlePage } from './BundlePage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 音声から話している区間と音楽の区間を出す推論パッケージ (describe_bundle の値)
const meeting = {
  id: 's1',
  name: 'meeting',
  path: '/bundles/meeting',
  managed: false,
  added_at: '2026-01-01T00:00:00',
  ok: true,
  error: null,
  uses_problem: false,
  description: {
    path: '/bundles/meeting',
    name: 'meeting',
    created_at: null,
    kind: 'audio',
    task: 'none',
    target: 'segments',
    classes: ['speech', 'music'],
    features: [],
    text_column: null,
    reading: { loader: 'audio_folder', options: {} },
    steps: [],
    item_steps: ['resample', 'mix_channels', 'fix_length'],
    model: { name: null, inputs: {}, output: null, kind: 'logits' },
    run: null,
    conclusion: {},
    check: null,
    notes: [],
    format_version: 21,
    role: 'predict',
    output: {
      form: 'segments',
      classes: ['speech', 'music'],
      step: 0.02,
      threshold: 0.5,
      min_seconds: 0.1,
    },
    column_output: false,
    target_info: null,
    items: null,
    ready: null,
    rank: null,
    group: null,
  },
} as unknown as Bundle

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      bundle: () => Promise.resolve(meeting),
      results: () => Promise.resolve([]),
      bundleProblem: () => new Promise(() => {}),
      info: () => new Promise(() => {}),
    },
  }),
)

describe('時間の区間の推論パッケージの画面', () => {
  it('区間に戻す決め方と、結論が件数、区間の数、クラスごとの秒の合計であることを出す', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    client.setQueryData(['bundles'], [meeting])
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/bundles/s1']}>
          <Routes>
            <Route path="/bundles/:id" element={<BundlePage />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )
    expect(await screen.findByText(/音声の中の時間の区間を出すので/)).toHaveTextContent(
      '結論は推論した件数、見つけた区間の数、クラスごとの秒の合計だけ。結論の決め方と意思決定は使えない。',
    )
    expect(
      screen.getByText(/0.1 秒より短い区間を除く \(モデルの出力の 1 刻みは 0.02 秒\)/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/結論は推論した件数だけ/)).not.toBeInTheDocument()
    expect(screen.queryByRole('region', { name: '意思決定' })).not.toBeInTheDocument()
    expect(screen.queryByRole('region', { name: '結論の決め方' })).not.toBeInTheDocument()
  })
})
