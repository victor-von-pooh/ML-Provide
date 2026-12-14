import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle, ProblemState } from '../../api/types'
import { BundlePage } from './BundlePage'

// 列の出力の分類の推論パッケージ (結論の決め方と意思決定を使える)
const bundle: Bundle = {
  id: 'a1',
  name: 'sounds',
  path: '/bundles/sounds',
  managed: true,
  added_at: '2026-01-01T00:00:00',
  ok: true,
  error: null,
  description: {
    path: '/bundles/sounds',
    name: 'sounds',
    created_at: null,
    kind: 'audio',
    task: 'classification',
    target: 'label',
    classes: ['high', 'low'],
    features: [],
    text_column: null,
    reading: { loader: 'audio_folder', options: {} },
    steps: [],
    item_steps: [],
    model: { name: 'flat', inputs: {}, output: null, kind: 'logits' },
    run: null,
    conclusion: {},
    check: null,
    notes: [],
    format_version: 3,
    role: 'predict',
    output: { form: 'class' },
    column_output: true,
    target_info: { kind: 'column' },
    items: null,
  },
}

const problem: ProblemState = {
  path: null,
  linked: null,
  error: null,
  hint: null,
  hint_note: null,
  problem_id: null,
  hint_project: false,
}

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      bundle: () => Promise.resolve(bundle),
      results: () => Promise.resolve([]),
      bundleProblem: () => Promise.resolve(problem),
      info: () => new Promise(() => {}),
    },
  }),
)

function show() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/bundles/a1']}>
        <Routes>
          <Route path="/bundles/:id" element={<BundlePage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('推論パッケージの画面の 3 つの欄', () => {
  it('推論するデータと「推論する」を上に出し、調整と詳しい欄はたたんで始める', async () => {
    show()
    const run = await screen.findByRole('button', { name: '推論する' })
    expect(screen.getByRole('region', { name: '推論する' })).toContainElement(run)
    const adjust = screen.getByRole('button', { name: /^調整する/ })
    const more = screen.getByRole('button', { name: /^詳しく見る/ })
    expect(adjust).toHaveAttribute('aria-expanded', 'false')
    expect(adjust).toHaveTextContent('既定のまま')
    expect(more).toHaveAttribute('aria-expanded', 'false')
    // たたんだ欄の中身は描かない
    expect(screen.queryByRole('region', { name: '結論の決め方' })).toBeNull()
    expect(screen.queryByRole('region', { name: '推論パッケージの説明' })).toBeNull()
    expect(screen.queryByRole('region', { name: 'この推論パッケージの結果' })).toBeNull()
  })

  it('調整する欄に結論の決め方と意思決定、詳しく見る欄に説明と結果を置く', async () => {
    show()
    fireEvent.click(await screen.findByRole('button', { name: /^調整する/ }))
    expect(screen.getByRole('region', { name: '結論の決め方' })).toBeInTheDocument()
    expect(screen.getByRole('region', { name: '意思決定' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: /^詳しく見る/ }))
    expect(screen.getByRole('region', { name: '推論パッケージの説明' })).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'この推論パッケージの結果' })).toBeInTheDocument()
    // 緑のボタンは ① の「推論する」だけ
    const greens = screen
      .getAllByRole('button')
      .filter((button) => button.className.includes('bg-primary-bg'))
    expect(greens.map((button) => button.textContent)).toEqual(['推論する'])
  })
})
