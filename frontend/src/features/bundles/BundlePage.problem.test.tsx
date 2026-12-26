import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle, Description, ProblemState } from '../../api/types'
import { BundlePage } from './BundlePage'

/** データの種類だけを変えた推論パッケージ (表の分類か雑音だけ. 問題の設定の欄を出すかは API の値) */
function makeBundle(id: string, kind: string, usesProblem: boolean): Bundle {
  const description = {
    path: `/bundles/${id}`,
    name: id,
    created_at: null,
    kind,
    task: 'classification',
    target: 'label',
    classes: ['a', 'b'],
    features: [],
    text_column: null,
    reading: { loader: 'csv', options: {} },
    steps: [],
    item_steps: [],
    model: { name: 'm', inputs: {}, output: null, kind: 'logits' },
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
  } as unknown as Description
  return {
    id,
    name: id,
    path: `/bundles/${id}`,
    managed: true,
    added_at: '2026-01-01T00:00:00',
    ok: true,
    error: null,
    description,
    uses_problem: usesProblem,
  }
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

// 推論パッケージの読み込みはテストで終える時を決める
const pending: Array<() => void> = []
const bundles: Record<string, Bundle> = {
  t1: makeBundle('t1', 'table', true),
  n1: makeBundle('n1', 'noise', false),
  e1: {
    ...makeBundle('e1', 'table', false),
    ok: false,
    error: 'model.pt が無い',
    description: null,
  },
}
const bundleProblem = vi.fn((_id: string) => Promise.resolve(problem))

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      bundle: (id: string) =>
        new Promise<Bundle>((resolve) => {
          pending.push(() => resolve(bundles[id] as Bundle))
        }),
      results: () => Promise.resolve([]),
      bundleProblem: (id: string) => bundleProblem(id),
      info: () => new Promise(() => {}),
    },
  }),
)

/** 推論パッケージの画面を描く (一覧の読んだ値があれば先に置く) */
function renderPage(id: string, listed?: Bundle[], state: unknown = null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  if (listed) client.setQueryData(['bundles'], listed)
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[{ pathname: `/bundles/${id}`, state }]}>
        <Routes>
          <Route path="/bundles/:id" element={<BundlePage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('推論パッケージの画面の問題の設定の読み込み', () => {
  beforeEach(() => {
    pending.length = 0
    bundleProblem.mockClear()
  })

  it('データのある推論パッケージは、推論パッケージを読み終える前に問題の設定も読む', async () => {
    renderPage('t1')
    await waitFor(() => expect(bundleProblem).toHaveBeenCalledWith('t1'))
    expect(pending).toHaveLength(1)
    pending[0]?.()
    // 読み込み中の見出しも識別子なので, 読み終えてから確かめる
    await waitFor(() => expect(screen.queryByText('読み込み中')).toBeNull())
    expect(screen.getByRole('heading', { level: 1, name: 't1' })).toBeInTheDocument()
  })

  it('意思決定が空の理由は、課題の種類に合う API の文で出す', async () => {
    bundleProblem.mockResolvedValueOnce({
      ...problem,
      path: '/p/problem.yaml',
      linked: {
        name: '解約の要因',
        path: '/p/problem.yaml',
        version: 'v1',
        created_at: '2026-01-01',
        role: '予測する',
        handled: true,
        decision: null,
        conclusion: {},
        horizon: null,
        basis: null,
        text: '意思決定しない (予測をそのまま使う)',
        issues: [],
      },
    })
    renderPage('t1')
    await waitFor(() => expect(pending).toHaveLength(1))
    pending[0]?.()
    fireEvent.click(await screen.findByRole('button', { name: /^調整する/ }))
    expect(
      await screen.findByText(
        '問題「解約の要因」は意思決定しない (予測をそのまま使う) ので、意思決定は空にしている。',
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(/人が決める/)).toBeNull()
  })

  it('一覧で問題の設定の欄を出さないと分かる推論パッケージは、問題の設定を読まない', async () => {
    renderPage('n1', [bundles.n1 as Bundle])
    await waitFor(() => expect(pending).toHaveLength(1))
    pending[0]?.()
    // 読み込み中の見出しも識別子なので, 読み終えてから確かめる
    await waitFor(() => expect(screen.queryByText('読み込み中')).toBeNull())
    expect(screen.getByRole('heading', { level: 1, name: 'n1' })).toBeInTheDocument()
    expect(bundleProblem).not.toHaveBeenCalled()
    expect(screen.queryByText('問題を読んでいます…')).toBeNull()
  })

  it('作るときに選んだ問題をつなげなかった理由を、作った直後の推論パッケージの画面で通知する', async () => {
    renderPage('n1', [bundles.n1 as Bundle], {
      problemNote: 'この推論パッケージは問題を使わないので、つないでいません。',
    })
    await waitFor(() => expect(pending).toHaveLength(1))
    pending[0]?.()
    expect(
      await screen.findByText(
        /選んだ問題につながずに作りました: この推論パッケージは問題を使わない/,
      ),
    ).toBeInTheDocument()
  })

  it('推論パッケージを読めないときは、エラーの下に保存場所を出す', async () => {
    renderPage('e1', [bundles.e1 as Bundle])
    await waitFor(() => expect(pending).toHaveLength(1))
    pending[0]?.()
    expect(
      await screen.findByText(/推論パッケージを読めません: model.pt が無い/),
    ).toBeInTheDocument()
    expect(screen.getByText('/bundles/e1')).toBeInTheDocument()
  })
})
