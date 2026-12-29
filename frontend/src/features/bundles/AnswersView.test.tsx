import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { AnswerRun } from '../../api/types'
import { StageContext } from '../../lib/stage'
import { AnswersView } from './AnswersView'
import { BundlesPage } from './BundlesPage'

const DONE: AnswerRun = {
  experiment: 'compose/2026-01-01/10-00-00',
  modified: '2026-01-01T10:00:00+09:00',
  finished: true,
  changed: false,
  variant: false,
  unusable: null,
  tables: [
    {
      key: 'solution_x',
      title: '置き場所',
      columns: ['倉庫', '横'],
      total: 30,
      rows: [['東', '1.5']],
    },
  ],
}

const RUNNING: AnswerRun = {
  experiment: 'compose/2026-01-01/11-00-00',
  modified: '2026-01-01T11:00:00+09:00',
  finished: false,
  changed: false,
  variant: false,
  unusable: '学習がまだ終わっていません。',
  tables: [],
}

const stage = {
  project: '0123456789ab',
  onProjectChange: vi.fn(),
  embedded: true,
  onProgressChange: vi.fn(),
  onStageChange: vi.fn(),
}

function show(element: React.ReactNode) {
  render(
    <QueryClientProvider
      client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}
    >
      <StageContext.Provider value={stage}>
        <MemoryRouter>{element}</MemoryRouter>
      </StageContext.Provider>
    </QueryClientProvider>,
  )
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

test('最後まで終わった一番新しい実験の表と受け取り先を出し、ほかの実験も選べる', () => {
  show(<AnswersView project="0123456789ab" runs={[RUNNING, DONE]} />)

  expect(screen.getByRole('columnheader', { name: '倉庫' })).toBeInTheDocument()
  expect(screen.getByText('全 30 行のうち、先頭の 1 行。')).toBeInTheDocument()
  expect(screen.getByText('これより新しい実験は、まだ終わっていない。')).toBeInTheDocument()
  const link = screen.getByRole('link', { name: '置き場所を CSV でダウンロード' })
  expect(link.getAttribute('href')).toContain('table=solution_x')

  const select = screen.getByRole<HTMLSelectElement>('combobox', { name: 'どの実験の答えか' })
  fireEvent.change(select, { target: { value: select.options[0]?.value } })
  expect(screen.getByRole('status')).toHaveTextContent('学習がまだ終わっていません。')
  expect(screen.queryByRole('table')).not.toBeInTheDocument()
})

test('問題の式か数が変わっていれば、書き出し直して学習するように伝える', () => {
  const reason = 'この答えを出した後に、問題の式か数が変わっています。'
  show(<AnswersView project="0123456789ab" runs={[{ ...DONE, changed: true, unusable: reason }]} />)

  expect(screen.getByRole('status')).toHaveTextContent(reason)
  expect(screen.getByText(/学習のコードを書き出し直して/)).toBeInTheDocument()
})

test('数を変えて試した実験は初めに出さず、選ぶと何を変えたかを出す', () => {
  const reason = '問題と違う数で解いた答えです (予算: 100 → 120)。'
  const tried = { ...DONE, modified: RUNNING.modified, variant: true, unusable: reason }
  show(<AnswersView project="0123456789ab" runs={[tried, DONE]} />)

  const select = screen.getByRole<HTMLSelectElement>('combobox', { name: 'どの実験の答えか' })
  expect(screen.getByRole('status')).toHaveTextContent('守る条件を破っている値はない')
  fireEvent.change(select, { target: { value: select.options[0]?.value } })
  expect(screen.getByRole('status')).toHaveTextContent(reason)
})

test('学習の結果がまだ無ければ学習の段階へ送る', () => {
  show(<AnswersView project="0123456789ab" runs={[]} />)

  fireEvent.click(screen.getByRole('button', { name: /の段階へ/ }))
  expect(stage.onStageChange).toHaveBeenCalledWith('train')
})

/** 一覧の画面の問い合わせに, 答えと実験を差し替えて返す */
function serve(answers: object, state = 'done', rows: object[] = []) {
  const fetched = vi.fn(async (input: RequestInfo | URL) => {
    const url = String(input)
    const body = url.includes('/answers?')
      ? { solved: true, bundled: false, uses: false, makes: false, runs: [DONE], ...answers }
      : url.includes('/progress')
        ? { state, summary: '', back: null, next: state === 'none' ? { path: null } : null }
        : url.endsWith('/bundle')
          ? { bundle: { id: 'b1', name: '輪' }, created: true, chained: false }
          : url.includes('/experiments')
            ? { problems: '/problems', projects: 1, truncated: false, experiments: rows }
            : []
    return new Response(JSON.stringify(body))
  })
  vi.stubGlobal('fetch', fetched)
  return fetched
}

test('求めた値が答えの問題では、推論パッケージの代わりに答えを出す', async () => {
  serve({})
  show(<BundlesPage />)

  expect(await screen.findByRole('region', { name: '置き場所' })).toBeInTheDocument()
  expect(screen.queryByRole('region', { name: '推論パッケージ' })).not.toBeInTheDocument()
})

test('求めた値から新しい入力での値も計算する問題では、推論パッケージの一覧と答えを並べる', async () => {
  const unusable = '守る条件を破っている値があります。'
  serve({ bundled: true, uses: true, makes: true, runs: [{ ...DONE, unusable }] })
  show(<BundlesPage />)

  expect(await screen.findByRole('region', { name: '置き場所' })).toBeInTheDocument()
  expect(screen.getByRole('region', { name: '推論パッケージ' })).toBeInTheDocument()
  // 推論パッケージが無い理由の案内のボタンだけを緑にする
  const name = '学習・評価の段階へ'
  await waitFor(() => expect(screen.getAllByRole('button', { name })).toHaveLength(2))
  const greens = screen
    .getAllByRole('button', { name })
    .map((button) => button.className.includes('bg-primary-bg'))
  expect(greens).toEqual([true, false])
})

test('学習の結果が無ければ、学習へ送る案内を 1 つだけ出す', async () => {
  serve({ bundled: true, uses: true, makes: true, runs: [] }, 'blocked')
  show(<BundlesPage />)

  expect(await screen.findAllByRole('button', { name: '学習・評価の段階へ' })).toHaveLength(1)
  expect(screen.queryByText(/学習の結果がまだない/)).not.toBeInTheDocument()
})

test('推論パッケージを自動で登録しても、答えの表がある画面から移らない', async () => {
  const fetched = serve({ bundled: true, uses: true, makes: true }, 'none')
  show(
    <Routes>
      <Route path="/" element={<BundlesPage />} />
      <Route path="/bundles/:id" element={<p>推論パッケージの画面</p>} />
    </Routes>,
  )

  await waitFor(() =>
    expect(fetched.mock.calls.some(([input]) => String(input).endsWith('/bundle'))).toBe(true),
  )
  expect(await screen.findByRole('region', { name: '置き場所' })).toBeInTheDocument()
  await waitFor(() => expect(stage.onProgressChange).toHaveBeenCalled())
  expect(screen.queryByText('推論パッケージの画面')).not.toBeInTheDocument()
})
