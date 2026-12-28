import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'

import type { AnswerRun } from '../../api/types'
import { StageContext } from '../../lib/stage'
import { AnswersView } from './AnswersView'
import { BundlesPage } from './BundlesPage'

const DONE: AnswerRun = {
  experiment: 'compose/2026-01-01/10-00-00',
  modified: '2026-01-01T10:00:00+09:00',
  finished: true,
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

test('学習の結果がまだ無ければ学習の段階へ送る', () => {
  show(<AnswersView project="0123456789ab" runs={[]} />)

  fireEvent.click(screen.getByRole('button', { name: /の段階へ/ }))
  expect(stage.onStageChange).toHaveBeenCalledWith('train')
})

test('求めた値が答えの問題では、推論パッケージの代わりに答えを出す', async () => {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      const body = url.includes('/answers?')
        ? { solved: true, runs: [DONE] }
        : url.includes('/progress')
          ? { state: 'done', summary: '', back: null, next: null }
          : []
      return new Response(JSON.stringify(body))
    }),
  )
  show(<BundlesPage />)

  expect(await screen.findByRole('region', { name: '置き場所' })).toBeInTheDocument()
  expect(screen.queryByRole('region', { name: '推論パッケージ' })).not.toBeInTheDocument()
})
