import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'

import type { Bundle, Description } from '../../api/types'
import { BundlesPage } from './BundlesPage'

// 空の一覧で見本を入れると足し方が閉じ, 押したボタンが消える. focus を「推論パッケージを足す」へ
// 移し, 入れたことを status で伝える

/** 目的の列が label の表の分類の説明 */
const DESCRIPTION = {
  path: '/bundles/x',
  name: 'x',
  created_at: null,
  kind: 'table',
  task: 'classification',
  target: 'label',
  classes: ['関係しない', '関係する'],
  features: [],
  text_column: null,
  reading: { loader: 'csv', options: {} },
  steps: [],
  item_steps: [],
  model: { name: 'm', inputs: {}, output: null, kind: 'logits' },
  run: { path: '/run', monitor: 'valid/loss', best_value: 0.058, best_epoch: 15 },
  conclusion: {},
  check: null,
  notes: [],
  format_version: 3,
  role: 'predict',
  output: { form: 'class' },
  column_output: true,
  target_info: { kind: 'column' },
  items: null,
  readable: true,
} as unknown as Description

/** 見本を入れる前は空で, 入れた後は 1 つ */
const SAMPLE: Bundle = {
  id: 's',
  name: '見本: 解約の予測 (表の分類)',
  path: '/bundles/s',
  managed: true,
  added_at: '2026-12-13T06:34:00',
  ok: true,
  error: null,
  description: DESCRIPTION,
}
const store: { bundles: Bundle[] } = { bundles: [] }

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      info: () => Promise.resolve({ ready_libraries: [], procedures: [] }),
      bundles: () => Promise.resolve(store.bundles),
      addSamples: () => {
        store.bundles = [SAMPLE]
        return Promise.resolve([SAMPLE])
      },
      chains: () => Promise.resolve([]),
      results: () => Promise.resolve([]),
      policies: () => Promise.resolve([]),
      policyResults: () => Promise.resolve([]),
      progress: () => Promise.resolve(null),
      // ダイアログの一覧は読み終えなくてよい (開いたことだけを見る)
      experiments: () => new Promise(() => {}),
    },
  }),
)

it('空の一覧で見本を入れると, 足し方を閉じて「推論パッケージを足す」に focus を移し, 入れたことを伝える', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <BundlesPage />
      </MemoryRouter>
    </QueryClientProvider>,
  )
  const add = await screen.findByRole('button', { name: '推論パッケージを足す' })
  expect(add).toHaveAttribute('aria-expanded', 'true')
  const sample = screen.getByRole('button', { name: '見本の推論パッケージを入れる' })
  sample.focus()
  fireEvent.click(sample)
  expect(
    await screen.findByRole('link', { name: '見本: 解約の予測 (表の分類)' }),
  ).toBeInTheDocument()
  expect(screen.getByRole('status')).toHaveTextContent('見本の推論パッケージを 1 個入れた。')
  await waitFor(() => expect(add).toHaveFocus())
  expect(add).toHaveAttribute('aria-expanded', 'false')
})

/** 今の URL の検索の部分 (add を外したかを見る) */
function Search() {
  return <p data-testid="search">{useLocation().search}</p>
}

it('URL の add=experiments で, 足し方を開いて実験の一覧のダイアログを開き, add を外す', async () => {
  // jsdom はダイアログを開けないので, 開いた目印だけを付ける
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.open = true
  }
  // 推論パッケージがあると足し方は閉じている
  store.bundles = [SAMPLE]
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/?project=p&add=experiments']}>
        <BundlesPage />
        <Search />
      </MemoryRouter>
    </QueryClientProvider>,
  )
  expect(await screen.findByRole('dialog', { name: '実験の一覧から登録' })).toBeInTheDocument()
  // 足し方のボタンは一覧を読んでから出る
  expect(await screen.findByRole('button', { name: '推論パッケージを足す' })).toHaveAttribute(
    'aria-expanded',
    'true',
  )
  // ほかの引数は残す
  await waitFor(() => expect(screen.getByTestId('search')).toHaveTextContent(/^\?project=p$/))
})
