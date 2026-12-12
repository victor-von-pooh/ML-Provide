import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'

import type { Bundle, Description } from '../../api/types'
import { BundlesPage } from './BundlesPage'

// 推論パッケージの一覧の行: 1 行目は名前 (既定の名前は型の名前で出す), 2 行目は種類, 学習の結果,
// 登録の時刻. 行の全体を押せる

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

/** 名前と登録の日時だけ違う推論パッケージ */
function bundle(id: string, name: string, added: string): Bundle {
  return {
    id,
    name,
    path: `/bundles/${id}`,
    managed: true,
    added_at: added,
    ok: true,
    error: null,
    description: DESCRIPTION,
  }
}

const BUNDLES: Bundle[] = [
  bundle('a', 'label_classification', '2026-12-09T10:05:00'),
  bundle('b', '解約の推論パッケージ', '2026-12-10T21:30:00'),
  bundle('c', '論文を見分ける (label_classification/2026-12-10/22-51-29)', '2026-12-10T22:52:00'),
  bundle('d', '売上_regression', '2026-12-10T21:40:00'),
]

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      info: () => Promise.resolve({ ready_libraries: [], procedures: [] }),
      bundles: () => Promise.resolve(BUNDLES),
      results: () => Promise.resolve([]),
      policies: () => Promise.resolve([]),
      policyResults: () => Promise.resolve([]),
      progress: () => Promise.resolve(null),
    },
  }),
)

it('行の全体を 1 つのリンクにし, 1 行目に名前, 2 行目に種類と学習の結果と登録の時刻を出す', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <BundlesPage />
      </MemoryRouter>
    </QueryClientProvider>,
  )
  const list = await screen.findByRole('list', { name: '登録した推論パッケージ' })
  const rows = within(list).getAllByRole('listitem')
  // 行の全体が 1 つのリンクで, 名前は 1 行目だけ
  const links = rows.map((row) => within(row).getByRole('link'))
  expect(links).toHaveLength(4)
  const names = links.map(
    (link) => document.getElementById(link.getAttribute('aria-labelledby') ?? '')?.textContent,
  )
  expect(names).toContain('分類の推論パッケージ')
  // ユーザーが付けた名前はそのまま
  expect(names).toContain('解約の推論パッケージ')
  expect(names).toContain('論文を見分ける (2026/12/10 22:51 に学習した分類)')
  expect(names).toContain('売上_regression')
  // 言い換えた名前は元の名前を title に残し, 推論パッケージの画面へのリンクにする
  const plain = within(list).getByRole('link', { name: '分類の推論パッケージ' })
  expect(plain).toHaveAttribute('title', 'label_classification')
  expect(plain).toHaveAttribute('href', '/bundles/a')
  // 2 行目は「種類 ・ 学習の結果 ・ 登録の時刻」で, リンクの説明として読む
  expect(plain).toHaveAccessibleDescription(
    '表の分類 (関係しない、関係する) ・ 検証用の loss 0.058 (エポック 15) ・ 2026/12/09 10:05 に登録',
  )
  // 足し方は「推論パッケージを足す」の 1 つにまとめ, 一覧があれば閉じておく
  const add = screen.getByRole('button', { name: '推論パッケージを足す' })
  expect(add).toHaveAttribute('aria-expanded', 'false')
  expect(screen.queryByRole('button', { name: '実験の一覧から登録' })).toBeNull()
})

it('学習の結果がある行の 2 行目は「種類 ・ 検証用の loss … (エポック …) ・ 時刻 に登録」', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <BundlesPage />
      </MemoryRouter>
    </QueryClientProvider>,
  )
  const row = await screen.findByRole('link', { name: '解約の推論パッケージ' })
  expect(row).toHaveAccessibleDescription(
    '表の分類 (関係しない、関係する) ・ 検証用の loss 0.058 (エポック 15) ・ 2026/12/10 21:30 に登録',
  )
})
