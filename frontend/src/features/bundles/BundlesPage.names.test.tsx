import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'

import type { Bundle, Description } from '../../api/types'
import { BundlesPage } from './BundlesPage'

// 推論パッケージの一覧の名前の列: 既定の名前は型の名前で出し, 問題の分からない既定の名前だけに
// 登録した日時を添える. ユーザーが付けた名前には添えない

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

it('既定の名前だけに登録の日時を添え, ユーザーが付けた名前と日時を含む名前には添えない', async () => {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <BundlesPage />
      </MemoryRouter>
    </QueryClientProvider>,
  )
  const table = await screen.findByRole('table', { name: '登録した推論パッケージ' })
  const rows = within(table).getAllByRole('row').slice(1)
  const names = rows.map((row) => within(row).getByRole('rowheader').textContent)
  expect(names).toContain('分類の推論パッケージ2026/12/09 10:05 に登録')
  // ユーザーが付けた「…の推論パッケージ」には日時を添えない
  expect(names).toContain('解約の推論パッケージ')
  // 学習の日時を含む名前に, 登録の日時を重ねない
  expect(names).toContain('論文を見分ける (2026/12/10 22:51 に学習した分類)')
  expect(names).toContain('売上_regression')
  // 言い換えた名前は元の名前を title に残す
  expect(within(table).getByRole('link', { name: '分類の推論パッケージ' })).toHaveAttribute(
    'title',
    'label_classification',
  )
  // 学習の結果と種類の並びも日本語の画面の文
  expect(rows[0]).toHaveTextContent('検証用の loss 0.058 (エポック 15)')
  expect(rows[0]).toHaveTextContent('関係しない、関係する')
})
