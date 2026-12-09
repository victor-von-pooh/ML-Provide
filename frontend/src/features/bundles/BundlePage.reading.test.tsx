import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type {
  Bundle,
  Description,
  FileReading,
  ProblemState,
  Result,
  ShapeOptions,
  TestSplit,
} from '../../api/types'
import { BundlePage } from './BundlePage'

// 推論パッケージ 1 つの画面で, 読み方を決めて推論すると options を送り, 分割と文のときは送らない

/** 表の分類の推論パッケージの説明 (readable はテストごとに替える) */
function describedAs(kind: string, readable: boolean): Description {
  return {
    path: '/project/outputs/rain/2026-12-08/10-00-00/inference',
    name: '傘',
    created_at: null,
    kind,
    task: 'classification',
    target: 'label',
    classes: ['要らない', '要る'],
    features: [],
    text_column: kind === 'text' ? 'text' : null,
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
    readable,
  } as unknown as Description
}

let bundle: Bundle

const problem: ProblemState = {
  path: null,
  linked: null,
  error: null,
  hint: null,
  hint_note: null,
  problem_id: null,
  hint_project: false,
}

const split: TestSplit = {
  split: 'test',
  dataset: '/project/data/dataset',
  rows: 30,
  experiment: '/project/outputs/rain/2026-12-08/10-00-00',
  reason: null,
}

// 気象庁の CSV の形のファイル. 学習のときの読み方では読めず, 案の列に名前 humidity を付けると読める
const failed: FileReading = {
  recorded: {},
  shape: {
    rows: [['ダウンロードした時刻'], [], ['平均湿度(％)'], ['77.9']],
    options: { header_row: 2, data_start: 3, columns: [0], names: ['平均湿度(％)'] },
    columns: [{ position: 0, header: '平均湿度(％)', note: '', values: ['77.9'], used: true }],
    needed: true,
  },
  needs: [{ column: 'humidity', parts: [] }],
  answers: [],
  error: 'jma.csv を表として読めません。',
  part: null,
  by_reading: true,
  columns: [],
  rows: 0,
  missing: [],
  columns_known: true,
}

const bundleReading = vi.fn(
  async (_id: string, body: { options?: ShapeOptions }): Promise<FileReading> => {
    if (!body.options) return failed
    const names = body.options.names ?? []
    return {
      ...failed,
      error: null,
      by_reading: false,
      columns: names,
      rows: 30,
      missing: names.includes('humidity') ? [] : ['humidity'],
    }
  },
)
const predict = vi.fn((_id: string, _body: Record<string, unknown>) =>
  Promise.resolve({ id: 'r1' } as Result),
)

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      bundle: () => Promise.resolve(bundle),
      results: () => Promise.resolve([]),
      bundleProblem: () => Promise.resolve(problem),
      info: () => new Promise(() => {}),
      testSplit: () => Promise.resolve(split),
      bundleReading: (id: string, body: { options?: ShapeOptions }) => bundleReading(id, body),
      predict: (id: string, body: Record<string, unknown>) => predict(id, body),
    },
  }),
)

/** 推論パッケージの画面を描く関数 */
function show(kind: string, readable: boolean) {
  const description = describedAs(kind, readable)
  bundle = {
    id: 'b1',
    name: '傘',
    path: description.path,
    managed: false,
    added_at: '2026-01-01T00:00:00',
    ok: true,
    error: null,
    description,
    uses_problem: false,
  }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/bundles/b1']}>
        <Routes>
          <Route path="/bundles/:id" element={<BundlePage />} />
          <Route path="/results/:id" element={<p>結果の画面</p>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('推論パッケージ 1 つの画面の読み方', () => {
  beforeEach(() => {
    predict.mockClear()
    bundleReading.mockClear()
  })

  it('読み方を決めて推論すると options を送り、テスト用の分割では送らない', async () => {
    show('table', true)
    fireEvent.change(await screen.findByLabelText(/^推論するデータ \(/), {
      target: { value: '/data/jma.csv' },
    })
    expect(
      await screen.findByText(
        /^学習のときの読み方では、jma\.csv を表として読めません。下の欄に/,
        undefined,
        { timeout: 5000 },
      ),
    ).toBeInTheDocument()
    expect(bundleReading).toHaveBeenCalledWith('b1', {
      source: '/data/jma.csv',
      options: undefined,
    })
    const run = screen.getByRole('button', { name: '推論する' })
    expect(run).toBeDisabled()

    fireEvent.change(screen.getByLabelText('左から 1 列目 (平均湿度(％)) の推論で使う名前'), {
      target: { value: 'humidity' },
    })
    expect(
      await screen.findByText('この読み方で、1 列、30 行を読めます。', undefined, {
        timeout: 5000,
      }),
    ).toBeInTheDocument()
    await waitFor(() => expect(run).toBeEnabled(), { timeout: 5000 })
    fireEvent.click(run)
    expect(await screen.findByText('結果の画面', undefined, { timeout: 5000 })).toBeInTheDocument()
    expect(predict).toHaveBeenCalledTimes(1)
    const body = predict.mock.calls[0]?.[1] ?? {}
    expect(body.source).toBe('/data/jma.csv')
    expect(body.options).toEqual({
      header_row: 2,
      data_start: 3,
      columns: [0],
      names: ['humidity'],
      headers: [],
      header: null,
    })
  }, 15_000)

  it('テスト用の分割を選ぶと、欄を出さず options も送らない', async () => {
    show('table', true)
    fireEvent.change(await screen.findByLabelText(/^推論するデータ \(/), {
      target: { value: '/data/jma.csv' },
    })
    expect(await screen.findByRole('heading', { name: '読み方を決める' })).toBeInTheDocument()
    fireEvent.click(screen.getByRole('radio', { name: '元のデータセットのテスト用の分割' }))
    expect(screen.queryByRole('heading', { name: '読み方を決める' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: '推論する' }))
    expect(await screen.findByText('結果の画面', undefined, { timeout: 5000 })).toBeInTheDocument()
    const body = predict.mock.calls[0]?.[1] ?? {}
    expect(body.split).toBe('test')
    expect(body).not.toHaveProperty('options')
  }, 15_000)

  // 文の推論パッケージは, サーバでは readable が偽になる. ここでは readable を真にして, 欄を出すか
  // と options を送るかが, 推論するデータのモード (ファイルか文か) で切り替わることだけを見る
  it('文を書いて推論するときは、欄を出さず options も送らない', async () => {
    show('text', true)
    fireEvent.click(await screen.findByRole('radio', { name: '文を書く' }))
    fireEvent.change(screen.getByLabelText(/^推論する文/), { target: { value: '雨が降りそう' } })
    expect(screen.queryByRole('heading', { name: '読み方を決める' })).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: '推論する' }))
    expect(await screen.findByText('結果の画面', undefined, { timeout: 5000 })).toBeInTheDocument()
    const body = predict.mock.calls[0]?.[1] ?? {}
    expect(body.texts).toEqual(['雨が降りそう'])
    expect(body).not.toHaveProperty('options')
    expect(bundleReading).not.toHaveBeenCalled()
  }, 15_000)

  it('サーバが readable を偽にした推論パッケージは、欄を出さず確認もしない', async () => {
    show('table', false)
    fireEvent.change(await screen.findByLabelText(/^推論するデータ \(/), {
      target: { value: '/data/new.csv' },
    })
    fireEvent.click(screen.getByRole('button', { name: '推論する' }))
    expect(await screen.findByText('結果の画面', undefined, { timeout: 5000 })).toBeInTheDocument()
    expect(screen.queryByRole('heading', { name: '読み方を決める' })).toBeNull()
    expect(bundleReading).not.toHaveBeenCalled()
    expect(predict.mock.calls[0]?.[1]).not.toHaveProperty('options')
  }, 15_000)
})
