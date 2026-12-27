import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Bundle, Description, ProblemState, Result, TestSplit } from '../../api/types'
import { BundlePage } from './BundlePage'

// 実験から登録した表の分類の推論パッケージ (describe_bundle の値)
const description = {
  path: '/project/outputs/churn/2026-11-28/10-00-00/inference',
  name: '解約',
  created_at: null,
  kind: 'table',
  task: 'classification',
  target: 'label',
  classes: ['続く', '解約'],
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

const bundle: Bundle = {
  id: 'b1',
  name: '解約',
  path: description.path,
  managed: false,
  added_at: '2026-01-01T00:00:00',
  ok: true,
  error: null,
  description,
  uses_problem: false,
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

const found: TestSplit = {
  split: 'test',
  dataset: '/project/data/dataset',
  rows: 30,
  state: 'same',
  experiment: '/project/outputs/churn/2026-11-28/10-00-00',
  reason: null,
}

// 返す分割 (テストごとに差し替える) と, 推論に送った中身
let shownSplit: TestSplit = found
// 分割を返すのを待たせるときの約束 (null なら shownSplit をすぐ返す)
let waitingSplit: Promise<TestSplit> | null = null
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
      testSplit: () => waitingSplit ?? Promise.resolve(shownSplit),
      predict: (id: string, body: Record<string, unknown>) => predict(id, body),
    },
  }),
)

/** 推論パッケージの画面を描く関数 (state は移ってきたときの状態) */
function show(state: unknown = null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[{ pathname: '/bundles/b1', state }]}>
        <Routes>
          <Route path="/bundles/:id" element={<BundlePage />} />
          <Route path="/results/:id" element={<p>結果の画面</p>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('元のデータセットのテスト用の分割', () => {
  beforeEach(() => {
    shownSplit = found
    waitingSplit = null
    predict.mockClear()
  })

  it('選ぶと場所の欄の代わりに分割を出し、名前だけを送って推論する', async () => {
    show()
    const choice = await screen.findByRole('radio', { name: '元のデータセットのテスト用の分割' })
    fireEvent.click(choice)
    const section = screen.getByRole('region', { name: 'テスト用の分割' })
    expect(section).toHaveTextContent('(30 行)')
    expect(section).toHaveTextContent('/project/data/dataset')
    expect(section).toHaveTextContent('学習に使わなかった行を')
    expect(section).not.toHaveTextContent('書き出し直されている')
    expect(screen.queryByLabelText(/推論するデータ \(/)).toBeNull()

    fireEvent.click(screen.getByRole('button', { name: '推論する' }))
    expect(await screen.findByText('結果の画面')).toBeInTheDocument()
    expect(predict).toHaveBeenCalledTimes(1)
    const body = predict.mock.calls[0]?.[1] ?? {}
    expect(body.split).toBe('test')
    expect(body).not.toHaveProperty('source')
    expect(body).not.toHaveProperty('dataset')
  })

  it('つないだ問題の名前を読めなければ、識別子を書かずに「選んだ問題」とだけ書く', async () => {
    show({ problemLinked: true, problemName: null, autoRegistered: true })
    expect(await screen.findByText(/^選んだ問題につなぎました。/)).toBeInTheDocument()
  })

  it('ML-Studio から開いて登録した直後は、分割を選んだ状態で開き、ファイルに選び直せる', async () => {
    show({ problemLinked: true, problemName: '解約の予測', autoRegistered: true })
    expect(await screen.findByRole('region', { name: 'テスト用の分割' })).toBeInTheDocument()
    expect(screen.getByText(/^選んだ問題「解約の予測」につなぎました。/)).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: '元のデータセットのテスト用の分割' })).toBeChecked()
    expect(screen.getByText(/学習した最も新しい実験/)).toBeInTheDocument()
    fireEvent.click(screen.getByRole('radio', { name: /ファイル/ }))
    expect(screen.queryByRole('region', { name: 'テスト用の分割' })).toBeNull()
  })

  it('登録した直後でなくても、分割を見つければ分割を選んだ状態で開く', async () => {
    show()
    expect(await screen.findByRole('region', { name: 'テスト用の分割' })).toBeInTheDocument()
    expect(screen.getByRole('radio', { name: '元のデータセットのテスト用の分割' })).toBeChecked()
    expect(screen.queryByLabelText(/推論するデータ \(/)).toBeNull()
  })

  it('学習の後に書き出し直した分割は既定にせず、選ぶと学習に使った行が混ざりうることを伝える', async () => {
    shownSplit = { ...found, state: 'changed' }
    show()
    const choice = await screen.findByRole('radio', { name: '元のデータセットのテスト用の分割' })
    expect(choice).not.toBeChecked()
    expect(screen.getByLabelText(/推論するデータ \(/)).toBeInTheDocument()
    fireEvent.click(choice)
    const section = screen.getByRole('region', { name: 'テスト用の分割' })
    expect(section).toHaveTextContent('学習の後にデータセットが書き出し直されている。')
    expect(section).toHaveTextContent('今のデータセットで学習し直す。')
    expect(section).not.toHaveTextContent('学習に使わなかった行')
  })

  it('学習に使った行の記録が無ければ、学習に使わなかった行とは言わない', async () => {
    shownSplit = { ...found, state: 'unknown' }
    show()
    const section = await screen.findByRole('region', { name: 'テスト用の分割' })
    expect(section).toHaveTextContent('テスト用に分けた行を')
    expect(section).not.toHaveTextContent('学習に使わなかった行')
    expect(section).not.toHaveTextContent('書き出し直されている')
  })

  it('分割を見つける前にファイルを書き始めたら、見つけた後もファイルのまま', async () => {
    let answer: (split: TestSplit) => void = () => {}
    waitingSplit = new Promise<TestSplit>((resolve) => {
      answer = resolve
    })
    show()
    const field = await screen.findByLabelText(/推論するデータ \(/)
    fireEvent.change(field, { target: { value: '/data/new.csv' } })
    answer(found)
    const choice = await screen.findByRole('radio', { name: '元のデータセットのテスト用の分割' })
    expect(choice).not.toBeChecked()
    expect(screen.getByLabelText(/推論するデータ \(/)).toHaveValue('/data/new.csv')
  })

  it('見つからない実験の推論パッケージは、選び方を出さずに理由を添える', async () => {
    shownSplit = {
      ...found,
      split: null,
      dataset: null,
      rows: null,
      state: null,
      reason: '学習のデータセットにテスト用の分割がありません',
    }
    show()
    expect(
      await screen.findByText(/テスト用の分割は選べない: 学習のデータセットにテスト用の分割/),
    ).toBeInTheDocument()
    expect(screen.queryByRole('radio', { name: '元のデータセットのテスト用の分割' })).toBeNull()
    expect(screen.getByLabelText(/推論するデータ \(/)).toBeInTheDocument()
  })
})
