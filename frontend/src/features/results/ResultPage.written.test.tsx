import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes, useLocation } from 'react-router'

import type { Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

// モデルが書いた文を, 欄を開かなくても渡した文と並べて読めること

const brief = {
  decided: '6 件に返事を書きました。',
  verdict: 'unknown',
  level: 'unknown',
  reason: '良い文は 1 つとは限らないので、正解の文とは比べていません。',
  next: '渡した文と返事を並べて読み、そのまま使えるかを人が確認してください。',
  points: ['良い文は 1 つとは限らないので、正解の文とは比べていません。'],
  headline: '6 件に返事を書いた',
  headline_note: null,
}

/** 問い合わせに返事を書いた結果 (7 件のうち 1 件は空の文) */
const replies = {
  id: 'r1',
  bundle: { name: '店の返事', path: '/bundles/made', target: null },
  bundle_id: 'a1',
  source: 'asks.csv',
  created_at: '2026-01-01T00:00:00',
  task: '',
  rules: {},
  summary: { rows: 7, predicted: 6, skipped: 1 },
  sentences: ['7 件のうち 6 件を推論。'],
  overall_count: 1,
  columns: ['question', 'status', 'reason', 'prediction', 'cut', 'decision'],
  input_columns: [],
  kind: 'text',
  role: 'generate',
  output_form: 'text',
  column_output: false,
  artifacts: null,
  table_columns: null,
  written: { given: 'question', file: false, truth: null, way: 'reply', limit: 128, cut: 1 },
  brief,
} as unknown as Result

/** 結果の行. 3 件目は会話を渡し, 2 件目は空で, 1 件目は途中で切れた */
const asked = Array.from({ length: 7 }, (_, index) => ({
  index,
  question: index === 1 ? null : index === 2 ? "[{'role': 'user'}]" : `Question ${index}`,
  status: index === 1 ? 'skipped' : 'ok',
  reason: index === 1 ? '文が空です。' : '',
  prediction: index === 1 ? null : `Reply ${index}`,
  cut: index === 1 ? null : index === 0,
  decision: '',
}))

const talks = asked.map((_, index) =>
  index === 2
    ? [
        { role: 'user', content: 'My lamp is broken.' },
        { role: 'assistant', content: 'Sorry.' },
        { role: 'user', content: 'Can I return it?' },
      ]
    : null,
)

let shown = replies
let registered = false

/** 移った画面に渡した値を, そのまま出す */
function Arrived() {
  return <p>{JSON.stringify(useLocation().state)}</p>
}

const rows = vi.hoisted(() => vi.fn())

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(shown),
      bundle: () => (registered ? Promise.resolve({}) : Promise.reject(new Error('無い'))),
      rows,
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

/** 結果の画面を描く (たたむ欄は閉じたまま. alive は推論パッケージの登録が残っているか) */
function show(
  result: Result,
  table: Rows['rows'],
  said: Rows['talks'] = null,
  alive: boolean = false,
) {
  shown = result
  registered = alive
  rows.mockImplementation((_id: string, { offset, limit }: { offset: number; limit: number }) =>
    Promise.resolve({
      total: table.length,
      offset,
      columns: ['index', ...(result.columns ?? [])],
      rows: table.slice(offset, offset + limit),
      talks: said && said.slice(offset, offset + limit),
    } as Rows),
  )
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/results/r1']}>
        <Routes>
          <Route path="/results/:id" element={<ResultPage />} />
          <Route path="/bundles/:id" element={<Arrived />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

/** 並べた件ごとの, 文字の並び */
function lines(card: HTMLElement): string[] {
  return within(within(card).getAllByRole('list')[0]!)
    .getAllByRole('term')
    .map((term) => `${term.textContent}: ${term.nextElementSibling?.textContent}`)
}

test('渡した文と返事を、欄を開かなくても結論のすぐ下に並べる', async () => {
  show(replies, asked, talks)
  const card = await screen.findByRole('region', { name: '渡した文と返事' })
  const conclusion = screen.getByText('6 件に返事を書いた')
  const write = screen.getByRole('button', { name: '1 枚に書き出す' })
  expect(conclusion.compareDocumentPosition(card)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
  expect(card.compareDocumentPosition(write)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)

  // 途中で切れた印と, 書かなかった理由と, 会話の発言を, その件に出す
  expect(lines(card)).toEqual([
    '渡した文: Question 0',
    '返事途中で切れた: Reply 0',
    '渡した文: (空)',
    '返事: 書かなかった。文が空です。',
    '渡した文: ユーザーMy lamp is broken.モデルSorry.ユーザーCan I return it?',
    '返事: Reply 2',
    '渡した文: Question 3',
    '返事: Reply 3',
    '渡した文: Question 4',
    '返事: Reply 4',
  ])
})

test.each([
  ['reply', '渡した文と返事', '返事の中身'],
  ['continue', '渡した文と続き', '書いた文の中身'],
] as const)(
  '書いた文の中身を確かめていないことを、題のすぐ下でいつも伝える (%s)',
  async (way, title, head) => {
    show({ ...replies, written: { ...replies.written!, way, device: 'mps' } }, asked, talks)
    const card = await screen.findByRole('region', { name: title })
    const note = within(card).getByText(
      `${head} (値段、日付、在庫など) が正しいかは、確かめていません。学習したデータにも渡した文にも無いことを、本当のように書くことがあります。人に渡す前に、読んで確かめてください。`,
    )
    const next = within(card).getByText('GPU (mps) で計算した。')
    expect(note.compareDocumentPosition(next)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
  },
)

test('5 件より多ければ、次の件へ順に送って読める', async () => {
  show(replies, asked, talks)
  const card = await screen.findByRole('region', { name: '渡した文と返事' })
  expect(within(card).getByText('7 件中 1–5 件目')).toBeInTheDocument()
  expect(within(card).getByRole('button', { name: '前の 5 件' })).toBeDisabled()

  fireEvent.click(within(card).getByRole('button', { name: '次の 5 件' }))
  expect(await within(card).findByText('7 件中 6–7 件目')).toBeInTheDocument()
  expect(lines(card)).toEqual([
    '渡した文: Question 5',
    '返事: Reply 5',
    '渡した文: Question 6',
    '返事: Reply 6',
  ])
  expect(within(card).getByRole('button', { name: '次の 5 件' })).toBeDisabled()
})

test('長い文は先頭だけを見せ、押すと全て読める', async () => {
  const long = `${'a'.repeat(600)}終わり`
  show(replies, [{ ...asked[0]!, question: long }])
  const card = await screen.findByRole('region', { name: '渡した文と返事' })
  expect(within(card).queryByText(/終わり/)).toBeNull()
  // 1 件だけなら, 件の番号と, 件を送るボタンは要らない
  expect(within(card).queryByText('#0')).toBeNull()
  expect(within(card).queryByRole('button', { name: '次の 5 件' })).toBeNull()
  fireEvent.click(within(card).getByRole('button', { name: '全て読む (603 文字)' }))
  expect(within(card).getByText(long)).toBeInTheDocument()
})

test.each([
  ['mps', null, 'GPU (mps) で計算した。'],
  ['cpu', null, 'CPU で計算した。GPU で計算したときとは、返事が途中から変わることがある。'],
  [
    'cpu',
    'GPU のメモリが足りないので、CPU で計算した。',
    'GPU のメモリが足りないので、CPU で計算した。GPU で計算したときとは、返事が途中から変わることがある。',
  ],
])('言語モデルをどのデバイスで計算したかを伝える (%s)', async (device, switched, text) => {
  show({ ...replies, written: { ...replies.written!, device, switched } }, asked, talks)
  const card = await screen.findByRole('region', { name: '渡した文と返事' })
  expect(within(card).getByText(text)).toBeInTheDocument()
})

test.each([
  ['先頭だけに書かせた', { first: 7, total: 40 }, { rows: 7, predicted: 7, skipped: 0 }],
  ['途中で止めた', { stopped: 33 }, { rows: 40, predicted: 7, skipped: 33 }],
])('%s結果から、全ての件に書かせる画面へ移れる', async (_, part, summary) => {
  show(
    {
      ...replies,
      options: { text_column: 'question' },
      written: { ...replies.written!, ...part, seconds: 1.5 },
      summary: summary as Result['summary'],
    },
    asked,
    talks,
    true,
  )
  const card = await screen.findByRole('region', { name: '渡した文と返事' })
  expect(within(card).getByText('全ての 40 件に書かせると、約 1 分かかる。')).toBeInTheDocument()
  fireEvent.click(await within(card).findByRole('button', { name: '全ての件に書かせる' }))
  expect(
    await screen.findByText('{"asked":{"source":"asks.csv","column":"question"}}'),
  ).toBeInTheDocument()
})

test('音声の書き起こしは、ファイルと正解の文を並べ、正解と比べた数も今までどおり出す', async () => {
  const measured = '渡したデータの、学習に使っていない 2 件で測った CER は 0.125 です。'
  show(
    {
      ...replies,
      kind: 'audio',
      columns: ['path', 'transcript', 'status', 'reason', 'prediction', 'learned', 'decision'],
      summary: { rows: 2, predicted: 2, skipped: 0 },
      written: {
        given: 'path',
        file: true,
        truth: 'transcript',
        way: null,
        limit: null,
        cut: null,
      },
      brief: {
        ...brief,
        reason: '比べる相手が無いので判定していません。',
        points: [measured],
        measures: [{ text: measured, role: 'other' }],
        headline: '2 件を推論した',
      },
    } as unknown as Result,
    [0, 1].map((index) => ({
      index,
      path: `day/${index}.wav`,
      transcript: `Truth ${index}`,
      status: 'ok',
      reason: '',
      prediction: `Heard ${index}`,
      learned: false,
      decision: '',
    })),
  )
  const card = await screen.findByRole('region', { name: '書いた文' })
  expect(lines(card)).toEqual([
    '書いた文: Heard 0',
    '正解の文: Truth 0',
    '書いた文: Heard 1',
    '正解の文: Truth 1',
  ])
  expect(within(card).getByText('#0 day/0.wav')).toBeInTheDocument()
  expect(screen.getByText('2 件を推論した')).toBeInTheDocument()
  expect(screen.getByText(measured)).toBeInTheDocument()

  // 表は今までどおり全ての列を持つ
  fireEvent.click(screen.getByText('詳しく見る'))
  const table = await screen.findByRole('table')
  expect(
    within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent),
  ).toEqual(expect.arrayContaining(['書いた文', 'path', 'transcript', '学習に使った分け方']))
})

test('渡した文の列を残していない前の結果は、書いた文だけを並べる', async () => {
  show({ ...replies, written: undefined }, asked.slice(3))
  const card = await screen.findByRole('region', { name: '書いた文' })
  expect(lines(card)).toEqual([3, 4, 5, 6].map((index) => `書いた文: Reply ${index}`))
})

test('文でないものを作った結果には出さない', async () => {
  show({ ...replies, output_form: 'segments', written: null } as unknown as Result, asked)
  expect(await screen.findByText('6 件に返事を書いた')).toBeInTheDocument()
  expect(screen.queryByRole('region', { name: /書いた文|返事/ })).toBeNull()
  expect(rows).not.toHaveBeenCalledWith('r1', { offset: 0, limit: 5 })
})
