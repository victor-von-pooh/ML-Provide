import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { AskedFile, Bundle, Result, Writing } from '../../api/types'
import { BundlePage } from './BundlePage'

// 言語モデルの推論パッケージに, 画面で書いた文か, 文を並べたファイルを渡す

/** 渡した文の返事が返った結果 */
const made = {
  id: 'r1',
  bundle_id: 'b1',
  kind: 'text',
  output_form: 'text',
  written: {
    given: 'question',
    file: false,
    truth: null,
    way: 'reply',
    limit: 128,
    cut: 0,
    device: 'mps',
  },
} as unknown as Result

const predict = vi.hoisted(() => vi.fn())
const asked = vi.hoisted(() => vi.fn())
const writing = vi.hoisted(() => vi.fn())
const startWriting = vi.hoisted(() => vi.fn())
const stopWriting = vi.hoisted(() => vi.fn())
const closeWriting = vi.hoisted(() => vi.fn())
const shown = vi.hoisted(() => ({ bundle: null as unknown, writing: null as unknown }))

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      bundle: () => Promise.resolve(shown.bundle),
      bundles: () => Promise.resolve([shown.bundle]),
      results: () => Promise.resolve([]),
      rows: () =>
        Promise.resolve({
          rows: [
            {
              index: 0,
              document: 'Document',
              question: 'Question',
              status: 'ok',
              prediction: 'Reply',
              cut: false,
            },
          ],
          total: 1,
          offset: 0,
          talks: [null],
        }),
      predict,
      asked,
      writing,
      startWriting,
      stopWriting,
      closeWriting,
    },
  }),
)

/** 裏で書かせている処理の進み */
function progress(part: Partial<Writing> = {}): Writing {
  return {
    running: true,
    stopping: false,
    count: 0,
    total: null,
    left: null,
    source: '/data/asks.csv',
    result: null,
    error: null,
    ...part,
  }
}

beforeEach(() => {
  shown.writing = null
})

/** 言語モデルの推論パッケージの画面を開く */
function open({
  chat = true,
  columns = ['question'],
  missing = null,
  state = null,
}: {
  chat?: boolean
  columns?: string[]
  missing?: string | null
  state?: unknown
} = {}) {
  shown.bundle = {
    id: 'b1',
    name: '店の返事',
    path: '/bundles/b1',
    managed: false,
    added_at: '2026-12-29T00:00:00',
    ok: true,
    error: null,
    missing_library: missing,
    description: {
      path: '/bundles/b1',
      name: '店の返事',
      created_at: null,
      kind: 'text',
      role: 'generate',
      task: '',
      target: null,
      classes: [],
      features: [],
      text_column: 'question',
      reading: { loader: null, options: {} },
      steps: [],
      item_steps: [],
      model: { name: '店の返事', inputs: {}, output: null, kind: 'logits' },
      output: { form: 'text' },
      run: null,
      conclusion: {},
      check: null,
      notes: [],
      format_version: 28,
      column_output: false,
      language: {
        column: columns.join(', '),
        columns,
        chat,
        system: null,
        max_tokens: 1024,
        new_tokens: 128,
        sentences: ['1 件に渡せる長さは 1,024 トークンまでです。'],
      },
    },
    uses_problem: false,
  } as unknown as Bundle
  predict.mockReset().mockResolvedValue(made)
  writing.mockReset().mockImplementation(() => Promise.resolve(shown.writing))
  startWriting.mockReset().mockImplementation(() => {
    shown.writing = progress()
    return Promise.resolve(shown.writing)
  })
  stopWriting.mockReset().mockImplementation(() => {
    shown.writing = progress({ count: 5, total: 38, left: 20, stopping: true })
    return Promise.resolve(shown.writing)
  })
  closeWriting.mockReset().mockImplementation(() => {
    shown.writing = null
    return Promise.resolve()
  })
  render(
    <QueryClientProvider
      client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}
    >
      <MemoryRouter initialEntries={[{ pathname: '/bundles/b1', state }]}>
        <Routes>
          <Route path="/bundles/:id" element={<BundlePage />} />
          <Route path="/results/:id" element={<p>結果の画面</p>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

/** ファイルを先に読んだ結果 (受付番号と問い合わせの 2 列) */
function file(part: Partial<AskedFile> = {}): AskedFile {
  return {
    columns: ['受付番号', '問い合わせ'],
    column: '問い合わせ',
    trained: 'question',
    joined: [],
    lost: [],
    count: 40,
    empty: 2,
    samples: [0, 1, 2].map((index) => ({ text: `Question ${index}`, talk: null })),
    seconds: null,
    ...part,
  }
}

/** ファイルを渡す欄に場所を入れる */
async function give(path: string) {
  fireEvent.click(await screen.findByLabelText('ファイルを渡す'))
  fireEvent.change(screen.getByLabelText('文を並べたファイル'), { target: { value: path } })
}

test('書いた文の返事を、同じ画面のすぐ下で読める', async () => {
  open()
  const send = await screen.findByRole('button', { name: '返事を書かせる' })
  expect(send).toBeDisabled()
  expect(screen.getByText('1 件に渡せる長さは 1,024 トークンまでです。')).toBeInTheDocument()

  // 欄を足すと 2 件. 改行と前後の空白も, 書いたとおりに渡す
  fireEvent.change(screen.getByLabelText('渡す文'), { target: { value: 'Hello.\nWhere? ' } })
  fireEvent.click(screen.getByRole('button', { name: '文を足す' }))
  fireEvent.change(screen.getByLabelText('渡す文 2'), { target: { value: 'When?' } })
  fireEvent.click(send)
  await waitFor(() =>
    expect(predict).toHaveBeenLastCalledWith('b1', { texts: ['Hello.\nWhere? ', 'When?'] }),
  )
  const card = await screen.findByRole('region', { name: '渡した文と返事' })
  expect(within(card).getByText('Reply')).toBeInTheDocument()
  expect(
    within(card).getByText(/^返事の中身 \(値段、日付、在庫など\) が正しいかは、確かめていません。/),
  ).toBeInTheDocument()
  // 続けて別の文を試せるように, 書く欄は残る
  expect(screen.getByLabelText('渡す文 2')).toHaveValue('When?')
  fireEvent.click(screen.getByRole('button', { name: '渡す文 1を消す' }))
  expect(screen.getByLabelText('渡す文')).toHaveValue('When?')
})

test('文の列が分からなければ選んでもらい、先頭の 3 件を先に試せる', async () => {
  asked.mockImplementation((_id: string, { column }: { column?: string }) =>
    Promise.resolve(
      column
        ? file()
        : file({ column: null, count: null, empty: null, samples: [], seconds: null }),
    ),
  )
  open()
  await give('/data/asks.csv')
  expect(
    await screen.findByText(
      '学習に使った列 question が、このファイルに無い。文の入っている列を選ぶ。',
    ),
  ).toBeInTheDocument()
  expect(screen.getByRole('button', { name: '返事を書かせる' })).toBeDisabled()

  fireEvent.change(screen.getByLabelText('文の列'), { target: { value: '問い合わせ' } })
  expect(await screen.findByText('Question 0')).toBeInTheDocument()
  expect(
    screen.getByText('40 件 (うち 2 件は空なので、書かせずに飛ばす)。先頭の文は次のとおり。'),
  ).toBeInTheDocument()
  // 測った秒が無いうちは, 時間の数を出さない
  expect(
    screen.getByText('先頭の 3 件を試すと、全ての件にかかる時間が分かる。'),
  ).toBeInTheDocument()
  expect(screen.getByRole('button', { name: '全ての 40 件に書かせる' })).toBeEnabled()

  fireEvent.click(screen.getByRole('button', { name: '先頭の 3 件を試す' }))
  expect(await screen.findByText('結果の画面')).toBeInTheDocument()
  expect(predict).toHaveBeenLastCalledWith('b1', {
    source: '/data/asks.csv',
    options: { text_column: '問い合わせ' },
    first: 3,
  })
})

test('前に測った秒があれば、全ての件にかかる時間を見てから書かせる', async () => {
  asked.mockResolvedValue(file({ seconds: 0.832 }))
  // 結果の画面の「全ての件に書かせる」から来たとき
  open({ state: { asked: { source: '/data/asks.csv', column: '問い合わせ' } } })
  expect(
    await screen.findByText(
      '全ての件に書かせると、約 30 秒かかる (前に書かせたときは 1 件に 0.83 秒。返事の長さで変わる)。',
    ),
  ).toBeInTheDocument()
  expect(asked).toHaveBeenLastCalledWith('b1', { source: '/data/asks.csv', column: '問い合わせ' })
  fireEvent.click(screen.getByRole('button', { name: '全ての 40 件に書かせる' }))

  // 裏で書かせ, 進みを見せる. 書かせている間は, もう一度は始められない
  const card = await screen.findByRole('region', { name: '返事を書いている' })
  expect(startWriting).toHaveBeenLastCalledWith('b1', {
    source: '/data/asks.csv',
    options: { text_column: '問い合わせ' },
  })
  expect(within(card).getByRole('status')).toHaveTextContent('asks.csv とモデルを読み込んでいる。')
  expect(screen.getByRole('button', { name: '全ての 40 件に書かせる' })).toBeDisabled()
  shown.writing = progress({ count: 5, total: 38, left: 27.4 })
  await waitFor(
    () =>
      expect(within(card).getByRole('status')).toHaveTextContent(
        'asks.csv の返事を、38 件のうち 5 件書いた。残りは約 25 秒。',
      ),
    { timeout: 3000 },
  )
  expect(within(card).getByRole('progressbar')).toHaveAttribute('aria-valuenow', '5')

  // 止めると, 書いている 1 件が終わってから結果へ移る
  fireEvent.click(within(card).getByRole('button', { name: '途中で止める' }))
  expect(
    await within(card).findByText(
      '書いている 1 件が終わったら止まる。それまでに書いた返事は、結果に残る。',
    ),
  ).toBeInTheDocument()
  expect(within(card).getByRole('button', { name: '途中で止める' })).toBeDisabled()
  shown.writing = progress({ running: false, count: 6, total: 38, left: 25, result: 'r1' })
  expect(await screen.findByText('結果の画面', {}, { timeout: 3000 })).toBeInTheDocument()
  expect(closeWriting).toHaveBeenCalledWith('b1')
  expect(predict).not.toHaveBeenCalled()
})

test('全ての件を待つ間に別の文を書いていたら、画面を移さずに知らせる', async () => {
  asked.mockResolvedValue(file({ seconds: 0.832 }))
  open()
  await give('/data/asks.csv')
  fireEvent.click(await screen.findByRole('button', { name: '全ての 40 件に書かせる' }))
  await screen.findByRole('region', { name: '返事を書いている' })
  fireEvent.click(screen.getByLabelText('文を書く'))
  fireEvent.change(screen.getByLabelText('渡す文'), { target: { value: 'When?' } })
  expect(screen.getByRole('button', { name: '返事を書かせる' })).toBeEnabled()

  shown.writing = progress({ running: false, count: 38, total: 38, left: 0, result: 'r1' })
  const card = await screen.findByRole('region', { name: '返事を書き終えた' }, { timeout: 3000 })
  expect(within(card).getByText('asks.csv の返事を 38 件書いた。')).toBeInTheDocument()
  expect(screen.getByLabelText('渡す文')).toHaveValue('When?')
  fireEvent.click(within(card).getByRole('button', { name: '返事を読む' }))
  expect(await screen.findByText('結果の画面')).toBeInTheDocument()
})

test('離れている間に終わった処理は、戻ると結果か理由が分かり、閉じられる', async () => {
  shown.writing = progress({ running: false, count: 6, total: 38, result: 'r1' })
  open()
  const card = await screen.findByRole('region', { name: '返事を書くのを途中で止めた' })
  expect(
    within(card).getByText('asks.csv の返事は、38 件のうち 6 件だけを書いた。'),
  ).toBeInTheDocument()
  fireEvent.click(within(card).getByRole('button', { name: '閉じる' }))
  await waitFor(() => expect(card).not.toBeInTheDocument())
})

test('裏で書けなかった理由を出す', async () => {
  shown.writing = progress({ running: false, error: 'asks.csv がありません。' })
  open({ chat: false })
  const card = await screen.findByRole('region', { name: '続きを書けなかった' })
  expect(within(card).getByText('asks.csv がありません。')).toBeInTheDocument()
  expect(within(card).queryByRole('button', { name: '続きを読む' })).toBeNull()
})

test('読めないファイルは、書かせる前に理由を出す', async () => {
  asked.mockRejectedValue(new Error('asks.csv は空です。'))
  open({ chat: false })
  await give('/data/asks.csv')
  expect(await screen.findByText('asks.csv は空です。')).toBeInTheDocument()
  expect(screen.getByRole('button', { name: '続きを書かせる' })).toBeDisabled()
})

test('要るライブラリが入っていなければ、書かせる前に入れ方を出す', async () => {
  open({ missing: 'transformers' })
  expect(
    await screen.findByText(/^この推論パッケージを使うには、ライブラリ transformers が必要です。/),
  ).toHaveTextContent('ML-Provide のフォルダに移って make setup を実行し')
  fireEvent.change(screen.getByLabelText('渡す文'), { target: { value: 'Hello.' } })
  expect(screen.getByRole('button', { name: '返事を書かせる' })).toBeDisabled()
})

test('資料と質問をつないで読むモデルには、列ごとに文を書ける', async () => {
  open({ columns: ['document', 'question'] })
  predict.mockResolvedValue({
    ...made,
    written: {
      ...made.written,
      given: null,
      parts: ['document', 'question'].map((name) => ({ name, column: name })),
    },
  })
  const send = await screen.findByRole('button', { name: '返事を書かせる' })
  expect(send).toBeDisabled()
  fireEvent.change(screen.getByLabelText('document'), { target: { value: 'The lamp is good.' } })
  fireEvent.change(screen.getByLabelText('question'), { target: { value: 'Is it good?' } })

  // 2 件目は, 1 件目と同じ名前の欄が並ぶので, 件ごとの枠で分ける
  fireEvent.click(screen.getByRole('button', { name: '文を足す' }))
  const second = screen.getByRole('group', { name: '渡す文 2' })
  fireEvent.change(within(second).getByLabelText('question'), { target: { value: 'When?' } })
  fireEvent.click(send)
  await waitFor(() =>
    expect(predict).toHaveBeenLastCalledWith('b1', {
      texts: [
        { document: 'The lamp is good.', question: 'Is it good?' },
        { document: '', question: 'When?' },
      ],
    }),
  )

  // 結果には, 渡した列を全て並べる
  const card = await screen.findByRole('region', { name: '渡した文と返事' })
  for (const text of ['document', 'Document', 'question', 'Question', 'Reply']) {
    expect(within(card).getByText(text)).toBeInTheDocument()
  }
  fireEvent.click(screen.getByRole('button', { name: '渡す文 1を消す' }))
  expect(screen.getByLabelText('question')).toHaveValue('When?')
})

test('資料と質問をつないで読むモデルに渡すファイルでは、列を選ばせず、足りない列を伝える', async () => {
  const joined = ['document', 'question']
  asked.mockResolvedValue(
    file({
      columns: ['受付番号', 'question'],
      column: null,
      trained: 'document, question',
      joined,
      lost: ['document'],
      count: null,
      empty: null,
      samples: [],
    }),
  )
  open({ columns: joined })
  await give('/data/asks.csv')
  expect(
    await screen.findByText(
      '学習に使った列「document」が、このファイルに無い。列の名前を学習のときと同じにして、選び直す。',
    ),
  ).toBeInTheDocument()
  expect(screen.queryByLabelText('文の列')).not.toBeInTheDocument()
  expect(screen.getByRole('button', { name: '返事を書かせる' })).toBeDisabled()

  asked.mockResolvedValue(
    file({
      columns: ['受付番号', ...joined],
      column: 'document, question',
      trained: 'document, question',
      joined,
      count: 2,
      empty: 0,
      samples: [{ text: 'The lamp is good.\n\nIs it good?', talk: null }],
    }),
  )
  await give('/data/right.csv')
  expect(await screen.findByText('列「document」「question」をつないで読む。')).toBeInTheDocument()
  expect(screen.queryByLabelText('文の列')).not.toBeInTheDocument()
  fireEvent.click(screen.getByRole('button', { name: '返事を書かせる' }))
  await waitFor(() =>
    expect(startWriting).toHaveBeenLastCalledWith('b1', { source: '/data/right.csv' }),
  )
})
