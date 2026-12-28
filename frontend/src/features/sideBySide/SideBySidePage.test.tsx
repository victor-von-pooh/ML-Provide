import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type {
  Bundle,
  SideBySide,
  SideBySideData,
  SideBySideModel,
  SideBySideResult,
  SideChoice,
} from '../../api/types'
import { SideBySideCard } from './SideBySideCard'
import { SideBySidePage } from './SideBySidePage'

const MODELS: SideBySideModel[] = [
  { bundle: 'a', name: '前のモデル', added_at: null, bundle_now: 'same' },
  { bundle: 'b', name: '新しいモデル', added_at: null, bundle_now: 'same' },
]

/** 3 組の, まだ答えていない見比べ */
const FRESH: SideBySide = {
  id: 'c1',
  kind: 'image',
  created_at: '2026-01-01T00:00:00',
  data: null,
  models: MODELS,
  state: 'answering',
  made: 3,
  counted: 0,
  notes: [],
  error: null,
  pairs: [0, 1, 2].map(() => ({ choice: null, left: null })),
  result: null,
}

const RESULT: SideBySideResult = {
  models: [
    { bundle: 'a', wins: 0, measurement: 'm1' },
    { bundle: 'b', wins: 2, measurement: 'm2' },
  ],
  same: 1,
  chosen: 'b',
  gap: { value: -2 / 3, low: -0.9, high: -0.1 },
  alike: null,
  limits: ['見た人は 1 人です。'],
  can_add: false,
  more: 0,
}

const UNSURE: SideBySideResult = {
  ...RESULT,
  chosen: null,
  gap: { value: 0, low: -0.3, high: 0.3 },
  can_add: true,
  more: 3,
}

const DATA: SideBySideData = {
  source: '/data/texts.csv',
  options: { text_column: 'body' },
  now: 'same',
  usable: 20,
  tried: 20,
  same: 17,
  failed: 0,
}

/** 3 組の, 文を作るモデルの見比べ */
const WRITTEN: SideBySide = { ...FRESH, kind: 'text', data: DATA }

/** サーバーの代わりに持つ記録と, 数えたときに返す結果 */
const server = { view: FRESH, result: RESULT }

const calls = {
  answerSide: vi.fn((_id: string, number: number, choice: SideChoice) => {
    const pairs = server.view.pairs.map((pair, index) =>
      index === number ? { ...pair, choice } : pair,
    )
    server.view = { ...server.view, pairs }
    return Promise.resolve(server.view)
  }),
  countSideBySide: vi.fn(() => {
    server.view = {
      ...server.view,
      state: 'counted',
      counted: server.view.pairs.length,
      result: server.result,
      pairs: server.view.pairs.map((pair) => ({
        ...pair,
        left: server.result.can_add ? null : 'a',
      })),
    }
    return Promise.resolve(server.view)
  }),
  addSidePairs: vi.fn(() => {
    const more = [0, 1, 2].map(() => ({ choice: null, left: null }))
    server.view = {
      ...server.view,
      state: 'answering',
      made: 6,
      result: null,
      pairs: [...server.view.pairs, ...more],
    }
    return Promise.resolve(server.view)
  }),
  startSideBySide: vi.fn((_bundles: [string, string], _data?: unknown) => {
    server.view = server.view.data ? WRITTEN : FRESH
    return Promise.resolve(server.view)
  }),
  deleteSideBySide: vi.fn(() => Promise.resolve()),
  sideText: vi.fn((url: string) => Promise.resolve(`${url} の文`)),
}

const image = (id: string, name: string, output = 'image', kind = 'noise'): Bundle =>
  ({ id, name, added_at: '', description: { kind, output: { form: output } } }) as Bundle

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      bundles: () =>
        Promise.resolve([
          image('a', '前のモデル'),
          image('b', '新しいモデル'),
          image('t', '表を作るモデル', 'table'),
          image('w', '要約するモデル', 'text', 'text'),
          image('x', '短く書くモデル', 'text', 'text'),
        ]),
      sideBySides: () => Promise.resolve([server.view]),
      sideBySide: () => Promise.resolve(server.view),
      sideUrl: (view: SideBySide, number: number, side: string) =>
        `/api/side-by-side/${view.id}/pairs/${number}/${side}`,
      answerSide: (id: string, number: number, choice: SideChoice) =>
        calls.answerSide(id, number, choice),
      countSideBySide: () => calls.countSideBySide(),
      addSidePairs: () => calls.addSidePairs(),
      startSideBySide: (bundles: [string, string], data?: unknown) =>
        data ? calls.startSideBySide(bundles, data) : calls.startSideBySide(bundles),
      sideText: (url: string) => calls.sideText(url),
      deleteSideBySide: () => calls.deleteSideBySide(),
    },
  }),
)

beforeEach(() => {
  server.view = FRESH
  server.result = RESULT
  vi.clearAllMocks()
  calls.sideText.mockImplementation((url) => Promise.resolve(`${url} の文`))
})

/** 見比べの画面を描く (推論パッケージの画面は, 移った先が分かる文だけにする) */
function renderAt(path: string) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route path="/side-by-side/:id" element={<SideBySidePage />} />
          <Route path="/bundles/a" element={<SideBySideCard bundle={image('a', '前のモデル')} />} />
          <Route
            path="/bundles/w"
            element={<SideBySideCard bundle={image('w', '要約するモデル', 'text', 'text')} />}
          />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

/** 組の 2 枚の画像を読み終えたことにする (隠して先に読む次の組も探す) */
async function load(number: number) {
  for (const side of ['左', '右'])
    fireEvent.load(await screen.findByAltText(`${number} 組目の${side}`))
}

/** 答えのボタン */
const button = (name: string) => screen.getByRole('button', { name })

describe('見比べの画面', () => {
  it('2 枚を見られるまで答えられず、答えると次の組へ進み、全て答えると結果を見られる', async () => {
    renderAt('/side-by-side/c1')
    expect(await screen.findByRole('heading', { name: /^1 組目/ })).toBeInTheDocument()
    fireEvent.load(screen.getByAltText('1 組目の左'))
    expect(button('左が良い')).toBeDisabled()
    fireEvent.keyDown(document.body, { key: 'ArrowLeft' })
    expect(calls.answerSide).not.toHaveBeenCalled()

    fireEvent.load(screen.getByAltText('1 組目の右'))
    // 次の組は隠して先に読む
    expect(screen.getByAltText('2 組目の左')).not.toBeVisible()
    await load(2)
    fireEvent.click(button('左が良い'))
    expect(await screen.findByRole('heading', { name: /^2 組目/ })).toBeInTheDocument()
    expect(calls.answerSide).toHaveBeenLastCalledWith('c1', 0, 'left')

    // 先に読んであるので, すぐに答えられる
    fireEvent.keyDown(document.body, { key: 'ArrowDown' })
    expect(await screen.findByRole('heading', { name: /^3 組目/ })).toBeInTheDocument()
    expect(calls.answerSide).toHaveBeenLastCalledWith('c1', 1, 'same')
    await load(3)
    fireEvent.keyDown(document.body, { key: 'ArrowRight' })
    expect(await screen.findByRole('heading', { name: '3 組に答えました' })).toBeInTheDocument()

    fireEvent.click(button('結果を見る'))
    expect(
      await screen.findByRole('heading', { name: '「新しいモデル」のほうが良いと言えます' }),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        '「新しいモデル」が選ばれた割合は、「前のモデル」より 67 ポイント高くなりました (差の 90 % の信頼区間は +10 から +90 ポイント)。',
      ),
    ).toBeInTheDocument()
    expect(screen.getByText('見た人は 1 人です。')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /組見る/ })).not.toBeInTheDocument()

    // 見終わったので, 組ごとにどちらのモデルかを見られる
    fireEvent.click(button('組ごとのモデルと答え'))
    const first = screen.getAllByRole('listitem').find((item) => /^1 組目/.test(item.textContent))!
    expect(within(first).getByText('前のモデル (選んだ)')).toBeInTheDocument()
    expect(within(first).getByAltText('1 組目の「新しいモデル」')).toBeInTheDocument()
  })

  it('1 つ前に戻ると前の答えが分かり、答え直すと、まだ答えていない組へ進む', async () => {
    server.view = {
      ...FRESH,
      pairs: [
        { choice: 'left', left: null },
        { choice: 'same', left: null },
        { choice: null, left: null },
      ],
    }
    renderAt('/side-by-side/c1')
    await screen.findByRole('heading', { name: /^3 組目/ })
    fireEvent.click(button('1 つ前に戻る'))
    fireEvent.keyDown(document.body, { key: 'ArrowUp' })
    expect(screen.getByRole('heading', { name: /^1 組目/ })).toBeInTheDocument()
    expect(button('左が良い')).toHaveAttribute('aria-pressed', 'true')
    expect(button('1 つ前に戻る')).toBeDisabled()
    await load(1)
    fireEvent.click(button('右が良い'))
    expect(await screen.findByRole('heading', { name: /^3 組目/ })).toBeInTheDocument()
    expect(calls.answerSide).toHaveBeenLastCalledWith('c1', 0, 'right')
  })

  it('分からなかったときは組を足せて、数え終えた組には戻れない', async () => {
    server.result = UNSURE
    server.view = { ...FRESH, pairs: FRESH.pairs.map((pair) => ({ ...pair, choice: 'left' })) }
    renderAt('/side-by-side/c1')
    fireEvent.click(await screen.findByRole('button', { name: '結果を見る' }))
    expect(
      await screen.findByRole('heading', { name: '3 組では、どちらが良いか分かりませんでした' }),
    ).toBeInTheDocument()
    expect(screen.queryByText('組ごとのモデルと答え')).not.toBeInTheDocument()
    fireEvent.click(button('あと 3 組見る'))
    expect(await screen.findByRole('heading', { name: /^4 組目/ })).toBeInTheDocument()
    expect(button('1 つ前に戻る')).toBeDisabled()
  })

  it('足す組を作れなければ、理由を出して前の結果に戻り、もう一度足せる', async () => {
    const counted: SideBySide = {
      ...FRESH,
      state: 'counted',
      counted: 3,
      result: UNSURE,
      pairs: FRESH.pairs.map(() => ({ choice: 'left', left: null })),
    }
    server.view = counted
    renderAt('/side-by-side/c1')
    calls.addSidePairs.mockImplementationOnce(() => {
      server.view = { ...counted, state: 'making', result: null }
      return Promise.resolve(server.view)
    })
    fireEvent.click(await screen.findByRole('button', { name: 'あと 3 組見る' }))
    expect(await screen.findByRole('progressbar')).toBeInTheDocument()
    server.view = {
      ...counted,
      error: '「前のモデル」の推論パッケージが消されています。',
      result: { ...UNSURE, limits: ['組を足そうとしましたが、作れませんでした。'] },
    }
    expect(
      await screen.findByText('「前のモデル」の推論パッケージが消されています。'),
    ).toBeInTheDocument()
    expect(screen.getByText('組を足そうとしましたが、作れませんでした。')).toBeInTheDocument()
    fireEvent.click(button('あと 3 組見る'))
    expect(await screen.findByRole('heading', { name: /^4 組目/ })).toBeInTheDocument()
  })

  it('見比べた後に作り直されていれば知らせ、組は足させず、今のモデルで始められる', async () => {
    const [first, second] = FRESH.models
    server.view = {
      ...FRESH,
      state: 'counted',
      counted: 3,
      result: UNSURE,
      models: [first!, { ...second!, bundle_now: 'changed' }],
    }
    renderAt('/side-by-side/c1')
    const card = await screen.findByRole('region', { name: '見比べた後に作り直されています' })
    expect(card).toHaveTextContent('「新しいモデル」の推論パッケージが作り直されています。')
    expect(screen.getByRole('region', { name: '見比べた結果' })).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: 'あと 3 組見る' })).not.toBeInTheDocument()
    calls.startSideBySide.mockImplementationOnce(() => {
      server.view = { ...FRESH, id: 'c2' }
      return Promise.resolve(server.view)
    })
    fireEvent.click(button('今のモデルで見比べる'))
    expect(await screen.findByRole('heading', { name: /^1 組目/ })).toBeInTheDocument()
    expect(calls.startSideBySide).toHaveBeenCalledWith(['a', 'b'])
    expect(screen.queryByText('見比べた後に作り直されています')).not.toBeInTheDocument()
  })

  it('明るさを見込みで合わせたことを、答えている間も出す', async () => {
    server.view = { ...FRESH, notes: ['明るさは作った画像から見込みました。'] }
    renderAt('/side-by-side/c1')
    expect(await screen.findByText('明るさは作った画像から見込みました。')).toBeInTheDocument()
  })

  it('画像を読めなければ、読み直せる', async () => {
    renderAt('/side-by-side/c1')
    fireEvent.error(await screen.findByAltText('1 組目の左'))
    expect(screen.getByText('画像を読めません。')).toBeInTheDocument()
    fireEvent.click(button('読み直す'))
    await load(1)
    expect(button('左が良い')).toBeEnabled()
  })

  it('作っている間は進みを出し、止まっていれば理由を出して作り直せる', async () => {
    server.view = { ...FRESH, state: 'making', made: 1 }
    renderAt('/side-by-side/c1')
    expect(await screen.findByRole('progressbar')).toHaveAttribute('aria-valuenow', '1')
    server.view = { ...FRESH, state: 'stopped', made: 0, error: 'メモリが足りません。' }
    expect(await screen.findByText('メモリが足りません。')).toBeInTheDocument()
    fireEvent.click(button('もう一度作る'))
    expect(await screen.findByRole('heading', { name: /^1 組目/ })).toBeInTheDocument()
    expect(calls.startSideBySide).toHaveBeenCalledWith(['a', 'b'])
  })

  it('消すと推論パッケージの画面に戻る', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(true)
    renderAt('/side-by-side/c1')
    await screen.findByRole('heading', { name: /^1 組目/ })
    fireEvent.click(button('その他の操作'))
    fireEvent.click(screen.getByRole('menuitem', { name: '消す' }))
    expect(
      await screen.findByRole('heading', { name: 'ほかのモデルと見比べる' }),
    ).toBeInTheDocument()
    expect(calls.deleteSideBySide).toHaveBeenCalledOnce()
  })
})

describe('文の見比べの画面', () => {
  it('渡した文と 2 つの文を並べ、全て読めるまで答えられず、↓ では答えない', async () => {
    server.view = WRITTEN
    let open: (text: string) => void = () => undefined
    calls.sideText.mockImplementationOnce(() => new Promise((resolve) => (open = resolve)))
    renderAt('/side-by-side/c1')
    expect(await screen.findByLabelText('1 組目の左')).toHaveTextContent('pairs/0/left の文')
    expect(screen.getByLabelText('1 組目の右')).toHaveTextContent('pairs/0/right の文')
    expect(button('左が良い')).toBeDisabled()
    open('渡した\n文です')
    expect((await screen.findByLabelText('1 組目の渡した文')).textContent).toBe('渡した\n文です')
    await waitFor(() => expect(button('左が良い')).toBeEnabled())
    // 長い文を読むために ↓ で画面を動かしても, 答えたことにしない
    fireEvent.keyDown(document.body, { key: 'ArrowDown' })
    expect(calls.answerSide).not.toHaveBeenCalled()
    fireEvent.keyDown(document.body, { key: 'ArrowRight' })
    expect(await screen.findByRole('heading', { name: /^2 組目/ })).toBeInTheDocument()
    expect(calls.answerSide).toHaveBeenLastCalledWith('c1', 0, 'right')
  })

  it('文を読めなければ答えられず、読み直せる', async () => {
    server.view = WRITTEN
    calls.sideText.mockImplementationOnce(() => Promise.reject(new Error('文を読めません。')))
    renderAt('/side-by-side/c1')
    expect(await screen.findByText('文を読めません。')).toBeInTheDocument()
    expect(button('同じくらい')).toBeDisabled()
    fireEvent.click(button('読み直す'))
    await waitFor(() => expect(button('同じくらい')).toBeEnabled())
  })

  it('何も書かれていない文は、そのことが分かる', async () => {
    server.view = WRITTEN
    calls.sideText.mockImplementation((url) =>
      Promise.resolve(url.endsWith('left') ? '  ' : '文です'),
    )
    renderAt('/side-by-side/c1')
    expect(await screen.findByLabelText('1 組目の左')).toHaveTextContent('(何も書かれていません)')
  })

  it('同じだった件を外したことを、結果の数と一緒に 1 度だけ出し、足せる組の上限を出す', async () => {
    const alike = '20 件のうち 17 件は同じだったので、違った 3 件だけを見比べました。'
    server.view = {
      ...WRITTEN,
      state: 'counted',
      counted: 3,
      result: { ...UNSURE, alike, limits: ['見た人は 1 人です。', `${alike}割合です。`], more: 2 },
    }
    renderAt('/side-by-side/c1')
    const card = await screen.findByRole('region', { name: '見比べた結果' })
    expect(card).toHaveTextContent(
      `${alike}違った件だけで数えると、選ばれた割合は、2 つとも同じです`,
    )
    expect(card.textContent.split(alike)).toHaveLength(2)
    expect(card).toHaveTextContent('あと最大 2 組を見ると、分かるかもしれません。')
    expect(button('組を足す (最大 2 組)')).toBeEnabled()
  })

  it('データが変わっていれば知らせ、組は足させず、同じ場所のデータで始め直せる', async () => {
    server.view = {
      ...WRITTEN,
      data: { ...DATA, now: 'changed' },
      state: 'counted',
      counted: 3,
      result: UNSURE,
    }
    renderAt('/side-by-side/c1')
    const card = await screen.findByRole('region', { name: '見比べた後にデータが変わっています' })
    expect(card).toHaveTextContent('変わる前のデータのものです。')
    expect(screen.queryByRole('button', { name: /組を足す/ })).not.toBeInTheDocument()
    fireEvent.click(button('今のデータで見比べる'))
    await waitFor(() =>
      expect(calls.startSideBySide).toHaveBeenCalledWith(['a', 'b'], {
        source: '/data/texts.csv',
        options: { text_column: 'body' },
      }),
    )
  })

  it('組ごとの答えに、渡した文と 2 つの文が出る', async () => {
    server.view = {
      ...WRITTEN,
      state: 'counted',
      counted: 3,
      result: RESULT,
      pairs: WRITTEN.pairs.map(() => ({ choice: 'right', left: 'a' })),
    }
    renderAt('/side-by-side/c1')
    fireEvent.click(await screen.findByRole('button', { name: '組ごとのモデルと答え' }))
    expect(await screen.findByLabelText('2 組目の渡した文')).toHaveTextContent('pairs/1/input')
    expect(await screen.findByLabelText('2 組目の「新しいモデル」')).toHaveTextContent('right')
  })
})

describe('ほかのモデルと見比べる欄', () => {
  it('文を作るモデルでは、文を作る相手だけを選べて、データを決めるまで始められない', async () => {
    server.view = WRITTEN
    renderAt('/bundles/w')
    const select = await screen.findByLabelText('見比べる相手')
    expect(
      within(select)
        .getAllByRole('option')
        .map((option) => option.textContent),
    ).toEqual(['短く書くモデル'])
    expect(button('見比べる')).toBeDisabled()
    fireEvent.change(screen.getByLabelText('2 つのモデルに渡す文のデータ'), {
      target: { value: ' /data/texts.csv ' },
    })
    fireEvent.click(button('見比べる'))
    await waitFor(() =>
      expect(calls.startSideBySide).toHaveBeenCalledWith(['w', 'x'], {
        source: '/data/texts.csv',
        options: null,
      }),
    )
  })

  it('画像を作るほかの推論パッケージだけを選べて、始めると見比べの画面に移る', async () => {
    renderAt('/bundles/a')
    const select = await screen.findByLabelText('見比べる相手')
    expect(
      within(select)
        .getAllByRole('option')
        .map((option) => option.textContent),
    ).toEqual(['新しいモデル'])
    expect(await screen.findByRole('link', { name: '「新しいモデル」との見比べ' })).toHaveAttribute(
      'href',
      '/side-by-side/c1',
    )
    fireEvent.click(button('見比べる'))
    await waitFor(() => expect(calls.startSideBySide).toHaveBeenCalledWith(['a', 'b']))
    expect(await screen.findByRole('heading', { name: /^1 組目/ })).toBeInTheDocument()
  })
})
