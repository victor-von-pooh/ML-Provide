import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, fireEvent, render, screen, within } from '@testing-library/react'

import type { Result, Rows } from '../../api/types'
import { chosenWords, scoreOf } from '../../lib/chosenRows'
import { ChosenRowsCard, PREVIEW } from './ChosenRowsCard'

// 論文 150 本から読む 30 本を選んだ結果 (問題の言葉は「を読む」と「本」)
const result: Result = {
  id: 'r1',
  bundle: { name: '論文', path: '/bundles/papers' },
  bundle_id: 'b1',
  source: 'new.csv',
  created_at: null,
  task: 'classification',
  kind: 'table',
  summary: { rows: 150, predicted: 150, skipped: 0 },
  sentences: [],
  columns: ['title', 'abstract', 'prediction'],
  decision: {
    decision: { type: 'select', positive: '関係する' },
    summary: { rows: 150, acting: 30 },
    sentences: [],
    notes: [],
  },
  problem_terms: { action: 'を読む', unit: '本', verb: '読む', negative: '読まない' },
}

/** 選んだ行か選ばなかった行の応答 (題の列は title, 見込みの得の高い順) */
function page(action: boolean | undefined): Rows {
  const titles = action ? ['深い学習の論文', '木のモデルの論文'] : ['強化学習の論文']
  return {
    total: action ? 30 : 120,
    offset: 0,
    columns: ['index', 'title', 'gain_if_acted'],
    rows: titles.map((title, position) => ({
      index: (action ? 10 : 50) + position,
      title,
      gain_if_acted: action ? 900 - position * 100 : 120,
    })),
    sort: 'gain_if_acted',
    descending: true,
    title_column: 'title',
    titles,
  }
}

const rows = vi.fn((_id?: string, params?: { action?: boolean }) =>
  Promise.resolve(page(params?.action)),
)

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: { rows: (id: string, params: { action?: boolean }) => rows(id, params) },
  }),
)

/** 部品を描く (取り直しを確かめられるように, 問い合わせの置き場所も返す) */
function draw(value: Result = result, client = new QueryClient()) {
  return render(
    <QueryClientProvider client={client}>
      <ChosenRowsCard result={value} />
    </QueryClientProvider>,
  )
}

describe('結論が選んだ行の一覧', () => {
  beforeEach(() => {
    rows.mockClear()
    rows.mockImplementation((_id, params) => Promise.resolve(page(params?.action)))
  })

  it('開かずに、選んだ行の上位を見込みの得の高い順に出す', async () => {
    draw()
    expect(screen.getByRole('heading', { name: '読む 30 本' })).toBeInTheDocument()
    const list = await screen.findByRole('list', { name: '読む 30 本の上位' })
    expect(
      within(list)
        .getAllByRole('listitem')
        .map((item) => item.textContent),
    ).toEqual(['1title 深い学習の論文見込みの得 900', '2title 木のモデルの論文見込みの得 800'])
    expect(rows).toHaveBeenCalledWith('r1', { offset: 0, limit: PREVIEW, action: true })
    expect(screen.getByText('見込みの得が大きい順の上位 2 本。')).toBeInTheDocument()
  })

  it('選んだ行が上位の数までなら、全てを上位として出し、開くと選ばなかった行を出す', async () => {
    const few = {
      ...result,
      decision: { ...result.decision!, summary: { rows: 150, acting: 2 } },
    }
    draw(few)
    await screen.findByRole('list', { name: '読む 2 本' })
    expect(screen.getByText('見込みの得が大きい順に並べた。')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /全て見る/ })).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '読まない 148 本も見る' }))
    const list = await screen.findByRole('list', { name: '読まない 148 本' })
    expect(within(list).getByText('強化学習の論文')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '読まない 148 本' })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
  })

  it('結論と同じ言葉のボタンで全てを開き、題を見込みの得の高い順に出す', async () => {
    draw()
    fireEvent.click(screen.getByRole('button', { name: '読む 30 本を全て見る' }))
    const list = await screen.findByRole('list', { name: '読む 30 本' })
    const items = within(list).getAllByRole('listitem')
    expect(items.map((item) => item.textContent)).toEqual([
      '1title 深い学習の論文見込みの得 900',
      '2title 木のモデルの論文見込みの得 800',
    ])
    expect(rows).toHaveBeenCalledWith('r1', { offset: 0, limit: 30, action: true })
    expect(screen.getByText('見込みの得が大きい順に並べた。')).toBeInTheDocument()
    // 開いている間は上位の一覧を重ねて出さない
    expect(screen.queryByRole('list', { name: '読む 30 本の上位' })).not.toBeInTheDocument()
    expect(screen.getByRole('button', { name: /もっと見る \(残り 28 本\)/ })).toBeInTheDocument()
  })

  it('読まない方に切り替えると、境目に近い行から出す', async () => {
    draw()
    fireEvent.click(screen.getByRole('button', { name: '読む 30 本を全て見る' }))
    await screen.findByRole('list', { name: '読む 30 本' })
    const rest = screen.getByRole('button', { name: '読まない 120 本' })
    fireEvent.click(rest)
    expect(rest).toHaveAttribute('aria-pressed', 'true')
    const list = await screen.findByRole('list', { name: '読まない 120 本' })
    expect(within(list).getByText('強化学習の論文')).toBeInTheDocument()
    expect(rows).toHaveBeenLastCalledWith('r1', { offset: 0, limit: 30, action: false })
    expect(
      screen.getByText(
        '読まない方も、見込みの得が大きい順に並べた。上の方ほど、選ぶかどうかの境目に近い。',
      ),
    ).toBeInTheDocument()
  })

  it('件数の上限がある意思決定では、境目に近いとは言わない', async () => {
    const budget = {
      ...result,
      decision: {
        ...result.decision!,
        decision: { type: 'select' as const, positive: '関係する', budget: 30 },
      },
    }
    draw(budget)
    fireEvent.click(screen.getByRole('button', { name: '読む 30 本を全て見る' }))
    await screen.findByRole('list', { name: '読む 30 本' })
    fireEvent.click(screen.getByRole('button', { name: '読まない 120 本' }))
    await screen.findByRole('list', { name: '読まない 120 本' })
    expect(screen.getByText('読まない方も、見込みの得が大きい順に並べた。')).toBeInTheDocument()
    expect(screen.queryByText(/境目に近い/)).not.toBeInTheDocument()
  })

  it('量を決める意思決定の量を足さない側は、並びの文と値を出さない', async () => {
    const amount = {
      ...result,
      problem_terms: null,
      decision: { ...result.decision!, decision: { type: 'quantity' as const } },
    }
    draw(amount)
    fireEvent.click(screen.getByRole('button', { name: '量を足す 30 件を全て見る' }))
    await screen.findByRole('list', { name: '量を足す 30 件' })
    fireEvent.click(screen.getByRole('button', { name: '量を足さない 120 件' }))
    const list = await screen.findByRole('list', { name: '量を足さない 120 件' })
    expect(
      within(list)
        .getAllByRole('listitem')
        .map((item) => item.textContent),
    ).toEqual(['1title 強化学習の論文'])
    expect(screen.queryByText(/大きい順に並べた/)).not.toBeInTheDocument()
  })

  it('決め直すと、行の表と一緒に取り直す', async () => {
    const client = new QueryClient()
    draw(result, client)
    fireEvent.click(screen.getByRole('button', { name: '読む 30 本を全て見る' }))
    await screen.findByRole('list', { name: '読む 30 本' })
    const before = rows.mock.calls.length
    // 決め直したときと同じ鍵で無効にする (DecisionCard と ResultPage の invalidateQueries)
    await act(() => client.invalidateQueries({ queryKey: ['rows', 'r1'] }))
    expect(rows).toHaveBeenCalledTimes(before + 1)
    expect(rows).toHaveBeenLastCalledWith('r1', { offset: 0, limit: 30, action: true })
  })

  it('500 行で止まったら、先頭だけ出していると言う', async () => {
    rows.mockImplementation(() => Promise.resolve({ ...page(true), total: 900 }))
    draw()
    fireEvent.click(screen.getByRole('button', { name: '読む 30 本を全て見る' }))
    await screen.findByRole('list', { name: '読む 30 本' })
    for (let step = 0; step < 16; step += 1) {
      fireEvent.click(await screen.findByRole('button', { name: /もっと見る/ }))
    }
    expect(await screen.findByText('先頭の 500 本だけ出している。')).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /もっと見る/ })).not.toBeInTheDocument()
    rows.mockImplementation((_id, params) => Promise.resolve(page(params?.action)))
  })

  it('選ばなかった側に行が無ければ、その側の言葉で言う', async () => {
    rows.mockImplementation((_id, params) =>
      Promise.resolve(
        params?.action ? page(true) : { ...page(false), total: 0, rows: [], titles: [] },
      ),
    )
    draw()
    fireEvent.click(screen.getByRole('button', { name: '読む 30 本を全て見る' }))
    await screen.findByRole('list', { name: '読む 30 本' })
    fireEvent.click(screen.getByRole('button', { name: '読まない 120 本' }))
    expect(await screen.findByText('読まない本が無い。')).toBeInTheDocument()
    rows.mockImplementation((_id, params) => Promise.resolve(page(params?.action)))
  })

  it('選んだ行が 0 件なら、一覧を開くボタンを出さない', () => {
    const none = {
      ...result,
      decision: { ...result.decision!, summary: { rows: 150, acting: 0 } },
    }
    const { container } = draw(none)
    expect(container).toBeEmptyDOMElement()
  })

  it('題の列が無ければ行の番号を出す', async () => {
    rows.mockImplementationOnce(() =>
      Promise.resolve({ ...page(true), title_column: null, titles: [null, null] }),
    )
    // 初めの問い合わせは開く前の上位の一覧
    draw()
    expect(await screen.findByText('行 #10')).toBeInTheDocument()
  })

  it('何をするかを決めていない結果では出さない', () => {
    const { container } = draw({ ...result, decision: null })
    expect(container).toBeEmptyDOMElement()
  })
})

describe('一覧の言葉', () => {
  it('問題の言葉が無ければ「選んだ」と「選ばなかった」と「件」', () => {
    const plain = { ...result, problem_terms: null }
    expect(chosenWords(plain, 30, 120)).toEqual({
      chosen: '選んだ 30 件',
      rest: '選ばなかった 120 件',
      chosenWord: '選んだ',
      restWord: '選ばなかった',
      unit: '件',
      noun: '行',
    })
    const triage = {
      ...plain,
      decision: { ...result.decision!, decision: { type: 'triage' as const } },
    }
    expect(chosenWords(triage, 3, 7).chosen).toBe('回した 3 件')
    expect(chosenWords(triage, 3, 7).rest).toBe('回さなかった 7 件')
  })

  it('問題の設定に選ばない側の言い方が無ければ「選ばなかった」', () => {
    const terms = { action: 'に連絡する', unit: '人' }
    expect(chosenWords({ ...result, problem_terms: terms }, 5, 95)).toEqual({
      chosen: '連絡する 5 人',
      rest: '選ばなかった 95 人',
      chosenWord: '連絡する',
      restWord: '選ばなかった',
      unit: '人',
      noun: '人',
    })
  })

  it('判断の値の名前と書き方', () => {
    expect(scoreOf('gain_if_acted')?.label).toBe('見込みの得')
    expect(scoreOf('p:関係する')?.label).toBe('「関係する」の確率')
    expect(scoreOf('p:関係する')?.text(0.873)).toBe('87.3%')
    expect(scoreOf('p:関係する')?.text(0.9998)).toBe('99.9% 以上')
    expect(scoreOf('p:関係する')?.text(1)).toBe('100.0%')
    expect(scoreOf('action')?.label).toBe('量')
    expect(scoreOf('gain_if_acted')?.text(28921.2425)).toBe('28,921')
    expect(scoreOf('action')?.text(3.14159)).toBe('3.14')
    expect(scoreOf(null)).toBeNull()
  })
})
