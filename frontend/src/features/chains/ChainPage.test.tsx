import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { Chain, FileReading } from '../../api/types'
import { ChainPage } from './ChainPage'

const chain: Chain = {
  id: 'c0ffee000001',
  name: '傘を持っていくか',
  final: '傘',
  decision: null,
  decision_text: '意思決定しない (最後の段の予測をそのまま答えにする)',
  parts: [
    {
      id: '天気',
      index: 0,
      final: false,
      outputs: ['降水量', '平均気温'],
      inputs: [],
      project: '/work/weather',
      choices: [
        { id: 'w1', name: '3 日後の気象', from_part: true },
        { id: 'u1', name: '傘が要るか', from_part: false },
      ],
      selected: 'w1',
    },
    {
      id: '傘',
      index: 1,
      final: true,
      outputs: ['傘'],
      inputs: [{ part: '天気', output: '降水量', column: '降水量' }],
      project: '/work/umbrella',
      choices: [
        { id: 'w1', name: '3 日後の気象', from_part: false },
        { id: 'u1', name: '傘が要るか', from_part: false },
      ],
      selected: null,
    },
  ],
}

const predictChain = vi.fn(() => Promise.resolve({ id: 'r1' }))

// 学習のときの読み方で読めるファイル
const readable: FileReading = {
  recorded: {},
  shape: null,
  needs: [{ column: '降水量', parts: ['天気'] }],
  answers: [],
  error: null,
  columns: ['降水量'],
  rows: 5,
  missing: [],
  part: null,
  by_reading: false,
  columns_known: true,
}

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      chain: () => Promise.resolve(chain),
      predictChain: (...args: unknown[]) => predictChain(...(args as [])),
      chainReading: () => Promise.resolve(readable),
    },
  }),
)

describe('段をつないで推論する画面', () => {
  it('段の学習のプロジェクトから作った推論パッケージを選んでおき、全ての段とファイルを選ぶまで押せない', async () => {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/chains/c0ffee000001']}>
          <Routes>
            <Route path="/chains/:id" element={<ChainPage />} />
            <Route path="/results/:id" element={<p>結果の画面</p>} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )
    await screen.findByText('1 段目「天気」')
    const [first, second] = screen.getAllByRole('combobox')
    expect(first).toHaveValue('w1')
    expect(second).toHaveValue('')
    // 段の中身と結果の一覧は ③ 詳しく見る欄にたたみ, ② 調整する欄は置かない
    expect(screen.queryByText(/^前の段の予測を受け取ります/)).not.toBeInTheDocument()
    expect(screen.queryByRole('region', { name: 'この問題の結果' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /^調整する/ })).not.toBeInTheDocument()
    const more = screen.getByRole('button', { name: '詳しく見る' })
    expect(more).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(more)
    expect(
      screen.getByText('前の段の予測を受け取ります: 1 段目「天気」の 降水量。'),
    ).toBeInTheDocument()
    expect(screen.getByText('予測する列: 降水量、平均気温')).toBeInTheDocument()
    expect(
      screen.getByText('最終の答えの決め方: 意思決定しない (最後の段の予測をそのまま答えにする)'),
    ).toBeInTheDocument()
    expect(screen.getByRole('region', { name: 'この問題の結果' })).toBeInTheDocument()
    expect(
      screen.getByText(
        'この段の学習のプロジェクトから作った推論パッケージは、まだ登録されていません。',
      ),
    ).toBeInTheDocument()
    const run = screen.getByRole('button', { name: '段をつないで推論する' })
    expect(run).toBeDisabled()

    fireEvent.change(second!, { target: { value: 'u1' } })
    fireEvent.change(screen.getByLabelText(/推論するデータ/), {
      target: { value: '/data/latest.csv' },
    })
    expect(await screen.findByText('学習のときと同じ読み方で読めます (5 行)。')).toBeInTheDocument()
    expect(run).toBeEnabled()

    // ファイルを替えた直後は, 確認が終わるまで押せない
    fireEvent.change(screen.getByLabelText(/推論するデータ/), {
      target: { value: '/data/latest2.csv' },
    })
    expect(run).toBeDisabled()
    await waitFor(() => expect(run).toBeEnabled())
    fireEvent.change(screen.getByLabelText(/推論するデータ/), {
      target: { value: '/data/latest.csv' },
    })
    await waitFor(() => expect(run).toBeEnabled())
    fireEvent.click(run)
    expect(await screen.findByText('結果の画面')).toBeInTheDocument()
    expect(predictChain).toHaveBeenCalledWith('c0ffee000001', {
      bundles: { 天気: 'w1', 傘: 'u1' },
      source: '/data/latest.csv',
    })
  })

  it('推論するデータの既定は前に段をつないで推論したファイルで、自動で登録した直後はそのことを出す', async () => {
    chain.source = '/data/latest.csv'
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter
          initialEntries={[{ pathname: '/chains/c0ffee000001', state: { autoRegistered: true } }]}
        >
          <Routes>
            <Route path="/chains/:id" element={<ChainPage />} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )
    await screen.findByText('1 段目「天気」')
    expect(screen.getByLabelText(/推論するデータ/)).toHaveValue('/data/latest.csv')
    expect(screen.getByText(/の推論パッケージを登録し、段の既定にした。/)).toBeInTheDocument()
    chain.source = null
  })
  it('推論パッケージが無い段には、一覧の実験の一覧のダイアログを開くリンクを出す', async () => {
    const choices = chain.parts[1]!.choices
    chain.parts[1]!.choices = []
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/chains/c0ffee000001']}>
          <Routes>
            <Route path="/chains/:id" element={<ChainPage />} />
            <Route path="/" element={<p>推論パッケージの一覧</p>} />
          </Routes>
        </MemoryRouter>
      </QueryClientProvider>,
    )
    expect(await screen.findByText(/^登録した推論パッケージがありません。/)).toBeInTheDocument()
    const open = screen.getByRole('link', { name: '実験の一覧を開く' })
    expect(open).toHaveAttribute('href', '/?add=experiments')
    fireEvent.click(open)
    expect(await screen.findByText('推論パッケージの一覧')).toBeInTheDocument()
    chain.parts[1]!.choices = choices
  })
})
