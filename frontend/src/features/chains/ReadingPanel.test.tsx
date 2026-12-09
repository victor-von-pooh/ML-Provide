import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'

import type { ChainReading, ShapeOptions } from '../../api/types'
import { ReadingPanel } from './ReadingPanel'

// 気象庁の CSV の形 (1 行目に時刻, 4 行目に項目名, 6 行目に品質情報)
const shape: NonNullable<ChainReading['shape']> = {
  rows: [
    ['ダウンロードした時刻：2026/12/08 21:29:38'],
    [],
    ['', '東京', '東京', '東京'],
    ['年月日', '平均気温(℃)', '平均気温(℃)', '降水量の合計(mm)'],
    ['', '', '', ''],
    ['', '', '品質情報', ''],
    ['2026/11/20', '11.7', '8', '0'],
  ],
  options: {
    header_row: 3,
    data_start: 6,
    columns: [0, 1, 3],
    names: ['年月日', '平均気温(℃)', '降水量の合計(mm)'],
    headers: ['年月日', '平均気温(℃)', '降水量の合計(mm)'],
  },
  columns: [
    { position: 0, header: '年月日', note: '', values: ['2026/11/20'], used: true },
    { position: 1, header: '平均気温(℃)', note: '', values: ['11.7'], used: true },
    { position: 2, header: '平均気温(℃)', note: '品質情報', values: ['8'], used: false },
    { position: 3, header: '降水量の合計(mm)', note: '', values: ['0'], used: true },
  ],
  needed: true,
}

// 学習のときの読み方では読めない (英字の列の名前に整えた表で学習した)
const failed: ChainReading = {
  recorded: {},
  shape,
  needs: [
    { column: 'date', parts: ['天気'] },
    { column: 'temp_mean', parts: ['天気'] },
  ],
  answers: [],
  error:
    '「天気」の段の読み方で読めません: jma.csv を表として読めません。先頭に説明の行がある CSV のようです。「読み方を決める」で、列の名前の行、データの始まる行、使う列を選ぶと読めます。',
  columns: [],
  rows: 0,
  missing: [],
}

// 欄を変えた後の確認を止めておく (確認が返るまで押せないことを見るため)
let hold: Promise<void> | null = null

const chainReading = vi.fn(
  async (_problem: string, body: { options?: ShapeOptions }): Promise<ChainReading> => {
    if (!body.options) return failed
    if (hold) await hold
    const names = body.options.names ?? []
    return {
      ...failed,
      error: null,
      columns: names,
      rows: 1,
      missing: ['date', 'temp_mean'].filter((name) => !names.includes(name)),
    }
  },
)

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      chainReading: (...args: unknown[]) =>
        chainReading(...(args as [string, { options?: ShapeOptions }])),
    },
  }),
)

describe('推論するファイルの読み方', () => {
  it('学習のときの読み方で読めなければ、案を入れた欄を開き、モデルの列の名前を選ぶと読めると出す', async () => {
    const onOptions = vi.fn()
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <ReadingPanel
          problem="c0ffee000001"
          bundles={{ 天気: 'w1' }}
          source="/data/jma.csv"
          onOptions={onOptions}
        />
      </QueryClientProvider>,
    )

    // 理由と, 案の行の番号 (1 から) と使う列
    expect(
      await screen.findByText(
        /学習のときの読み方では読めません。jma\.csv を表として読めません。先頭に説明の行がある CSV のようです。下の欄に/,
      ),
    ).toBeInTheDocument()
    // この欄へ案内する ML-EDA の文は出さない
    expect(screen.queryByText(/「読み方を決める」で/)).not.toBeInTheDocument()
    expect(screen.getByLabelText('列の名前の行')).toHaveValue(4)
    expect(screen.getByLabelText('データの始まる行')).toHaveValue(7)
    expect(screen.getByLabelText('左から 3 列目 (平均気温(℃)) を使う')).not.toBeChecked()
    expect(
      await screen.findByText(/ファイルに無い列があります: date、temp_mean。/),
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        /見つけた列の行で「使う」に印を付け、「推論で使う名前」には、見つけた列にあたる名前 \(date、temp_mean のどれか\) を入れてください。/,
      ),
    ).toBeInTheDocument()
    expect(onOptions).toHaveBeenLastCalledWith(expect.anything(), false)

    // モデルの列の名前を選ぶと読める
    fireEvent.change(screen.getByLabelText('左から 1 列目 (年月日) の推論で使う名前'), {
      target: { value: 'date' },
    })
    fireEvent.change(screen.getByLabelText('左から 2 列目 (平均気温(℃)) の推論で使う名前'), {
      target: { value: 'temp_mean' },
    })
    expect(await screen.findByText('この読み方で、3 列、1 行を読めます。')).toBeInTheDocument()
    await waitFor(() =>
      expect(onOptions).toHaveBeenLastCalledWith(
        {
          header_row: 3,
          data_start: 6,
          columns: [0, 1, 3],
          names: ['date', 'temp_mean', '降水量の合計(mm)'],
          headers: [],
          header: null,
        },
        true,
      ),
    )

    // 欄を変えると, 確認が返るまでは前の結果で読めるとしない
    let release = () => {}
    hold = new Promise((resolve) => {
      release = resolve
    })
    fireEvent.change(screen.getByLabelText('左から 2 列目 (平均気温(℃)) の推論で使う名前'), {
      target: { value: 'temp_mean ' },
    })
    expect(onOptions).toHaveBeenLastCalledWith(expect.anything(), false)
    expect(await screen.findByText('読み方を確認しています。')).toBeInTheDocument()
    expect(onOptions).toHaveBeenLastCalledWith(expect.anything(), false)
    hold = null
    release()
    expect(await screen.findByText('この読み方で、3 列、1 行を読めます。')).toBeInTheDocument()
    await waitFor(() => expect(onOptions).toHaveBeenLastCalledWith(expect.anything(), true))

    // 学習のときの読み方に戻すと, 読み方を渡さない
    fireEvent.click(screen.getByRole('button', { name: '学習のときの読み方に戻す' }))
    expect(onOptions).toHaveBeenLastCalledWith(undefined, true)
    expect(screen.getByRole('button', { name: '読み方を変える' })).toBeInTheDocument()
  })
})
