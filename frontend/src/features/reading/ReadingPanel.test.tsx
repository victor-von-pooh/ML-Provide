import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'

import type { FileReading, ShapeOptions } from '../../api/types'
import { ReadingPanel } from './ReadingPanel'

// 気象庁の CSV の形 (1 行目に時刻, 4 行目に項目名, 6 行目に品質情報)
const shape: NonNullable<FileReading['shape']> = {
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
const failed: FileReading = {
  recorded: {},
  shape,
  needs: [
    { column: 'date', parts: ['天気'] },
    { column: 'temp_mean', parts: ['天気'] },
  ],
  answers: [],
  error:
    'jma.csv を表として読めません。先頭に説明の行がある CSV のようです。「読み方を決める」で、列の名前の行、データの始まる行、使う列を選ぶと読めます。',
  part: '天気',
  by_reading: true,
  columns: [],
  rows: 0,
  missing: [],
  columns_known: true,
}

// 欄を変えた後の確認を止めておく (確認が返るまで押せないことを見るため)
let hold: Promise<void> | null = null

/**
 * 確認の答え (読み方を渡さなければ読めない. 渡せば, データの始まる行が 100 行目より後なら「天気」
 * の段で読めず, 50 行目より後なら段ごとに読んだ行の数が違い, ほかは名前を付けた列のうち無い列を返す)
 */
async function answer(body: { options?: ShapeOptions }): Promise<FileReading> {
  if (!body.options) return failed
  if (hold) await hold
  if ((body.options.data_start ?? 0) >= 100) {
    return {
      ...failed,
      // ML-EDA の文 (行の番号は上から 1 で数える)
      error: `jma.csv には、データの始まる行 (上から ${(body.options.data_start ?? 0) + 1} 行目) より後に行がありません。データの始まる行を選び直してください。`,
    }
  }
  if ((body.options.data_start ?? 0) >= 50) {
    return {
      ...failed,
      part: null,
      by_reading: false,
      error:
        '段ごとに読んだ行の数が違います。各段の推論パッケージで、ファイルの読み込みの設定を確認してください。',
    }
  }
  const names = body.options.names ?? []
  return {
    ...failed,
    error: null,
    part: null,
    by_reading: false,
    columns: names,
    rows: 1,
    missing: ['date', 'temp_mean'].filter((name) => !names.includes(name)),
  }
}

const chainReading = vi.fn((_problem: string, body: { options?: ShapeOptions }) => answer(body))

// 推論パッケージ 1 つの推論の確認 (段をつなぐ推論と同じ形で, 読めなかった段と要る列の段は無い)
const bundleReading = vi.fn(
  async (_bundle: string, body: { options?: ShapeOptions }): Promise<FileReading> => {
    const reading = await answer(body)
    return {
      ...reading,
      part: null,
      needs: reading.needs.map((need) => ({ ...need, parts: [] })),
    }
  },
)

beforeEach(() => {
  chainReading.mockClear()
  bundleReading.mockClear()
})

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      chainReading: (...args: unknown[]) =>
        chainReading(...(args as [string, { options?: ShapeOptions }])),
      bundleReading: (...args: unknown[]) =>
        bundleReading(...(args as [string, { options?: ShapeOptions }])),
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
          target={{
            problem: 'c0ffee000001',
            bundles: { 天気: 'w1' },
            parts: [{ index: 0, id: '天気' }],
          }}
          source="/data/jma.csv"
          onOptions={onOptions}
        />
      </QueryClientProvider>,
    )

    // 理由と, 案の行の番号 (1 から) と使う列 (問い合わせ先は段をつなぐ推論の API だけ)
    expect(
      await screen.findByText(
        '1 段目「天気」を学習のときの読み方で読むと、jma.csv を表として読めません。先頭に説明の行がある CSV のようです。下の欄に、このファイルから作った読み方の案を入れました。列の名前の行、データの始まる行、使う列と名前を確認してください。',
      ),
    ).toBeInTheDocument()
    expect(chainReading).toHaveBeenCalledWith('c0ffee000001', {
      bundles: { 天気: 'w1' },
      source: '/data/jma.csv',
      options: undefined,
    })
    expect(bundleReading).not.toHaveBeenCalled()
    // この欄へ案内する ML-EDA の文は出さない
    expect(screen.queryByText(/「読み方を決める」で/)).not.toBeInTheDocument()
    expect(screen.getByLabelText('列の名前の行')).toHaveValue(4)
    expect(screen.getByLabelText('データの始まる行')).toHaveValue(7)
    // 先頭の行の表の印. 列の名前の行の印は ML-EDA の読み込みの設定 header の名前
    const raw = within(screen.getByRole('table', { name: 'ファイルの先頭の行' }))
    expect(raw.getByRole('row', { name: /^4 列の名前の行/ })).toBeInTheDocument()
    expect(raw.getByRole('row', { name: /^7 データの始まり/ })).toBeInTheDocument()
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

    // 欄で決めた読み方で読めないときも, どの段で読めなかったかを残す
    fireEvent.change(screen.getByLabelText('データの始まる行'), { target: { value: '500' } })
    expect(
      await screen.findByText(
        '1 段目「天気」をこの読み方で読むと、jma.csv には、データの始まる行 (上から 500 行目) より後に行がありません。データの始まる行を選び直してください。',
      ),
    ).toBeInTheDocument()

    // 段ごとに読んだ行の数が違うのは読み方でない理由なので, 頭を付けずに出す
    fireEvent.change(screen.getByLabelText('データの始まる行'), { target: { value: '60' } })
    expect(
      await screen.findByText(
        '段ごとに読んだ行の数が違います。各段の推論パッケージで、ファイルの読み込みの設定を確認してください。',
      ),
    ).toBeInTheDocument()

    // 学習のときの読み方に戻すと, 読み方を渡さない
    fireEvent.click(screen.getByRole('button', { name: '学習のときの読み方に戻す' }))
    expect(onOptions).toHaveBeenLastCalledWith(undefined, true)
    expect(screen.getByRole('button', { name: '読み方を変える' })).toBeInTheDocument()
  }, 15_000)

  it('推論パッケージ 1 つの推論でも、同じ文で読めない理由を出し、案の欄から読める読み方を決める', async () => {
    const onOptions = vi.fn()
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <ReadingPanel target={{ bundle: 'b1' }} source="/data/jma.csv" onOptions={onOptions} />
      </QueryClientProvider>,
    )

    // 段をつなぐ推論と同じ文 (段の名前だけが無い)
    expect(
      await screen.findByText(
        '学習のときの読み方では、jma.csv を表として読めません。先頭に説明の行がある CSV のようです。下の欄に、このファイルから作った読み方の案を入れました。列の名前の行、データの始まる行、使う列と名前を確認してください。',
      ),
    ).toBeInTheDocument()
    expect(bundleReading).toHaveBeenCalledWith('b1', {
      source: '/data/jma.csv',
      options: undefined,
    })
    expect(chainReading).not.toHaveBeenCalled()
    expect(
      await screen.findByText(/ファイルに無い列があります: date、temp_mean。/),
    ).toBeInTheDocument()
    expect(onOptions).toHaveBeenLastCalledWith(expect.anything(), false)

    fireEvent.change(screen.getByLabelText('左から 1 列目 (年月日) の推論で使う名前'), {
      target: { value: 'date' },
    })
    fireEvent.change(screen.getByLabelText('左から 2 列目 (平均気温(℃)) の推論で使う名前'), {
      target: { value: 'temp_mean' },
    })
    expect(await screen.findByText('この読み方で、3 列、1 行を読めます。')).toBeInTheDocument()
    await waitFor(() => expect(onOptions).toHaveBeenLastCalledWith(expect.anything(), true))

    // 欄で決めた読み方で読めないときは, 「この読み方では、」につないで出す
    fireEvent.change(screen.getByLabelText('データの始まる行'), { target: { value: '500' } })
    expect(
      await screen.findByText(
        'この読み方では、jma.csv には、データの始まる行 (上から 500 行目) より後に行がありません。データの始まる行を選び直してください。',
      ),
    ).toBeInTheDocument()
    await waitFor(() => expect(onOptions).toHaveBeenLastCalledWith(expect.anything(), false))
    expect(chainReading).not.toHaveBeenCalled()
  }, 15_000)

  it('要る列が分からない推論パッケージでは、読めますと言い切らず、列は推論のときに分かると出す', async () => {
    bundleReading.mockResolvedValueOnce({
      ...failed,
      shape: null,
      needs: [],
      error: null,
      part: null,
      by_reading: false,
      columns: ['a'],
      rows: 30,
      columns_known: false,
    })
    const onOptions = vi.fn()
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <ReadingPanel target={{ bundle: 'b2' }} source="/data/new.csv" onOptions={onOptions} />
      </QueryClientProvider>,
    )
    expect(
      await screen.findByText(
        '学習のときと同じ読み方で 30 行を読めました。ただし、モデルが使う列がそろっているかは、推論のときに分かります。',
      ),
    ).toBeInTheDocument()
    expect(screen.queryByText(/読めます/)).not.toBeInTheDocument()
    await waitFor(() => expect(onOptions).toHaveBeenLastCalledWith(undefined, true))
  }, 15_000)

  it('文字コードと区切り文字を選び直すと、その値で案を作り直し、推論にもその値を渡す', async () => {
    // 推定した値 (UTF-8 とカンマ) では読めない
    const guessed: FileReading = {
      ...failed,
      shape: { ...shape, encoding: 'utf-8', sep: ',' },
      part: null,
      needs: failed.needs.map((need) => ({ ...need, parts: [] })),
    }
    // Shift_JIS で作り直した案 (列は 1 つ)
    const remade: FileReading = {
      ...guessed,
      error: null,
      shape: {
        rows: [['date'], ['2026/11/20']],
        options: { header_row: 0, data_start: 1, columns: [0], names: ['date'], headers: ['date'] },
        columns: [{ position: 0, header: 'date', note: '', values: ['2026/11/20'], used: true }],
        needed: false,
        encoding: 'cp932',
        sep: ',',
      },
      missing: ['temp_mean'],
    }
    bundleReading.mockImplementation(async (_bundle, body) => {
      const options = body.options as
        (ShapeOptions & { encoding?: string; sep?: string }) | undefined
      if (!options) return guessed
      if (options.sep === ';') return { ...remade, shape: null }
      return { ...remade, columns: options.names ?? [], rows: 1 }
    })
    const onOptions = vi.fn()
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
    render(
      <QueryClientProvider client={client}>
        <ReadingPanel target={{ bundle: 'b3' }} source="/data/sjis.csv" onOptions={onOptions} />
      </QueryClientProvider>,
    )

    // 推定した値を初めの値にし, 推定した値だと書く
    const encoding = await screen.findByLabelText(/文字コード/)
    expect(encoding).toHaveValue('utf-8')
    expect(screen.getByLabelText(/区切り文字/)).toHaveValue(',')
    expect(screen.getAllByText('ファイルから推定した値です。')).toHaveLength(2)

    // 文字コードを選ぶと, その値で案を聞き直して欄を作り直す
    fireEvent.change(encoding, { target: { value: 'cp932' } })
    expect(
      await screen.findByText(
        '選んだ値で、読み方の案を作り直しました。列の名前の行、データの始まる行、使う列と名前を確認してください。',
      ),
    ).toBeInTheDocument()
    expect(bundleReading).toHaveBeenCalledWith('b3', {
      source: '/data/sjis.csv',
      options: { encoding: 'cp932' },
    })
    expect(screen.getByLabelText(/文字コード/)).toHaveValue('cp932')
    // 変えた文字コードだけが選んだ値で, 区切り文字は推定のまま (ML-EDA が推定し続ける)
    expect(screen.getAllByText('ここで選んだ値です。')).toHaveLength(1)
    expect(screen.getAllByText('ファイルから推定した値です。')).toHaveLength(1)
    expect(screen.getByLabelText('列の名前の行')).toHaveValue(1)
    await waitFor(() =>
      expect(onOptions).toHaveBeenLastCalledWith(
        expect.objectContaining({ encoding: 'cp932', columns: [0] }),
        false,
      ),
    )
    expect(onOptions.mock.lastCall?.[0]).not.toHaveProperty('sep')
    // 区切り文字を選んでいなければ, 列が 1 つでも区切り文字の注意は出さない
    expect(screen.queryByText(/区切り文字が合っていない可能性があります。/)).toBeNull()

    // 選んだ区切り文字で列が 1 つしかなければ, 区切り文字が合っていない見込みを添える
    fireEvent.change(screen.getByLabelText(/区切り文字/), { target: { value: '|' } })
    expect(
      await screen.findByText(
        'この区切り文字では列が 1 つしかありません。区切り文字が合っていない可能性があります。',
      ),
    ).toBeInTheDocument()
    expect(screen.getAllByText('ここで選んだ値です。')).toHaveLength(2)

    // 表の形の行が見つからない値では, 選び直すよう出し, 推論させない
    fireEvent.change(screen.getByLabelText(/区切り文字/), { target: { value: ';' } })
    expect(
      await screen.findByText(
        'この文字コードと区切り文字では、ファイルに表の形の行が見つかりません。選び直してください。',
      ),
    ).toBeInTheDocument()
    await waitFor(() => expect(onOptions).toHaveBeenLastCalledWith(undefined, false))

    // 学習のときの読み方に戻すと, 推定した値に戻る
    fireEvent.click(screen.getByRole('button', { name: '学習のときの読み方に戻す' }))
    expect(await screen.findByLabelText(/文字コード/)).toHaveValue('utf-8')
    expect(screen.getAllByText('ファイルから推定した値です。')).toHaveLength(2)
  }, 15_000)
})
