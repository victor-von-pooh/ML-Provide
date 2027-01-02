import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { ArrayChoices, Result, ResultArrays, Rows } from '../../api/types'
import type { ArrayViewData } from '../../components/array-view-utils'
import { isUnscaled, UNSCALED_ROWS_NOTE } from '../../lib/arrays'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 単位の違う 2 チャンネル (温度 y0 と速度 y1) の場を 3 件推論した結果
const base: Result = {
  id: 'r1',
  bundle: { name: '温度と速度', path: '/bundles/fields', target: 'target' },
  bundle_id: 'b1',
  source: '/data/test.npz',
  created_at: '2026-01-01T00:00:00',
  task: 'regression',
  rules: {},
  summary: { rows: 3, predicted: 3, skipped: 0 },
  sentences: ['3 件のうち 3 件を推論。', '予測の値の範囲は y0 が 235 から 363。'],
  overall_count: 2,
  columns: [
    'path',
    'target',
    'min',
    'target_min',
    'status',
    'reason',
    'artifact',
    'decision',
    'rmse',
    'rmse:y0',
    'rmse:y1',
  ],
  input_columns: [],
  kind: 'array',
  role: 'predict',
  output_form: 'array',
  column_output: false,
  output_array: { channel_axis: 0, channels: ['y0', 'y1'], target_shape: [2, 2, 2] },
  truth_metric: { rows: 3, value: 3.9, reason: null },
  value_unit: 'original',
  unit_note: null,
  artifacts: { directory: 'artifacts', column: 'artifact', format: 'npy', form: 'array', count: 3 },
  brief: {
    decided: '3 件を推論しました。',
    verdict: 'unknown',
    level: 'unknown',
    reason: '比べる相手が無いので判定していません。',
    next: '外れの大きい件から順に、どこがどれだけ外れているかを見てください。',
    points: ['渡したデータの 3 件で測った RMSE は 3.9 です。'],
    headline: '3 件を推論した',
    headline_note: null,
  },
}

// 正解と比べていない理由 (ML-Inference の文)
const NO_TRUTH = '渡したデータに正解の配列「y」が見つからないので、正解と比べていません。'

// 標準化されたままの値の注意 (バックエンドの文)
const UNIT_NOTE = {
  text: '予測は標準化されたままの値です。',
  next: '推論パッケージを作り直してください。',
}

let result: Result = base

/** チャンネルごとの RMSE (件 1 は y0 が, 件 2 は y1 が最も外れる) */
const three: Record<string, (number | null)[]> = {
  rmse: [2, 5, 3],
  'rmse:y0': [2.5, 7, 4],
  'rmse:y1': [0.001, 0.002, 0.009],
}

let errors = three

const rows = vi.fn(
  async (
    _id: string,
    params: { sort?: string; descending?: boolean; limit?: number; offset?: number },
  ): Promise<Rows> => {
    const order = (Object.values(errors)[0] ?? []).map((_, index) => index)
    const sort = params.sort
    if (sort) order.sort((a, b) => (errors[sort]?.[b] ?? 0) - (errors[sort]?.[a] ?? 0))
    const start = params.offset ?? 0
    const shown = order.slice(start, start + (params.limit ?? 3))
    return {
      total: order.length,
      offset: start,
      columns: ['index', ...(result.columns ?? [])],
      rows: shown.map((index) => ({
        index,
        path: `x[${index}]`,
        target: `y[${index}]`,
        min: 290,
        target_min: 295,
        status: 'ok',
        reason: '',
        artifact: `artifacts/00000${index}.npy`,
        decision: '',
        ...Object.fromEntries(
          Object.entries(errors).map(([name, values]) => [name, values[index] ?? null]),
        ),
      })),
      sort: sort ?? null,
      title_column: 'path',
      titles: shown.map((index) => `x[${index}]`),
    } as unknown as Rows
  },
)

/** 2×2 の切り口 */
function view(channels: string[], min: number, max: number): ArrayViewData {
  return {
    form: 'array',
    shape: [channels.length, 2, 2],
    channels,
    view: 'grid',
    slice: null,
    values: [
      [min, max],
      [max, min],
    ],
    min,
    max,
    reduced: false,
  }
}

/** 1 件の配列の見本 */
async function sample(
  _id: string,
  row: number,
  params: { side: 'input' | 'output'; channel: number; slice: number[] },
): Promise<ResultArrays> {
  if (params.side === 'input')
    return { row, name: `x[${row}]`, panels: { input: view(['x0', 'x1'], 280, 320) }, note: null }
  const target = view(['y0', 'y1'], 290, 310)
  const prediction = view(['y0', 'y1'], 291, 311)
  if (result.truth_metric?.reason)
    return {
      row,
      name: `x[${row}]`,
      panels: { prediction },
      note: result.truth_metric.reason,
      errors: { rmse: null, mae: null, relative_l2: null },
      gap: null,
    }
  if (isUnscaled(result.value_unit))
    return {
      row,
      name: `x[${row}]`,
      panels: { target, prediction },
      note: '予測が標準化されたままの値なので、差は出していません。',
      errors: { rmse: null, mae: null, relative_l2: null },
      gap: null,
    }
  const name = `rmse:y${params.channel}`
  return {
    row,
    name: `x[${row}]`,
    panels: { target, prediction, diff: view(['y0', 'y1'], -1, 2) },
    note: null,
    errors: { rmse: errors[name]?.[row] ?? null, mae: null, relative_l2: null },
    gap: { place: [1, 0], target: 290, prediction: 311 + params.channel, diff: 21 },
  }
}

/** 複素数の配列を大きさと位相に分けた切り口 (channels は分ける前の名前) */
function waveView(channels: string[], channel: number): ArrayViewData {
  const names = channels.flatMap((name) => [`${name} の大きさ`, `${name} の位相`])
  const phase = channel % 2 === 1
  return {
    ...(phase ? view(names, -Math.PI, Math.PI) : view(names, 1, 3)),
    shape: [channels.length, 2, 2],
    part: phase ? 'phase' : 'magnitude',
  }
}

/** 1 件の複素数の配列の見本 (入力は result.input_dtype が無ければ実数) */
async function waveSample(...args: Parameters<typeof sample>): Promise<ResultArrays> {
  const [, row, { side, channel }] = args
  const name = `x[${row}]`
  if (side === 'input') {
    const input = result.input_dtype
      ? waveView(['x0', 'x1'], channel)
      : view(['x0', 'x1'], 280, 320)
    return { row, name, panels: { input }, note: null }
  }
  const shown = waveView(['y0', 'y1'], channel)
  const own = Math.floor(channel / 2)
  return {
    row,
    name,
    panels: { target: shown, prediction: shown, diff: view(['y0', 'y1'], 0, 2) },
    note: null,
    errors: { rmse: errors[`rmse:y${own}`]?.[row] ?? null, mae: null, relative_l2: null },
    gap: {
      place: [1, 0],
      target: 3,
      prediction: 3,
      diff: 4 + own,
      target_phase: 0.5,
      prediction_phase: -2,
    },
  }
}

const resultArrays = vi.fn(sample)

/** 渡したデータの中の, 入力と正解に選べる配列 (無ければ, どれも空) */
const NONE: ArrayChoices = { input: null, inputs: [], targets: [], others: [], options: {} }
const kinds = (...names: string[]) => names.map((name) => ({ name, shape: [2, 2, 2] }))
const arrays = vi.fn(async (_id: string, _body: object) => NONE)
const predict = vi.fn(async (_id: string, _body: object) => ({ ...base, id: 'r2' }))

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(result),
      bundle: () => Promise.resolve({ id: 'b1', name: '温度と速度', ok: true }),
      bundles: () => Promise.resolve([]),
      rows: (id: string, params: Parameters<typeof rows>[1]) => rows(id, params),
      arrays: (id: string, body: object) => arrays(id, body),
      predict: (id: string, body: object) => predict(id, body),
      resultArrays: (id: string, row: number, params: Parameters<typeof resultArrays>[2]) =>
        resultArrays(id, row, params),
      artifactUrl: (id: string, index: number) => `/api/results/${id}/artifacts/${index}/file`,
      runUrl: (id: string, index: number) => `/api/results/${id}/runs/${index}/file`,
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

/** 結果の画面を描く */
function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/results/r1']}>
        <Routes>
          <Route path="/results/:id" element={<ResultPage />} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

/** 4 つの図のうち, 出ている図の見出し */
function figures(): string[] {
  return screen
    .getAllByRole('figure')
    .map((figure) => within(figure).getByRole('heading').textContent ?? '')
}

describe('数値の配列の結果の画面', () => {
  beforeEach(() => {
    result = base
    errors = three
    rows.mockClear()
    resultArrays.mockReset().mockImplementation(sample)
    arrays.mockReset().mockResolvedValue(NONE)
    predict.mockClear()
    // jsdom はキャンバスを描けない (描く部分は共通の部品のテストで確かめている)
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
  })

  afterEach(() => {
    vi.restoreAllMocks()
  })

  it('最も外れた件の入力、正解、予測、差を並べ、外れの大きい他の件へ替えられる', async () => {
    renderPage()
    expect(
      await screen.findByRole('heading', { name: '1 件ごとの入力、正解、予測' }),
    ).toBeInTheDocument()
    expect(screen.getByText('件ごとに、数値の配列を予測しました。')).toBeInTheDocument()
    // 初めは y0 の RMSE が最も大きい件 1
    expect(await screen.findByText(/^この件の誤差 \(y0\):/)).toHaveTextContent('RMSE 7')
    expect(figures()).toEqual(['入力', '正解', '予測', '差 (予測 − 正解)'])
    expect(screen.getByLabelText('件 (#)')).toHaveValue(1)
    expect(screen.getByText('x[1]', { selector: 'span' })).toBeInTheDocument()
    expect(
      screen.getByText('差が最も大きい所 (y0): 縦 1、横 0 (正解 290、予測 311、差 21)'),
    ).toBeInTheDocument()
    const worst = screen.getByRole('group', { name: '外れの大きい件 (y0 の RMSE の大きい順)' })
    expect(
      within(worst)
        .getAllByRole('button')
        .map((button) => button.textContent),
    ).toEqual(['#1 7', '#2 4', '#0 2.5'])
    // 正解と予測は 2 つを合わせた同じ範囲, 差は 0 を中心にした範囲で塗る
    const range = (name: string) => within(screen.getByRole('figure', { name }))
    expect(range('入力').getByText('値の範囲 280 から 320')).toBeInTheDocument()
    for (const name of ['正解', '予測']) {
      expect(range(name).getByText('311')).toBeInTheDocument()
      expect(range(name).getByText('290')).toBeInTheDocument()
    }
    // 説明には, 図ごとの範囲を書く
    expect(range('正解').getByText('値の範囲 290 から 310')).toBeInTheDocument()
    expect(range('予測').getByText('値の範囲 291 から 311')).toBeInTheDocument()
    const gap = range('差 (予測 − 正解)')
    expect(gap.getByText('2')).toBeInTheDocument()
    expect(gap.getByText('-2')).toBeInTheDocument()
    expect(gap.getByText('差の範囲 -1 から 2')).toBeInTheDocument()
    // 1 件の予測だけを見る前のカードは二重に出さない
    expect(screen.queryByRole('heading', { name: /^1 件の出力/ })).toBeNull()
    // 1 度に並べ切れるので, 送るボタンは出さない
    expect(screen.queryByRole('button', { name: '次の 5 件' })).toBeNull()
    fireEvent.click(within(worst).getByRole('button', { name: '#2 4' }))
    await waitFor(() => expect(screen.getByLabelText('件 (#)')).toHaveValue(2))
    expect(await screen.findByText(/^この件の誤差 \(y0\):/)).toHaveTextContent('RMSE 4')
    expect(screen.getByRole('link', { name: '予測の .npy' })).toHaveAttribute(
      'href',
      '/api/results/r1/artifacts/2/file',
    )
  })

  it('外れの大きい件は 5 件ずつ先へ送れ、正解の無い件は並べない', async () => {
    // 12 件のうち, 件 11 は正解が無く, 他は後の件ほど外れる
    errors = { 'rmse:y0': [...Array.from({ length: 11 }, (_, index) => index + 1), null] }
    result = {
      ...base,
      summary: { rows: 12, predicted: 12, skipped: 0 },
      truth_metric: { rows: 11, value: 3.9, reason: null },
    }
    renderPage()
    const worst = await screen.findByRole('group', { name: /^外れの大きい件/ })
    const names = () =>
      within(worst)
        .getAllByRole('button')
        .map((button) => button.textContent)
        .filter((text) => text?.startsWith('#'))
    expect(names()).toEqual(['#10 11', '#9 10', '#8 9', '#7 8', '#6 7'])
    expect(within(worst).getByRole('button', { name: '前の 5 件' })).toBeDisabled()
    fireEvent.click(within(worst).getByRole('button', { name: '次の 5 件' }))
    await waitFor(() => expect(names()).toEqual(['#5 6', '#4 5', '#3 4', '#2 3', '#1 2']))
    // 送るだけでは, 見ている件を変えない
    expect(screen.getByLabelText('件 (#)')).toHaveValue(10)
    fireEvent.click(within(worst).getByRole('button', { name: '次の 5 件' }))
    await waitFor(() => expect(names()).toEqual(['#0 1']))
    expect(within(worst).getByRole('button', { name: '次の 5 件' })).toBeDisabled()
  })

  it('入力と出力の形が違えば、出力のチャンネルを替えても入力は替えない', async () => {
    const input = { ...view(['x0', 'x1'], 280, 320), shape: [2, 4, 4] }
    const other: typeof resultArrays = vi.fn(async (_id, row, params) => {
      const data = view(['y0', 'y1'], 290, 310)
      return {
        row,
        name: null,
        panels: params.side === 'input' ? { input } : { target: data, prediction: data },
        note: null,
      }
    })
    resultArrays.mockImplementation(other)
    renderPage()
    const truth = await screen.findByRole('figure', { name: '正解' })
    fireEvent.click(within(truth).getByRole('button', { name: 'y1' }))
    await waitFor(() =>
      expect(resultArrays).toHaveBeenCalledWith('r1', 1, { side: 'output', channel: 1, slice: [] }),
    )
    expect(resultArrays).not.toHaveBeenCalledWith(
      'r1',
      1,
      expect.objectContaining({ side: 'input', channel: 1 }),
    )
  })

  it('複素数の配列は大きさと位相を切り替えて見せ、差には両方のずれを出す', async () => {
    result = {
      ...base,
      input_dtype: 'complex64',
      output_array: { ...base.output_array!, dtype: 'complex64' },
    }
    resultArrays.mockImplementation(waveSample)
    renderPage()
    const panel = (name: string) => within(screen.getByRole('figure', { name }))
    const pressed = (name: string) =>
      panel(name)
        .getAllByRole('button')
        .filter((button) => button.getAttribute('aria-pressed') === 'true')
        .map((button) => button.textContent)
    const DIFF = '差の大きさ (|予測 − 正解|)'
    expect(
      await screen.findByText(
        '差が最も大きい所 (y0): 縦 1、横 0 (正解 大きさ 3・位相 0.5、予測 大きさ 3・位相 -2、差の大きさ 4)',
      ),
    ).toBeInTheDocument()
    expect(figures()).toEqual(['入力', '正解', '予測', DIFF])
    // 差は 0 から上だけなので, 0 を中心にした 2 色にしない
    expect(panel(DIFF).getByText('値の範囲 0 から 2')).toBeInTheDocument()
    expect(panel('正解').getByText('値の範囲 1 から 3')).toBeInTheDocument()

    // 位相に替えても, 差と誤差と外れの順は同じチャンネルのまま
    fireEvent.click(panel('正解').getByRole('button', { name: 'y0 の位相' }))
    await waitFor(() => expect(pressed('予測')).toEqual(['y0 の位相']))
    expect(
      await screen.findAllByText(
        '位相 (ラジアン)。-π と π は同じ向きです。大きさが 0 に近い所の位相には意味がありません。',
      ),
    ).toHaveLength(3)
    expect(pressed('入力')).toEqual(['x0 の位相'])
    expect(pressed(DIFF)).toEqual(['y0'])
    expect(await screen.findByText(/^この件の誤差 \(y0\):/)).toHaveTextContent('RMSE 7')
    expect(
      screen.getByRole('group', { name: '外れの大きい件 (y0 の RMSE の大きい順)' }),
    ).toBeInTheDocument()

    // 差のチャンネルを替えると, 位相のまま他の図も同じチャンネルになる
    fireEvent.click(panel(DIFF).getByRole('button', { name: 'y1' }))
    await waitFor(() => expect(pressed('正解')).toEqual(['y1 の位相']))
    expect(pressed('入力')).toEqual(['x1 の位相'])
    expect(pressed(DIFF)).toEqual(['y1'])
    expect(await screen.findByText(/^差が最も大きい所 \(y1\):/)).toHaveTextContent('差の大きさ 5')
    expect(
      await screen.findByRole('group', { name: '外れの大きい件 (y1 の RMSE の大きい順)' }),
    ).toBeInTheDocument()

    // 件の一覧の値の範囲は大きさの値と分かる見出しにする
    expect(screen.getByRole('columnheader', { name: /正解の大きさの最小/ })).toBeInTheDocument()
    expect(screen.getByRole('columnheader', { name: /入力の大きさの最小/ })).toBeInTheDocument()
  })

  it('実数の入力から複素数を予測した結果では、入力は元のチャンネルだけを合わせる', async () => {
    result = { ...base, output_array: { ...base.output_array!, dtype: 'complex64' } }
    resultArrays.mockImplementation(waveSample)
    renderPage()
    const truth = await screen.findByRole('figure', { name: '正解' })
    fireEvent.click(within(truth).getByRole('button', { name: 'y1 の位相' }))
    const input = screen.getByRole('figure', { name: '入力' })
    await waitFor(() =>
      expect(within(input).getByRole('button', { name: 'x1' })).toHaveAttribute(
        'aria-pressed',
        'true',
      ),
    )
    // 実数の入力に無いチャンネル (3) は取りに行かない
    expect(resultArrays).not.toHaveBeenCalledWith(
      'r1',
      1,
      expect.objectContaining({ side: 'input', channel: 3 }),
    )
  })

  it('大きさから位相に替えても、送った先の外れの大きい件を並べたままにする', async () => {
    errors = { 'rmse:y0': Array.from({ length: 12 }, (_, index) => index) }
    result = {
      ...base,
      output_array: { ...base.output_array!, dtype: 'complex64' },
      summary: { rows: 12, predicted: 12, skipped: 0 },
      truth_metric: { rows: 12, value: 3.9, reason: null },
    }
    resultArrays.mockImplementation(waveSample)
    renderPage()
    const worst = await screen.findByRole('group', { name: /^外れの大きい件/ })
    fireEvent.click(within(worst).getByRole('button', { name: '次の 5 件' }))
    expect(await within(worst).findByRole('button', { name: '#6 6' })).toBeInTheDocument()
    const truth = screen.getByRole('figure', { name: '正解' })
    fireEvent.click(within(truth).getByRole('button', { name: 'y0 の位相' }))
    await waitFor(() =>
      expect(within(truth).getByRole('button', { name: 'y0 の位相' })).toHaveAttribute(
        'aria-pressed',
        'true',
      ),
    )
    expect(within(worst).getByRole('button', { name: '#6 6' })).toBeInTheDocument()
    expect(within(worst).queryByRole('button', { name: '#11 11' })).toBeNull()
  })

  it('3 次元の配列では、差が最も大きい所の切り口へ移れる', async () => {
    const volume: typeof resultArrays = vi.fn(async (_id, row, params) => {
      const slice = params.slice.length > 0 ? params.slice : [0]
      const data = { ...view(['y0', 'y1'], 0, 1), shape: [2, 5, 2, 2], slice }
      return {
        row,
        name: null,
        panels:
          params.side === 'input'
            ? { input: data }
            : { target: data, prediction: data, diff: data },
        note: null,
        errors: { rmse: 7, mae: null, relative_l2: null },
        gap: { place: [3, 1, 0], target: 0, prediction: 8, diff: 8 },
      }
    })
    resultArrays.mockImplementation(volume)
    renderPage()
    expect(
      await screen.findByText(/^差が最も大きい所 \(y0\): 軸 1 の位置 3、縦 1、横 0/),
    ).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'この切り口を見る' }))
    await waitFor(() =>
      expect(resultArrays).toHaveBeenCalledWith('r1', 1, {
        side: 'output',
        channel: 0,
        slice: [3],
      }),
    )
    await waitFor(() =>
      expect(screen.queryByRole('button', { name: 'この切り口を見る' })).toBeNull(),
    )
    // 同じ形の入力も, 同じ切り口にそろう
    const slider = (name: string) =>
      within(screen.getByRole('figure', { name })).getByRole('slider')
    expect(slider('差 (予測 − 正解)')).toHaveValue('3')
    await waitFor(() => expect(slider('入力')).toHaveValue('3'))
  })

  it('チャンネルを替えると、見ている件は変えずに、誤差と外れの大きい件をそのチャンネルにする', async () => {
    renderPage()
    await screen.findByText(/^この件の誤差 \(y0\):/)
    // 正解のチャンネルを替える (予測と差と, 同じ形の入力も同じチャンネルになる)
    const truth = screen.getByRole('figure', { name: '正解' })
    fireEvent.click(within(truth).getByRole('button', { name: 'y1' }))
    // 読み直す間は, y0 の誤差を y1 の誤差として出さない
    const error = await screen.findByText(/^この件の誤差 \(y1\):/)
    expect(error).not.toHaveTextContent('RMSE 7')
    await waitFor(() => expect(error).toHaveTextContent('RMSE 0.002'))
    expect(screen.getByLabelText('件 (#)')).toHaveValue(1)
    const worst = await screen.findByRole('group', {
      name: '外れの大きい件 (y1 の RMSE の大きい順)',
    })
    await waitFor(() =>
      expect(within(worst).getAllByRole('button')[0]).toHaveTextContent('#2 0.009'),
    )
    expect(resultArrays).toHaveBeenCalledWith('r1', 1, { side: 'output', channel: 1, slice: [] })
    const chosen = (name: string) =>
      within(screen.getByRole('figure', { name })).getByRole('button', { pressed: true })
    await waitFor(() => expect(chosen('入力')).toHaveTextContent('x1'))
    expect(chosen('差 (予測 − 正解)')).toHaveTextContent('y1')
    // 入力だけを替えても, 正解と予測は替わらない
    fireEvent.click(
      within(screen.getByRole('figure', { name: '入力' })).getByRole('button', { name: 'x0' }),
    )
    await waitFor(() => expect(chosen('入力')).toHaveTextContent('x0'))
    expect(chosen('正解')).toHaveTextContent('y1')
  })

  it('件の一覧は誤差の大きい順に並べ替えられ、見出しに列のキーを出さない', async () => {
    renderPage()
    const table = await screen.findByRole('table', { name: /^件の一覧/ })
    const headings = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent ?? '')
    expect(headings).toContain('y0 の RMSE')
    expect(headings).toContain('正解の最小')
    // 誤差は値の範囲より先に並べる
    expect(headings.indexOf('y0 の RMSE')).toBeLessThan(headings.indexOf('入力の最小'))
    for (const text of headings) expect(text).not.toMatch(/_|:|rmse/)

    const select = screen.getByLabelText('並べ替え')
    expect(
      within(select)
        .getAllByRole('option')
        .map((option) => option.textContent),
    ).toEqual(['件の順', 'RMSE の大きい順', 'y0 の RMSE の大きい順', 'y1 の RMSE の大きい順'])
    fireEvent.change(select, { target: { value: 'rmse:y1' } })
    await waitFor(() =>
      expect(rows).toHaveBeenCalledWith(
        'r1',
        expect.objectContaining({ offset: 0, sort: 'rmse:y1', descending: true }),
      ),
    )
  })

  it.each(['standardized', 'rescaled'] as const)(
    '元の単位でない予測 (%s) は注意を出し、差、誤差、誤差の並べ替えを出さない',
    async (unit) => {
      // バックエンドは標準化されたままの予測の結果の表に誤差の列を残さない
      errors = { min: [290, 290, 290] }
      result = {
        ...base,
        columns: (base.columns ?? []).filter((name) => !name.startsWith('rmse')),
        value_unit: unit,
        unit_note: UNIT_NOTE,
      }
      renderPage()
      expect(await screen.findByText(UNIT_NOTE.text)).toBeInTheDocument()
      expect(screen.getByText(UNIT_NOTE.next)).toBeInTheDocument()
      await screen.findByText('予測が標準化されたままの値なので、差は出していません。')
      expect(figures()).toEqual(['入力', '正解', '予測 (元の単位でない値)'])
      // 単位が違うので, 正解と予測の色の範囲は合わせない
      const range = (name: string) => within(screen.getByRole('figure', { name }))
      expect(range('正解').getByText('値の範囲 290 から 310')).toBeInTheDocument()
      expect(
        range('予測 (元の単位でない値)').getByText('値の範囲 291 から 311'),
      ).toBeInTheDocument()
      expect(screen.queryByText(/^この件の誤差/)).toBeNull()
      expect(screen.queryByText(/^差が最も大きい所/)).toBeNull()
      expect(screen.queryByRole('group', { name: /^外れの大きい件/ })).toBeNull()
      expect(screen.queryByLabelText('並べ替え')).toBeNull()
      expect(screen.getByText(UNSCALED_ROWS_NOTE)).toBeInTheDocument()
      const table = await screen.findByRole('table', { name: /^件の一覧/ })
      expect(within(table).queryByRole('columnheader', { name: /RMSE/ })).toBeNull()
    },
  )

  it('標準化されたままの予測では、表に誤差の列が残っている結果でも、外れの順を出さない', async () => {
    result = { ...base, value_unit: 'standardized', unit_note: UNIT_NOTE }
    renderPage()
    await screen.findByText('予測が標準化されたままの値なので、差は出していません。')
    // 最も外れた件でなく, 最初の件を出す
    expect(screen.getByLabelText('件 (#)')).toHaveValue(0)
    expect(screen.queryByRole('group', { name: /^外れの大きい件/ })).toBeNull()
  })

  it('チャンネルを替えて読み直す間は、前のチャンネルの数を出さず、外れの大きい件は初めから並べる', async () => {
    const many = Array.from({ length: 12 }, (_, index) => index + 1)
    errors = { 'rmse:y0': many, 'rmse:y1': many.map((value) => value * 10) }
    result = {
      ...base,
      summary: { rows: 12, predicted: 12, skipped: 0 },
      truth_metric: { rows: 12, value: 3.9, reason: null },
    }
    let finish = () => {}
    const waiting = new Promise<void>((resolve) => {
      finish = resolve
    })
    resultArrays.mockImplementation(async (id, row, params) => {
      if (params.side === 'output' && params.channel === 1) await waiting
      return sample(id, row, params)
    })
    renderPage()
    await screen.findByText(/^この件の誤差 \(y0\): RMSE 12/)
    fireEvent.click(await screen.findByRole('button', { name: '次の 5 件' }))
    await screen.findByRole('button', { name: '#6 7' })

    const truth = screen.getByRole('figure', { name: '正解' })
    fireEvent.click(within(truth).getByRole('button', { name: 'y1' }))
    expect(await screen.findByText('この件の誤差 (y1): 読み込み中')).toBeInTheDocument()
    expect(screen.queryByText(/^差が最も大きい所/)).toBeNull()
    finish()
    expect(await screen.findByText('この件の誤差 (y1): RMSE 120')).toBeInTheDocument()
    expect(screen.getByText(/^差が最も大きい所 \(y1\):/)).toHaveTextContent('予測 312')
    // 2 組目を見ていても, 新しいチャンネルで最も外れた件から並べ直す
    expect(await screen.findByRole('button', { name: '#11 120' })).toBeInTheDocument()
  })

  it('正解が無ければ、入力と予測と理由を並べ、誤差と外れの大きい件は出さない', async () => {
    result = {
      ...base,
      columns: (base.columns ?? []).filter((name) => !/^(rmse|target)/.test(name)),
      truth_metric: { rows: 0, value: null, reason: NO_TRUTH },
    }
    renderPage()
    expect(await screen.findByText(NO_TRUTH)).toBeInTheDocument()
    expect(screen.getByRole('heading', { name: '1 件ごとの入力と予測' })).toBeInTheDocument()
    expect(figures()).toEqual(['入力', '予測'])
    // 誤差が無いので, 最初の件を出す
    expect(screen.getByLabelText('件 (#)')).toHaveValue(0)
    expect(screen.queryByText(/^この件の誤差/)).toBeNull()
    expect(screen.queryByRole('group', { name: /^外れの大きい件/ })).toBeNull()
  })

  it('組の片方だけを使う式の結果では、入力の図に使った側の名前と場所を添える', async () => {
    let place: string | null = '温度/01.npy'
    resultArrays.mockImplementation(async (id, row, params) => {
      const answer = await sample(id, row, params)
      return params.side === 'input' ? { ...answer, given: { name: '温度', place } } : answer
    })
    renderPage()
    const input = await screen.findByRole('figure', { name: /^入力「温度」/ })
    expect(input).toHaveTextContent('温度/01.npy')
    expect(figures()).toEqual(['入力「温度」', '正解', '予測', '差 (予測 − 正解)'])
    cleanup()

    // 表の欄に書いた数を使ったときは, 場所が無いので名前だけ
    place = null
    renderPage()
    expect(await screen.findByRole('figure', { name: /^入力「温度」/ })).toBeInTheDocument()
    expect(screen.queryByText('温度/01.npy')).toBeNull()
  })

  it('件の名前が計算に使っていないファイルのものなら、件の番号のすぐ下で伝える', async () => {
    const name_note =
      '件の名前のファイルは計算に使っていません。計算に使った配列の場所は結果の表の「温度」の列にあります。'
    result = { ...base, name_note }
    renderPage()
    const [figure] = await screen.findAllByRole('figure')
    const note = screen.getByText(name_note)
    expect(screen.getByLabelText('件 (#)').compareDocumentPosition(note)).toBe(
      Node.DOCUMENT_POSITION_FOLLOWING,
    )
    expect(note.compareDocumentPosition(figure!)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
  })

  it('比べていない理由を理由の欄に出しているときは、同じ文を図の下で繰り返さない', async () => {
    result = {
      ...base,
      truth_metric: { rows: 0, value: null, reason: NO_TRUTH },
      brief: { ...base.brief!, points: [NO_TRUTH] },
    }
    renderPage()
    expect(
      await screen.findByText('正解と比べられないので、入力と予測だけを並べています。'),
    ).toBeInTheDocument()
    expect(screen.getAllByText(NO_TRUTH)).toHaveLength(1)
  })

  describe('正解の名前が学習のときと違うとき', () => {
    const RENAME = '比べるときは、入力を x、正解を y という名前で保存し直してください。'
    const reason = `${NO_TRUTH}${RENAME}`
    const card = () => screen.findByRole('region', { name: '正解の配列を選んで比べる' })

    beforeEach(() => {
      result = {
        ...base,
        truth_metric: { rows: 0, value: null, reason },
        brief: { ...base.brief!, reason, points: [reason] },
      }
    })

    it('正解の配列を選んで推論し直せて、保存し直すようには言わない', async () => {
      arrays.mockResolvedValue({
        input: 'x',
        inputs: kinds('x', 'truth'),
        targets: kinds('x', 'truth'),
        others: [{ name: 'depth', shape: [2, 2] }],
        options: { folders: 'pair' },
      })
      renderPage()
      const fields = within(await card())
      expect(arrays).toHaveBeenCalledWith('b1', { source: '/data/test.npz', options: undefined })
      // 入力のほかに 1 つだけなので, 選んである
      expect(fields.getByLabelText('入力の配列')).toHaveValue('x')
      expect(fields.getByLabelText('正解の配列')).toHaveValue('truth')
      expect(fields.getAllByRole('option', { name: 'truth (2 × 2 × 2)' })).toHaveLength(2)
      expect(fields.getByText(/選べない配列: depth \(2 × 2\)$/)).toBeInTheDocument()
      expect(screen.queryByText(/保存し直してください/)).toBeNull()
      expect(screen.getAllByText(/「正解の配列を選んで比べる」で、どの配列が/)).not.toHaveLength(0)
      fireEvent.click(fields.getByRole('button', { name: '正解と比べて推論し直す' }))
      await waitFor(() =>
        expect(predict).toHaveBeenCalledWith('b1', {
          source: '/data/test.npz',
          options: { folders: 'pair', input: 'x', target: 'truth' },
        }),
      )
    })

    it('正解にできる配列が 2 つ以上なら、選ぶまで推論し直せない', async () => {
      arrays.mockResolvedValue({
        ...NONE,
        input: 'x',
        inputs: kinds('x', 'truth', 'before'),
        targets: kinds('x', 'truth', 'before'),
      })
      renderPage()
      const fields = within(await card())
      const run = fields.getByRole('button', { name: '正解と比べて推論し直す' })
      const target = fields.getByLabelText('正解の配列')
      expect(target).toHaveValue('')
      expect(run).toBeDisabled()
      fireEvent.change(target, { target: { value: 'before' } })
      expect(run).toBeEnabled()
      // 正解に選んだ配列を入力に替えたら, 正解を選び直してもらう
      fireEvent.change(fields.getByLabelText('入力の配列'), { target: { value: 'before' } })
      expect(target).toHaveValue('')
      expect(run).toBeDisabled()
    })

    it.each([
      ['入力しか無い', { ...NONE, input: 'x', inputs: kinds('x'), targets: kinds('x') }, {}],
      [
        '前に選んで比べられなかった配列しか無い',
        { ...NONE, input: 'x', inputs: kinds('x', 'truth'), targets: kinds('x', 'truth') },
        { input: 'x', target: 'truth' },
      ],
    ])('%s データでは、選ぶ欄を出さずに直し方を出す', async (_name, found, options) => {
      arrays.mockResolvedValue(found)
      result = { ...result, options }
      renderPage()
      expect(await screen.findAllByText(new RegExp(RENAME))).not.toHaveLength(0)
      await waitFor(() => expect(arrays).toHaveBeenCalled())
      expect(screen.queryByRole('region', { name: '正解の配列を選んで比べる' })).toBeNull()
    })
  })

  it('無い件の番号を入れたら、理由を 1 度だけ出す', async () => {
    resultArrays.mockImplementation(async (id, row, params) => {
      if (row > 2) throw new Error(`件 ${row} が見つかりません。`)
      return sample(id, row, params)
    })
    renderPage()
    const field = await screen.findByLabelText('件 (#)')
    await waitFor(() => expect(field).toHaveValue(1))
    fireEvent.change(field, { target: { value: '99' } })
    expect(await screen.findByText('件 99 が見つかりません。')).toBeInTheDocument()
    await waitFor(() => expect(screen.queryByText('配列を読み込んでいます')).toBeNull())
    expect(screen.getAllByText('件 99 が見つかりません。')).toHaveLength(1)
    expect(screen.queryAllByRole('figure')).toHaveLength(0)
  })

  it('時刻ごとに分けた結果は計算ごとに 1 つの .npy を渡す', async () => {
    renderPage()
    await screen.findByLabelText('件 (#)')
    expect(screen.queryByLabelText('計算ごとの予測')).toBeNull()
    cleanup()

    result = {
      ...base,
      output_runs: [
        { name: '計算001', steps: 12, empty: 0 },
        { name: '計算002', steps: 12, empty: 3 },
        { name: '計算003', steps: 2, empty: 2 },
      ],
    }
    renderPage()
    const field = await screen.findByLabelText('計算ごとの予測')
    const link = () => screen.queryByRole('link', { name: '時刻の順に並べた .npy' })
    expect(link()).toHaveAttribute('href', '/api/results/r1/runs/0/file')
    expect(screen.queryByText(/推論できなかった時刻/)).toBeNull()
    fireEvent.change(field, { target: { value: '1' } })
    expect(link()).toHaveAttribute('href', '/api/results/r1/runs/1/file')
    expect(
      screen.getByText('推論できなかった時刻が 3 つあります。その時刻の値は NaN です。'),
    ).toBeInTheDocument()
    fireEvent.change(field, { target: { value: '2' } })
    expect(link()).toBeNull()
    expect(screen.getByText('この計算には、推論できた時刻がありません。')).toBeInTheDocument()
  })

  it('間引いた配列は間引いて表示していることを伝える', async () => {
    const thinned: typeof resultArrays = vi.fn(async (_id, row, params) => ({
      row,
      name: null,
      panels:
        params.side === 'input'
          ? { input: { ...view(['x'], 0, 1), shape: [1, 512, 512], reduced: true } }
          : { prediction: view(['y'], 0, 1) },
      note: null,
    }))
    resultArrays.mockImplementation(thinned)
    renderPage()
    expect(
      await screen.findByText('長い辺が 256 を超えるので、間引いて表示しています。'),
    ).toBeInTheDocument()
  })
})
