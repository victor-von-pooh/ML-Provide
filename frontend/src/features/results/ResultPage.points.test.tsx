import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { PointSide, Result, ResultPoints, Rows } from '../../api/types'
import { MISSING_TONE, numberTone } from '../../lib/pointCloud'
import { ResultPage } from './ResultPage'

// 点群から, 点ごとに 3 つの値 (動いた量) を求めた 2 件の結果
const base: Result = {
  id: 'r1',
  bundle: { name: 'moved の予測', path: '/bundles/moved', target: null },
  bundle_id: 'b1',
  source: '/data/parts',
  created_at: '2026-01-01T00:00:00',
  task: null,
  rules: {},
  summary: { rows: 2, predicted: 2, skipped: 0 },
  sentences: ['2 件のうち 2 件を推論。'],
  columns: ['path', 'status', 'reason', 'artifact'],
  input_columns: [],
  kind: 'pointcloud',
  role: 'predict',
  output_form: 'array',
  column_output: false,
  output_array: { channel_axis: null, channels: ['moved の予測'], target_shape: [1, 512, 3] },
  point_shape: [3],
  formula: { name: 'moved の予測', formula: '予測', whole: false, seed: null, sentences: [] },
  artifacts: { directory: 'artifacts', column: 'artifact', format: 'npy', form: 'array', count: 2 },
}

/** 1 件の点の位置と値 (4 点のうち 1 点は位置が数でなく, 1 点は値が無い) */
const CLOUD: ResultPoints = {
  row: 0,
  name: 'shape/000.ply',
  shape: [3],
  side: 'prediction',
  sides: ['prediction'],
  points: [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 1],
  ],
  values: [0.5, null, 2.5],
  low: 0.5,
  high: 2.5,
  labels: null,
  errors: { rmse: null, mae: null, relative_l2: null },
  total: 4,
  lost: 1,
  note: null,
}

let result: Result = base
let cloud: ResultPoints = CLOUD
// 正解か差を選んだときに替わる値
let compared: Partial<Record<PointSide, Partial<ResultPoints>>> = {}

const resultPoints = vi.fn(
  async (
    _id: string,
    row: number,
    _part: number | null,
    side: PointSide,
  ): Promise<ResultPoints> => ({
    ...cloud,
    ...(side === 'prediction' ? {} : compared[side]),
    row,
    side,
    name: `shape/00${row}.ply`,
  }),
)

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(result),
      bundle: () => Promise.resolve({ id: 'b1', name: 'moved の予測', ok: true }),
      bundles: () => Promise.resolve([]),
      rows: () =>
        Promise.resolve({
          total: 2,
          offset: 0,
          columns: ['index', 'path', 'status'],
          rows: [{ index: 0, path: 'shape/000.ply', status: 'ok' }],
        } as unknown as Rows),
      resultPoints: (id: string, row: number, part: number | null, side: PointSide) =>
        resultPoints(id, row, part, side),
      artifactUrl: (id: string, index: number) => `/api/results/${id}/artifacts/${index}/file`,
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

// 最後に描いた点の色
let fills: string[] = []

beforeEach(() => {
  result = base
  cloud = CLOUD
  compared = {}
  fills = []
  resultPoints.mockClear()
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      disconnect() {}
    },
  )
  vi.stubGlobal('requestAnimationFrame', (draw: () => void) => {
    draw()
    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => {})
  const context = {
    fillStyle: '',
    setTransform: () => {
      fills = []
    },
    fillRect() {
      fills.push(this.fillStyle)
    },
  }
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context as never)
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

/** 結果の画面を描き, 点群のカードを返す */
async function renderCard(): Promise<HTMLElement> {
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
  const heading = await screen.findByRole('heading', { name: '1 件ごとの点群と求めた値' })
  await waitFor(() => expect(resultPoints).toHaveBeenCalled())
  return heading.closest<HTMLElement>('#result-made')!
}

describe('点群の点ごとの値の結果の画面', () => {
  it('渡した点群を値の大きさで色分けし、値の無い点は灰色にして、描いていない点の数を伝える', async () => {
    const card = within(await renderCard())
    expect(screen.getByText('点群の点ごとに、値を求めました。')).toBeInTheDocument()
    expect(
      await card.findByRole('img', { name: 'moved の予測で色分けした点群 (3 点)' }),
    ).toBeInTheDocument()
    expect(new Set(fills)).toEqual(new Set(['hsl(220 70% 50%)', MISSING_TONE, 'hsl(20 70% 50%)']))
    expect(
      card.getByRole('img', { name: 'moved の予測 の色。青が 0.5、赤が 2.5' }),
    ).toBeInTheDocument()
    expect(
      card.getByText(
        '4 点のうち 3 点を描いています。位置が数でない 1 点は、描いていません。灰色の点は、値がありません。',
      ),
    ).toBeInTheDocument()
    expect(card.getByRole('link', { name: '値の .npy' })).toHaveAttribute(
      'href',
      '/api/results/r1/artifacts/0/file',
    )
  })

  it('1 点に 3 つの値があれば、大きさか、見る値を選べ、件を替えても選んだままにする', async () => {
    const card = within(await renderCard())
    expect(resultPoints).toHaveBeenLastCalledWith('r1', 0, null, 'prediction')
    const select = card.getByLabelText('見る値')
    expect(
      within(select)
        .getAllByRole('option')
        .map((option) => option.textContent),
    ).toEqual(['大きさ (二乗の和の平方根)', '1 番目の値', '2 番目の値', '3 番目の値'])
    fireEvent.change(select, { target: { value: '1' } })
    await waitFor(() => expect(resultPoints).toHaveBeenLastCalledWith('r1', 0, 1, 'prediction'))
    fireEvent.change(card.getByLabelText('件 (#)'), { target: { value: '1' } })
    await waitFor(() => expect(resultPoints).toHaveBeenLastCalledWith('r1', 1, 1, 'prediction'))
    expect(await card.findByText('shape/001.ply')).toBeInTheDocument()
  })

  it('行列の値は、行と列で選べる', async () => {
    result = { ...base, point_shape: [2, 3] }
    const card = within(await renderCard())
    const names = within(card.getByLabelText('見る値')).getAllByRole('option')
    expect(names).toHaveLength(7)
    expect(names.at(-1)).toHaveTextContent('2 行 3 列の値')
  })

  it('種類の番号は番号ごとの色にし、番号ごとの点の数を並べる', async () => {
    result = { ...base, point_shape: [] }
    const labels = [1, 3].map((label) => ({ label, count: label }))
    cloud = { ...CLOUD, shape: [], values: [1, 3, 3], low: 1, high: 3, labels, lost: 0, total: 3 }
    const card = within(await renderCard())
    const list = await card.findByRole('list', { name: 'moved の予測 の番号ごとの点の数' })
    expect(
      within(list)
        .getAllByRole('listitem')
        .map((item) => item.textContent),
    ).toEqual(['番号 1: 1 点', '番号 3: 3 点'])
    expect(new Set(fills)).toEqual(new Set([numberTone(1), numberTone(3)]))
    expect(card.queryByLabelText('見る値')).not.toBeInTheDocument()
    expect(card.getByText('3 点を全て描いています。')).toBeInTheDocument()
  })

  it('点の位置を読めなければ、図の代わりに理由を出す', async () => {
    cloud = { ...CLOUD, points: null, values: [], lost: 0, note: '点群が見つかりません。' }
    const card = within(await renderCard())
    expect(await card.findByText('点群が見つかりません。')).toBeInTheDocument()
    expect(card.queryByRole('img')).not.toBeInTheDocument()
    // 正解の無いデータの結果では, 色にするものを選ぶボタンと誤差を出さない
    expect(card.queryByRole('group', { name: '図の色にするもの' })).not.toBeInTheDocument()
    expect(card.queryByText(/この件の誤差/)).not.toBeInTheDocument()
  })

  it('渡したデータに正解があれば、正解と差に切り替えて、どこで外れるかを見られる', async () => {
    cloud = {
      ...CLOUD,
      sides: ['prediction', 'target', 'diff'],
      values: [0.5, 1.5, 2.5],
      errors: { rmse: 0.75, mae: 0.5, relative_l2: 0.25 },
    }
    compared = {
      target: { values: [1.5, 1.5, 1.5] },
      diff: { values: [-1, 0, 1], low: -1, high: 1 },
    }
    const card = within(await renderCard())
    const sides = within(await card.findByRole('group', { name: '図の色にするもの' }))
    expect(sides.getAllByRole('button').map((button) => button.textContent)).toEqual([
      '求めた値',
      '正解',
      '差',
    ])
    expect(sides.getByRole('button', { name: '求めた値' })).toHaveAttribute('aria-pressed', 'true')
    expect(card.getByText(/^この件の誤差: RMSE 0.75、MAE 0.5、.+ 0.25$/)).toBeInTheDocument()
    expect(card.getByText(/求めた値と正解の色は、同じ範囲にそろえています。/)).toBeInTheDocument()

    fireEvent.click(sides.getByRole('button', { name: '正解' }))
    expect(
      await card.findByRole('img', { name: '正解で色分けした点群 (3 点)' }),
    ).toBeInTheDocument()
    expect(new Set(fills)).toEqual(new Set(['hsl(120 70% 50%)']))

    fireEvent.click(sides.getByRole('button', { name: '差' }))
    expect(
      await card.findByRole('img', { name: '差 (求めた値 − 正解) の色。青が -1、赤が 1' }),
    ).toBeInTheDocument()
    expect(card.getByText(/緑は差の無い所です。赤は求めた値が正解より大きい所/)).toBeInTheDocument()
    fireEvent.change(card.getByLabelText('見る値'), { target: { value: '1' } })
    await waitFor(() => expect(resultPoints).toHaveBeenLastCalledWith('r1', 0, 1, 'diff'))
    expect(await card.findByText(/この件の誤差 \(2 番目の値\): RMSE/)).toBeInTheDocument()
  })

  it('選んだ正解を読めなければ、理由を出し、求めた値に戻せる', async () => {
    cloud = { ...CLOUD, sides: ['prediction', 'target', 'diff'] }
    compared = { diff: { points: null, values: [], note: 'この件には正解がありません。' } }
    const card = within(await renderCard())
    const sides = within(await card.findByRole('group', { name: '図の色にするもの' }))
    fireEvent.click(sides.getByRole('button', { name: '差' }))
    expect(await card.findByText('この件には正解がありません。')).toBeInTheDocument()
    fireEvent.click(sides.getByRole('button', { name: '求めた値' }))
    expect(
      await card.findByRole('img', { name: 'moved の予測で色分けした点群 (3 点)' }),
    ).toBeInTheDocument()
  })
})
