import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, render, screen } from '@testing-library/react'

import type { Result, ShapeTold } from '../../api/types'
import { ShapeFile } from './ShapeFile'

const shape = vi.fn(async (_id: string, _row: number): Promise<ShapeTold> => told)

let told: ShapeTold

// 三角形 1 枚だけの面
const SOLID = {
  points: [
    [0, 0, 0],
    [1, 0, 0],
    [0, 0, 1],
  ],
  faces: [[0, 1, 2]],
  closed: false,
  coarse: false,
}

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      shape: (id: string, row: number) => shape(id, row),
      shapeUrl: (id: string, row: number) => `/api/results/${id}/artifacts/${row}/shape/file`,
    },
  }),
)

/** 形を取り出す式の結果 (form が無ければ, ほかの式の結果) の欄を描く */
function renderFile(form?: 'surface' | 'outline', row = 2) {
  const formula = {
    name: '部品',
    formula: 'u >= 0.5',
    whole: false,
    seed: null,
    sentences: [],
    ...(form && { shape: { form, relation: '>=', cell: [1, 1, 1] } }),
  }
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ShapeFile result={{ id: 'r1', formula } as unknown as Result} row={row} />
    </QueryClientProvider>,
  )
}

describe('立体か平面の形のファイルを受け取る欄', () => {
  beforeEach(() => {
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe() {}
        disconnect() {}
      },
    )
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
    shape.mockClear()
    told = {
      suffix: '.stl',
      made: true,
      sentences: ['x の長さ 6 の立体です。', '1 つの塊です。'],
      solid: SOLID,
    }
  })

  afterEach(() => {
    vi.restoreAllMocks()
    vi.unstubAllGlobals()
  })

  it('立体は大きさの文を添えて .stl で受け取れる', async () => {
    renderFile('surface')
    const link = await screen.findByRole('link', { name: '立体の .stl' })
    expect(link).toHaveAttribute('href', '/api/results/r1/artifacts/2/shape/file')
    expect(shape).toHaveBeenCalledWith('r1', 2)
    for (const text of told.sentences) expect(screen.getByText(text)).toBeInTheDocument()
  })

  it('立体は受け取る前に回して見られ、三角形を減らした図ではそのことを伝える', async () => {
    renderFile('surface')
    expect(await screen.findByRole('img', { name: '立体の図' })).toHaveAccessibleDescription(
      /^ドラッグか矢印キーで回し、.*0 で元に戻す。$/,
    )
    expect(screen.queryByText(/三角形を減らしています/)).toBeNull()
    cleanup()
    told = { ...told, solid: { ...SOLID, coarse: true } }
    renderFile('surface')
    expect(await screen.findByText(/図では三角形を減らしています/)).toBeInTheDocument()
  })

  it('平面の形は図面の .dxf で受け取れる', async () => {
    told = { ...told, suffix: '.dxf', solid: null }
    renderFile('outline')
    expect(await screen.findByRole('link', { name: '平面の形の .dxf (図面)' })).toBeInTheDocument()
    expect(screen.queryByRole('img')).toBeNull()
  })

  it('形が決まらない件では理由だけを出す', async () => {
    told = {
      suffix: '.stl',
      made: false,
      sentences: ['条件を満たすマスがありません。'],
      solid: null,
    }
    renderFile('surface')
    expect(await screen.findByText('条件を満たすマスがありません。')).toBeInTheDocument()
    expect(screen.queryByRole('link')).toBeNull()
  })

  it('ほかの式の結果では何も出さず、読み込みもしない', () => {
    renderFile()
    expect(screen.queryByRole('region')).toBeNull()
    expect(shape).not.toHaveBeenCalled()
  })
})
