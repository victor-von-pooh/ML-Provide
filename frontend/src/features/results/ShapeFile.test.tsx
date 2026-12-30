import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'

import type { Result, ShapeTold } from '../../api/types'
import { ShapeFile } from './ShapeFile'

const shape = vi.fn(async (_id: string, _row: number): Promise<ShapeTold> => told)

let told: ShapeTold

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
    shape.mockClear()
    told = { suffix: '.stl', made: true, sentences: ['x の長さ 6 の立体です。', '1 つの塊です。'] }
  })

  it('立体は大きさの文を添えて .stl で受け取れる', async () => {
    renderFile('surface')
    const link = await screen.findByRole('link', { name: '立体の .stl' })
    expect(link).toHaveAttribute('href', '/api/results/r1/artifacts/2/shape/file')
    expect(shape).toHaveBeenCalledWith('r1', 2)
    for (const text of told.sentences) expect(screen.getByText(text)).toBeInTheDocument()
  })

  it('平面の形は図面の .dxf で受け取れる', async () => {
    told = { ...told, suffix: '.dxf' }
    renderFile('outline')
    expect(await screen.findByRole('link', { name: '平面の形の .dxf (図面)' })).toBeInTheDocument()
  })

  it('形が決まらない件では理由だけを出す', async () => {
    told = { suffix: '.stl', made: false, sentences: ['条件を満たすマスがありません。'] }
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
