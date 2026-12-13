import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'

import type { Result } from '../../api/types'
import { ResultTitleField } from './ResultTitleField'

const setTitle = vi.fn((id: string, title: string) => Promise.resolve({ id, title }))

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: { setTitle: (id: string, title: string) => setTitle(id, title) },
  }),
)

const result: Result = {
  id: 'r2',
  bundle: null,
  bundle_id: null,
  source: 'new.csv',
  created_at: null,
  task: 'classification',
  rules: {},
  summary: null,
  sentences: [],
  title: null,
  title_hint: '「傘」の段から rain の列を外した',
}

/** 名前の欄を描く */
function show(value: Result) {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <ResultTitleField result={value} />
    </QueryClientProvider>,
  )
}

describe('結果の名前の欄', () => {
  beforeEach(() => setTitle.mockClear())

  it('案をそのまま名前にできる', async () => {
    show(result)
    expect(screen.getByText('(前の結果との違いから作った案)')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: 'この名前にする' }))
    await vi.waitFor(() =>
      expect(setTitle).toHaveBeenCalledWith('r2', '「傘」の段から rain の列を外した'),
    )
  })

  it('学習・評価の段階で実験に付けた名前の案は、そうと分かる文を添えて、そのまま名前にできる', async () => {
    show({ ...result, title_hint: 'rain の列を足した', title_hint_source: 'experiment' })
    expect(screen.getByText('rain の列を足した')).toBeInTheDocument()
    expect(screen.getByText('(学習・評価の段階で実験に付けた名前)')).toBeInTheDocument()
    expect(screen.queryByText('(前の結果との違いから作った案)')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'この名前にする' }))
    await vi.waitFor(() => expect(setTitle).toHaveBeenCalledWith('r2', 'rain の列を足した'))
  })

  it('名前を書いて保存する (空白は整える)', async () => {
    show({ ...result, title_hint: null })
    expect(screen.getByText('まだ付けていません')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '名前を付ける' }))
    fireEvent.change(screen.getByLabelText('名前'), { target: { value: '  5 mm   以上 ' } })
    fireEvent.click(screen.getByRole('button', { name: '保存' }))
    await vi.waitFor(() => expect(setTitle).toHaveBeenCalledWith('r2', '5 mm 以上'))
  })

  it('長さを文字で数え、60 文字を超えると保存できない', () => {
    show({ ...result, title_hint: null })
    fireEvent.click(screen.getByRole('button', { name: '名前を付ける' }))
    const field = screen.getByLabelText('名前')
    fireEvent.change(field, { target: { value: '🌂'.repeat(60) } })
    expect(screen.getByRole('button', { name: '保存' })).toBeEnabled()
    fireEvent.change(field, { target: { value: '🌂'.repeat(61) } })
    expect(screen.getByRole('button', { name: '保存' })).toBeDisabled()
    expect(field).toHaveAccessibleDescription('名前は 60 文字までにしてください。')
    expect(field).toHaveAttribute('aria-invalid', 'true')
  })

  it('付けた名前を出し、変えられる', () => {
    show({ ...result, title: 'rain あり' })
    expect(screen.getByText('rain あり')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '名前を変える' })).toBeInTheDocument()
  })
})
