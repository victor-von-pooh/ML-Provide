import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { ArrayChoices, Bundle, Description, ProblemState, Result } from '../../api/types'
import { BundlePage } from './BundlePage'

// 数値の配列の推論パッケージの画面で, 予測の値の単位の注意を出し, 配列のファイルを推論する

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

const description = {
  path: '/project/outputs/fields/2026-12-27/10-00-00/inference',
  name: '温度と速度',
  created_at: null,
  kind: 'array',
  task: 'regression',
  target: 'target',
  classes: [],
  features: [],
  text_column: null,
  reading: { loader: 'array', options: {} },
  steps: [],
  item_steps: [],
  model: { name: 'm', inputs: {}, output: null, kind: 'logits' },
  run: null,
  conclusion: {},
  check: null,
  notes: [],
  format_version: 23,
  role: 'predict',
  output: { form: 'array' },
  column_output: false,
  target_info: { kind: 'array' },
  items: null,
  readable: false,
} as unknown as Description

const bundle: Bundle = {
  id: 'b1',
  name: '温度と速度',
  path: description.path,
  managed: false,
  added_at: '2026-01-01T00:00:00',
  ok: true,
  error: null,
  description,
  uses_problem: false,
  value_unit: 'unsure',
  unit_note: {
    text: 'この推論パッケージは、予測を元の単位に戻す値を持っていません。',
    next: '標準化して学習した場合は、推論パッケージを作り直してください。',
  },
}

const problem = {
  path: null,
  linked: null,
  error: null,
  hint: null,
  hint_note: null,
  problem_id: null,
  hint_project: false,
} as ProblemState

/** 画面が受け取る推論パッケージ (テストごとに替える) */
let shown = bundle

beforeEach(() => {
  shown = bundle
  predict.mockClear()
  arrays.mockClear()
})

const predict = vi.fn((_id: string, _body: Record<string, unknown>) =>
  Promise.resolve({ id: 'r1' } as Result),
)

/** 渡したデータの中の, 入力と正解に選べる配列 */
const arrays = vi.fn((_id: string, _body: object) => Promise.resolve<ArrayChoices>(renamed))
const kinds = (...names: string[]) => names.map((name) => ({ name, shape: [2, 6, 5] }))
const renamed: ArrayChoices = {
  input: null,
  inputs: kinds('temp', 'answer'),
  targets: kinds('temp', 'answer'),
  others: [{ name: 'id', shape: [] }],
  options: {},
}

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      bundle: () => Promise.resolve(shown),
      bundles: () => Promise.resolve([shown]),
      results: () => Promise.resolve([]),
      bundleProblem: () => Promise.resolve(problem),
      info: () => new Promise(() => {}),
      testSplit: () => new Promise(() => {}),
      predict: (id: string, body: Record<string, unknown>) => predict(id, body),
      arrays: (id: string, body: object) => arrays(id, body),
    },
  }),
)

/** 推論パッケージの画面を描く */
function show() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <MemoryRouter initialEntries={['/bundles/b1']}>
        <Routes>
          <Route path="/bundles/:id" element={<BundlePage />} />
          <Route path="/results/:id" element={<p>結果の画面</p>} />
        </Routes>
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

describe('数値の配列の推論パッケージの画面', () => {
  it('値の単位の注意と、使えない欄の説明を出し、配列のファイルを推論できる', async () => {
    show()
    expect(await screen.findByText(bundle.unit_note?.text ?? '')).toBeInTheDocument()
    expect(
      screen.getByText(/渡したデータに正解の配列もあれば、RMSE を参考の数として出す。$/),
    ).toBeInTheDocument()
    expect(screen.getByText(/あれば RMSE を参考の数として出し、件ごとに/)).toBeInTheDocument()
    expect(screen.getByText(/1 件ごとの入力、正解、予測、差は結果の画面で/)).toBeInTheDocument()
    expect(screen.queryByText(/この推論パッケージでは/)).toBeNull()
    fireEvent.change(
      screen.getByLabelText(
        '推論するデータ (数値の配列の .npz か .npy か HDF5 のファイルか、それらを入れたフォルダ)',
      ),
      { target: { value: '/data/test.npz' } },
    )
    const run = screen.getByRole('button', { name: '推論する' })
    await waitFor(() => expect(run).toBeEnabled())
    fireEvent.click(run)
    expect(await screen.findByText('結果の画面')).toBeInTheDocument()
    expect(predict.mock.calls[0]?.[1]).toMatchObject({ source: '/data/test.npz' })
  })

  describe('配列の名前が学習のときと違って止まったとき', () => {
    const STOPPED = 'new.npz に配列 x がありません。'

    /** データの場所を書いて, 止まるまで推論する */
    async function stop() {
      predict.mockRejectedValueOnce(new Error(STOPPED))
      show()
      const place = await screen.findByLabelText(/^推論するデータ/)
      fireEvent.change(place, { target: { value: '/data/new.npz' } })
      expect(screen.queryByLabelText('入力の配列')).toBeNull()
      fireEvent.click(screen.getByRole('button', { name: '推論する' }))
      expect(await screen.findByText(STOPPED)).toBeInTheDocument()
      return place
    }

    it('使う配列を選んで、同じデータを推論できる', async () => {
      await stop()
      const input = await screen.findByLabelText('入力の配列')
      const target = screen.getByLabelText('正解の配列')
      expect(input).toHaveValue('')
      expect(target).toHaveValue('')
      expect(screen.getByText(/選べない配列: id$/)).toBeInTheDocument()
      // 選び始めたら, 前のエラーは消え, 欄は残る
      fireEvent.change(input, { target: { value: 'temp' } })
      expect(screen.queryByText(STOPPED)).toBeNull()
      fireEvent.change(target, { target: { value: 'answer' } })
      fireEvent.click(screen.getByRole('button', { name: '推論する' }))
      expect(await screen.findByText('結果の画面')).toBeInTheDocument()
      expect(predict.mock.calls[1]?.[1]).toEqual({
        source: '/data/new.npz',
        options: { input: 'temp', target: 'answer' },
      })
    })

    it('別のデータに替えたら、前のデータで選んだ配列は渡さない', async () => {
      const place = await stop()
      fireEvent.change(await screen.findByLabelText('入力の配列'), { target: { value: 'temp' } })
      fireEvent.change(place, { target: { value: '/data/other.npz' } })
      expect(screen.queryByLabelText('入力の配列')).toBeNull()
      fireEvent.click(screen.getByRole('button', { name: '推論する' }))
      expect(await screen.findByText('結果の画面')).toBeInTheDocument()
      expect(predict.mock.calls[1]?.[1]).toEqual({ source: '/data/other.npz' })
    })

    it('種類を当てる推論パッケージでも、入力の配列を選べる', async () => {
      shown = {
        ...bundle,
        description: {
          ...description,
          task: 'classification',
          classes: ['a', 'b'],
          output: { form: 'class' },
          column_output: true,
        } as unknown as Description,
      }
      arrays.mockResolvedValueOnce({ ...renamed, targets: [] })
      await stop()
      fireEvent.change(await screen.findByLabelText('入力の配列'), { target: { value: 'temp' } })
      expect(screen.queryByLabelText('正解の配列')).toBeNull()
      fireEvent.click(screen.getByRole('button', { name: '推論する' }))
      expect(await screen.findByText('結果の画面')).toBeInTheDocument()
      expect(predict.mock.calls[1]?.[1]).toMatchObject({ options: { input: 'temp' } })
    })

    it('入力が 1 つに決まるデータでは、名前のほかの理由なので欄を出さない', async () => {
      arrays.mockResolvedValueOnce({ ...renamed, input: 'x', inputs: kinds('x') })
      await stop()
      await waitFor(() => expect(arrays).toHaveBeenCalled())
      expect(screen.queryByText('データの中の、使う配列')).toBeNull()
    })
  })

  it.each([
    ['array', '正解の配列を渡しても、この推論パッケージでは比べない。'],
    ['audio', '正解の音声を渡しても、この推論パッケージでは比べない。'],
  ])('書いた式で求める %s の値では、正解と比べないことを推論の前に伝える', async (form, words) => {
    const formula = {
      name: '動いた量',
      formula: 'F(force)',
      whole: false,
      seed: null,
      sentences: ['求めた値は「動いた量」で、式は「F(force)」です。'],
    }
    shown = { ...bundle, description: { ...description, output: { form }, formula } as Description }
    show()
    expect(await screen.findByText(new RegExp(`${words}$`))).toBeInTheDocument()
    expect(screen.queryByText(/RMSE|SI-SDR/)).toBeNull()
    if (form !== 'array') return
    expect(
      screen.getByText(
        /正解の配列は無くてよい \(渡しても、この推論パッケージでは予測と比べない\)。/,
      ),
    ).toBeInTheDocument()
    expect(screen.getByText(/1 件ごとの入力と予測は結果の画面で見られます$/)).toBeInTheDocument()
  })

  it('書いた式の値でも、学習で正解とそのまま比べていれば、正解の誤差を出すことを伝える', async () => {
    const formula = {
      name: '動いた量',
      formula: 'F(force)',
      whole: false,
      seed: null,
      sentences: ['求めた値は「動いた量」で、式は「F(force)」です。'],
      truth: { data: 'target', compared: '差' },
    }
    shown = { ...bundle, description: { ...description, formula } as Description }
    show()
    expect(
      await screen.findByText(/正解の配列もあれば、RMSE を参考の数として出す。$/),
    ).toBeVisible()
    expect(screen.getByText(/1 件ごとの入力、正解、予測、差は結果の画面で/)).toBeVisible()
    expect(screen.queryByText(/この推論パッケージでは/)).toBeNull()
    expect(screen.getByText(/^渡したデータに正解の配列があれば比べます/)).toBeVisible()
    expect(screen.queryByText(/^比べません/)).toBeNull()
  })
})
