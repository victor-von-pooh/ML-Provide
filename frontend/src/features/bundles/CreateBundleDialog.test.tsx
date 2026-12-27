import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react'

import type {
  BundleCreateBody,
  DatasetDescription,
  LearnedScale,
  PlaceVerdict,
} from '../../api/types'
import { StageContext } from '../../lib/stage'
import { CreateBundleDialog } from './CreateBundleDialog'

// 雑音から始まる組み込みの手順 (登録簿の値)
const ddim = {
  name: 'ddim',
  builtin: true,
  description: 'DDIM',
  start: 'noise',
  time: true,
  options: ['train_steps', 'eta'],
  defaults: { train_steps: 1000, eta: 0 },
}

// 説明の読み込みを止めておき, 読み終える時をテストで決める
const pending: Array<(value: DatasetDescription) => void> = []
const describeDataset = vi.fn(
  (_path: string) =>
    new Promise<DatasetDescription>((resolve) => {
      pending.push(resolve)
    }),
)

// 作る要求 (送った中身を確かめる. 作り終えない)
const createBundle = vi.fn((_body: BundleCreateBody) => new Promise<never>(() => {}))

// ML-Studio で選んだ問題をつなげるか (bad は推論に渡せない問題)
const projectProblem = vi.fn((project: string) =>
  project === 'slow'
    ? new Promise<never>(() => {})
    : Promise.resolve(
        project === 'bad'
          ? { usable: false, reason: '問題 bad は推論に渡せません' }
          : { usable: true, reason: null },
      ),
)

// 選んだ実験の, 数値の配列の正解の標準化 (他は記録から分からない)
const learned: Record<string, LearnedScale> = {
  '/scaled': { state: 'scaled', center: [300, 0], scale: [20, 0.01] },
  '/other': { state: 'scaled', center: [300], scale: [20] },
  '/plain': { state: 'plain', center: null, scale: null },
  '/unstated': { state: 'unstated', center: null, scale: null },
}

// 選んだ実験の判定 (/red は赤, /yellow は黄, 他は記録の無い灰)
const placeVerdict = vi.fn((path: string): Promise<PlaceVerdict> =>
  Promise.resolve({
    experiment: path,
    array_scale: learned[path] ?? { state: 'unknown', center: null, scale: null },
    verdict:
      path === '/red'
        ? {
            level: 'bad',
            title: '比べる相手を明らかに下回りました',
            text: 'テスト用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、いつも「no」と答えるだけで 75.0% 当たります。',
            chance: 'この差が偶然で起きる見込み: 50 回に 1 回ほど',
            reason: null,
            split: 'test',
            rows: 12,
            p_value: 0.0143,
          }
        : path === '/yellow'
          ? {
              level: 'unclear',
              title: '比べる相手と差があるとは言えません',
              text: 'テスト用の 12 行で、accuracy は 75.0% (9/12) でした。同じ 12 行で、いつも「no」と答えるだけで 75.0% 当たります。',
              chance: 'この差は偶然でもよく起きます',
              reason: null,
              split: 'test',
              rows: 12,
              p_value: 0.61,
            }
          : {
              level: 'unknown',
              title: '判定できません',
              text: null,
              chance: null,
              reason: '評価を記録していません',
              split: null,
              rows: null,
              p_value: null,
            },
  }),
)

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      info: () => Promise.resolve({ procedures: [ddim], max_procedure_steps: 1000 }),
      describeDataset: (path: string) => describeDataset(path),
      createBundle: (body: BundleCreateBody) => createBundle(body),
      projectProblem: (project: string) => projectProblem(project),
      // 選んだ問題の名前 (aaaa だけ名前を読める. 他は名前の無い問題)
      progress: (project: string) =>
        Promise.resolve({
          state: 'none',
          summary: '',
          back: null,
          problem_name: project === 'aaaa' ? '解約の予測' : null,
        }),
      placeVerdict: (path: string) => placeVerdict(path),
    },
  }),
)

/** ダイアログを描く (project は ML-Studio で選んだ問題) */
function renderDialog(project: string | null = null) {
  // jsdom は dialog の showModal を持たないので, 開いた目印だけ付ける
  HTMLDialogElement.prototype.showModal = function (this: HTMLDialogElement) {
    this.setAttribute('open', '')
  }
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <StageContext.Provider
        value={{
          project,
          onProjectChange: vi.fn(),
          embedded: project !== null,
          onProgressChange: vi.fn(),
        }}
      >
        <CreateBundleDialog onClose={vi.fn()} onCreated={vi.fn()} />
      </StageContext.Provider>
    </QueryClientProvider>,
  )
}

/** 列のデータセット (バージョン 1) の説明 */
const columns = { format_version: 1 } as DatasetDescription

/** 正解が 2 チャンネルの数値の配列のデータセットの説明 */
const arrays = {
  format_version: 1,
  array_target: { name: 'y', shape: [2, 6, 5], channels: ['y0', 'y1'] },
} as DatasetDescription

describe('学習の結果から作るダイアログ', () => {
  beforeEach(() => {
    pending.length = 0
    describeDataset.mockClear()
    createBundle.mockClear()
    window.localStorage.clear()
  })

  /** 列のデータセットの欄を埋めて「作る」を押せるまで待つ */
  async function fillColumns() {
    fireEvent.change(screen.getByLabelText('名前'), { target: { value: 'm' } })
    fireEvent.change(screen.getByLabelText('モデルの定義 (YAML か JSON)'), {
      target: { value: '/s.yaml' },
    })
    fireEvent.change(screen.getByLabelText('実験のフォルダか重みのファイル'), {
      target: { value: '/run' },
    })
    fireEvent.change(screen.getByLabelText('データセット (dataset.yaml が入ったフォルダ)'), {
      target: { value: '/a' },
    })
    await waitFor(() => expect(describeDataset).toHaveBeenCalledWith('/a'))
    pending.shift()?.(columns)
    const submit = screen.getByRole('button', { name: '作る' })
    await waitFor(() => expect(submit).toBeEnabled())
    return submit
  }

  it('ML-Studio で選んだ問題を、作る推論パッケージにつなぐ既定にし、外せる', async () => {
    renderDialog('aaaa')
    // 問題は名前で書き, 識別子は書かない
    const link = await screen.findByRole('checkbox', { name: /^選んだ問題「解約の予測」をつなぐ/ })
    expect(link).toBeChecked()
    expect(screen.queryByText(/aaaa/)).toBeNull()
    const submit = await fillColumns()
    fireEvent.click(submit)
    await waitFor(() => expect(createBundle).toHaveBeenCalledTimes(1))
    expect(createBundle.mock.calls[0]?.[0]).toMatchObject({ name: 'm', problem: 'aaaa' })
  })

  it('問題のつなぎを外すと、問題を渡さずに作る', async () => {
    renderDialog('aaaa')
    fireEvent.click(
      await screen.findByRole('checkbox', { name: /選んだ問題「解約の予測」をつなぐ/ }),
    )
    fireEvent.click(await fillColumns())
    await waitFor(() => expect(createBundle).toHaveBeenCalledTimes(1))
    expect(createBundle.mock.calls[0]?.[0].problem).toBeNull()
  })

  it('つなげるかを読み終えるまでは、つなぐ欄も理由も出さず、問題は渡して API に任せる', async () => {
    renderDialog('slow')
    await waitFor(() => expect(projectProblem).toHaveBeenCalledWith('slow'))
    expect(screen.queryByRole('checkbox', { name: /をつなぐ/ })).toBeNull()
    expect(screen.queryByText(/つながずに作ります/)).toBeNull()
    fireEvent.click(await fillColumns())
    await waitFor(() => expect(createBundle).toHaveBeenCalledTimes(1))
    expect(createBundle.mock.calls[0]?.[0].problem).toBe('slow')
  })

  it('推論に渡せない問題は、つなぐ欄を出さずに理由を添え、問題は渡して API に任せる', async () => {
    renderDialog('bad')
    expect(
      // 名前を読めないので「選んだ問題」とだけ書く
      await screen.findByText(/^選んだ問題はつながずに作ります: 問題 bad は推論に渡せません/),
    ).toBeInTheDocument()
    expect(screen.queryByRole('checkbox', { name: /をつなぐ/ })).toBeNull()
    fireEvent.click(await fillColumns())
    await waitFor(() => expect(createBundle).toHaveBeenCalledTimes(1))
    expect(createBundle.mock.calls[0]?.[0].problem).toBe('bad')
  })

  it('ML-Studio で問題を選んでいなければ、つなぐ欄を出さず問題を渡さない', async () => {
    renderDialog()
    expect(screen.queryByRole('checkbox', { name: /をつなぐ/ })).toBeNull()
    fireEvent.click(await fillColumns())
    await waitFor(() => expect(createBundle).toHaveBeenCalledTimes(1))
    expect(createBundle.mock.calls[0]?.[0].problem).toBeNull()
  })

  it('データセットの説明を読む間と、欄が読んだ場所と違う間は「作る」を押せない', async () => {
    renderDialog()
    fireEvent.change(screen.getByLabelText('名前'), { target: { value: 'm' } })
    fireEvent.change(screen.getByLabelText('モデルの定義 (YAML か JSON)'), {
      target: { value: '/s.yaml' },
    })
    fireEvent.change(screen.getByLabelText('実験のフォルダか重みのファイル'), {
      target: { value: '/run' },
    })
    const dataset = screen.getByLabelText('データセット (dataset.yaml が入ったフォルダ)')
    const submit = screen.getByRole('button', { name: '作る' })

    // 打った直後 (読む前) と読んでいる間は押せない
    fireEvent.change(dataset, { target: { value: '/a' } })
    expect(submit).toBeDisabled()
    expect(screen.getByRole('status')).toHaveTextContent('データセットの説明を読み込んでいます')
    await waitFor(() => expect(describeDataset).toHaveBeenCalledWith('/a'))
    expect(submit).toBeDisabled()

    // 読み終えると押せる
    pending.shift()?.(columns)
    await waitFor(() => expect(submit).toBeEnabled())
    expect(screen.queryByRole('status')).toBeNull()

    // 別の場所に変えると, その説明を読み終えるまで押せない
    fireEvent.change(dataset, { target: { value: '/b' } })
    expect(submit).toBeDisabled()
    await waitFor(() => expect(describeDataset).toHaveBeenCalledWith('/b'))
    expect(submit).toBeDisabled()
    pending.shift()?.(columns)
    await waitFor(() => expect(submit).toBeEnabled())
  })

  it('赤の実験は判定と「承知の上で作る」を出し、黄の実験は注意を添え、灰は今のまま', async () => {
    renderDialog()
    await fillColumns()
    const weights = screen.getByLabelText('実験のフォルダか重みのファイル')
    // 赤: 見出し, 数の文, 偶然の見込みと, 「作る」の代わりの「承知の上で作る」
    fireEvent.change(weights, { target: { value: '/red' } })
    const held = await screen.findByRole('button', { name: '承知の上で作る' })
    await waitFor(() => expect(held).toBeEnabled())
    expect(screen.getByText('比べる相手を明らかに下回りました')).toBeInTheDocument()
    expect(screen.getByText(/いつも「no」と答えるだけで 75.0% 当たります/)).toBeInTheDocument()
    expect(screen.getByText('この差が偶然で起きる見込み: 50 回に 1 回ほど')).toBeInTheDocument()
    expect(held).toHaveAccessibleDescription(/比べる相手を明らかに下回りました/)
    expect(screen.queryByRole('button', { name: '作る' })).toBeNull()
    // 黄: 「作る」のまま, 注意の見出しと数の文
    fireEvent.change(weights, { target: { value: '/yellow' } })
    const submit = await screen.findByRole('button', { name: '作る' })
    await waitFor(() => expect(submit).toBeEnabled())
    expect(screen.getByText(/注意: 比べる相手と差があるとは言えません/)).toBeInTheDocument()
    // 灰: 判定を出さない
    fireEvent.change(weights, { target: { value: '/run' } })
    await waitFor(() => expect(placeVerdict).toHaveBeenCalledWith('/run'))
    await waitFor(() => expect(submit).toBeEnabled())
    expect(screen.queryByText(/比べる相手/)).toBeNull()
    // 承知の上で作ると, いつもと同じ要求を送る
    fireEvent.change(weights, { target: { value: '/red' } })
    fireEvent.click(await screen.findByRole('button', { name: '承知の上で作る' }))
    await waitFor(() => expect(createBundle).toHaveBeenCalledTimes(1))
    expect(createBundle.mock.calls[0]?.[0]).toMatchObject({ name: 'm', weights: '/red' })
  })

  it('実験の判定を読む間と、欄が読んだ場所と違う間は作れない', async () => {
    renderDialog()
    const submit = await fillColumns()
    fireEvent.change(screen.getByLabelText('実験のフォルダか重みのファイル'), {
      target: { value: '/red' },
    })
    expect(submit).toBeDisabled()
    expect(await screen.findByRole('button', { name: '承知の上で作る' })).toBeEnabled()
  })

  it('ノイズだけの推論パッケージのエラーに、繰り返しの手順、出力の形、入力の出どころの欄の名前が付く', async () => {
    renderDialog()
    fireEvent.click(screen.getByLabelText('ノイズだけから作る (データセットを使わない)'))
    const procedure = screen.getByLabelText(/^手順 \(登録簿の名前/)
    await waitFor(() => expect(procedure).toContainHTML('ddim'))
    fireEvent.change(procedure, { target: { value: 'ddim' } })
    fireEvent.change(screen.getByLabelText(/^回数/), { target: { value: '1001' } })
    fireEvent.change(screen.getByLabelText('出力の形 (必要です)'), { target: { value: 'vector' } })
    fireEvent.change(screen.getByLabelText(/^1 件の形/), { target: { value: '0' } })
    expect(
      screen.getByText('「繰り返しの手順」: 手順の回数は 1,000 回までです'),
    ).toBeInTheDocument()
    expect(screen.getByText(/^「出力の形」: 1 件の形は正の整数の並び/)).toBeInTheDocument()
    expect(
      screen.getByText(/^「モデルの入力ごとの出どころ」: モデルの入力の名前/),
    ).toBeInTheDocument()
  })

  /** 正解が数値の配列のデータセットと, 実験の欄を埋め, 学習の記録を読むまで待つ */
  async function fillArrays(run: string) {
    fireEvent.change(screen.getByLabelText('名前'), { target: { value: 'm' } })
    fireEvent.change(screen.getByLabelText('モデルの定義 (YAML か JSON)'), {
      target: { value: '/s.yaml' },
    })
    fireEvent.change(screen.getByLabelText(/^データセット/), { target: { value: '/a' } })
    await waitFor(() => expect(describeDataset).toHaveBeenCalledWith('/a'))
    pending.shift()?.(arrays)
    await chooseRun(run)
    return screen.getByRole('button', { name: '作る' })
  }

  /** 実験を選び, 学習の記録を読むまで待つ */
  async function chooseRun(run: string) {
    fireEvent.change(screen.getByLabelText(/^実験のフォルダ/), { target: { value: run } })
    const group = await screen.findByRole('group', { name: '予測の値の単位' })
    await waitFor(() =>
      expect(group).toHaveTextContent(/学習の記録によると|分かりません|ありません/),
    )
  }

  it('標準化して学習した実験なら、何も選ばなくても、学習の記録の値で元の単位に戻す', async () => {
    renderDialog()
    // データセットを読む前は, 単位の欄を出さない
    expect(screen.queryByRole('group', { name: '予測の値の単位' })).toBeNull()
    const submit = await fillArrays('/scaled')
    expect(
      screen.getByRole('radio', { name: '学習の記録にある値で、元の単位に戻す' }),
    ).toBeChecked()
    await waitFor(() => expect(submit).toBeEnabled())
    fireEvent.click(submit)
    await waitFor(() => expect(createBundle).toHaveBeenCalledTimes(1))
    expect(createBundle.mock.calls[0]?.[0]).toMatchObject({
      form: 'array',
      target_scale: { center: [300, 0], scale: [20, 0.01] },
    })
  })

  it('標準化せずに学習した実験なら、何も選ばなくても、戻さずに作る', async () => {
    renderDialog()
    const submit = await fillArrays('/plain')
    expect(screen.queryByRole('radio', { name: /元の単位に戻す$/ })).toBeNull()
    await waitFor(() => expect(submit).toBeEnabled())
    fireEvent.click(submit)
    await waitFor(() => expect(createBundle).toHaveBeenCalledTimes(1))
    expect(createBundle.mock.calls[0]?.[0]).toMatchObject({ form: 'array', target_scale: null })
  })

  it('学習のコードが戻す値を渡していない実験なら、戻さないを初めにし、戻す方も選べる', async () => {
    renderDialog()
    const submit = await fillArrays('/unstated')
    expect(screen.getByRole('radio', { name: '戻さない' })).toBeChecked()
    fireEvent.click(screen.getByRole('radio', { name: /^学習用の正解の平均と標準偏差で/ }))
    await waitFor(() => expect(submit).toBeEnabled())
    fireEvent.click(submit)
    await waitFor(() => expect(createBundle).toHaveBeenCalledTimes(1))
    expect(createBundle.mock.calls[0]?.[0]).toMatchObject({ target_scale: 'train' })
  })

  it('標準化したかが分からない実験と、チャンネルの数が違う実験では、選ぶまで作れない', async () => {
    renderDialog()
    const submit = await fillArrays('/w')
    const problem = '「予測の値の単位」: 標準化して学習したモデルかを確認して、選んでください'
    expect(await screen.findByText(problem)).toBeInTheDocument()
    expect(submit).toBeDisabled()
    fireEvent.click(screen.getByRole('radio', { name: '戻さない' }))
    expect(screen.getByText(/標準化されたままの値が出ます/)).toBeInTheDocument()
    await waitFor(() => expect(submit).toBeEnabled())
    // 実験を替えると, 前の実験のために選んだものは使わない
    await chooseRun('/other')
    expect(await screen.findByText(problem)).toBeInTheDocument()
    for (const radio of screen.getAllByRole('radio')) expect(radio).not.toBeChecked()
    expect(submit).toBeDisabled()
  })

  it('学習のコードで使った値は、チャンネルの数だけ書くまで作れない', async () => {
    renderDialog()
    const submit = await fillArrays('/w')
    fireEvent.click(screen.getByRole('radio', { name: /^学習のコードで使った値を書いて/ }))
    fireEvent.change(screen.getByLabelText(/^引いた値/), { target: { value: '300' } })
    fireEvent.change(screen.getByLabelText(/^割った値/), { target: { value: '8, 0.01' } })
    expect(submit).toBeDisabled()
    expect(
      screen.getByText(
        '「予測の値の単位」: 引いた値をチャンネルの順 (y0, y1) に 2 個の数で書いてください',
      ),
    ).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText(/^引いた値/), { target: { value: '300, 0' } })
    await waitFor(() => expect(submit).toBeEnabled())
    fireEvent.click(submit)
    await waitFor(() => expect(createBundle).toHaveBeenCalledTimes(1))
    expect(createBundle.mock.calls[0]?.[0].target_scale).toEqual({
      center: [300, 0],
      scale: [8, 0.01],
    })
  })

  it('正解が数値の配列でないデータセットでは、単位の欄も出力の形の数値の配列も出さず、前と同じ中身を送る', async () => {
    renderDialog()
    const submit = await fillColumns()
    expect(screen.queryByRole('group', { name: '予測の値の単位' })).toBeNull()
    const form = screen.getByLabelText(/^出力の形 \(正解の無い/)
    expect(within(form).queryByRole('option', { name: /数値の配列/ })).toBeNull()
    expect(within(form).getAllByRole('option')[0]).toHaveTextContent('タスクから決める')
    fireEvent.click(submit)
    await waitFor(() => expect(createBundle).toHaveBeenCalledTimes(1))
    expect(createBundle.mock.calls[0]?.[0]).toMatchObject({ form: null, target_scale: null })
  })

  it('出力の形に表は出さない (学習から作る推論パッケージだけ)', async () => {
    renderDialog()
    const form = screen.getByLabelText(/^出力の形 \(正解の無い/)
    expect(form).toContainHTML('vector')
    expect(form).not.toContainHTML('value="table"')
    fireEvent.click(screen.getByLabelText('ノイズだけから作る (データセットを使わない)'))
    const noData = screen.getByLabelText('出力の形 (必要です)')
    expect(noData).toContainHTML('vector')
    expect(noData).not.toContainHTML('value="table"')
  })

  it('列のデータセットのエラーには「役割と出力の形」の欄の名前が付く', async () => {
    renderDialog()
    fireEvent.change(screen.getByLabelText('データセット (dataset.yaml が入ったフォルダ)'), {
      target: { value: '/a' },
    })
    await waitFor(() => expect(describeDataset).toHaveBeenCalledWith('/a'))
    pending.shift()?.(columns)
    fireEvent.change(screen.getByLabelText(/^出力の形 \(正解の無い/), {
      target: { value: 'distribution' },
    })
    fireEvent.change(screen.getByLabelText(/^分布の水準/), { target: { value: '0.9, 0.1' } })
    expect(
      await screen.findByText(
        '「役割と出力の形」: 分布の水準は 0 から 1 の間の小さい順の数で書いてください',
      ),
    ).toBeInTheDocument()
  })
})
