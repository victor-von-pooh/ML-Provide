import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type {
  Bundle,
  Description,
  ExperimentList,
  Policy,
  PolicyResult,
  ProblemState,
  ReadyPreview,
  Remeasure,
  Result,
} from '../../api/types'
import { BundlePage } from './BundlePage'
import { BundlesPage } from './BundlesPage'
import { PoliciesPage } from '../policies/PoliciesPage'
import { PolicyPage } from '../policies/PolicyPage'
import { BatchCard, PolicyResultPage } from '../policies/PolicyResults'
import { ResultPage } from '../results/ResultPage'
import { RemeasureCard } from '../results/RemeasureCard'
import { forgetTries } from '../../lib/autoRegister'
import { findAddWay } from '../../test/addWays'
import { StageContext } from '../../lib/stage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 段階の物が変わる操作 (推論パッケージを作る, 登録する, 外す, 問題をつなぐ, 予測誤差を戻す, 方策パッケージ) ごとに,
// 要求が通った後に onProgressChange を 1 度だけ呼ぶ

/** 表の分類の推論パッケージ */
const BUNDLE: Bundle = {
  id: 'b1',
  name: '解約の予測',
  path: '/bundles/b1',
  managed: true,
  added_at: '2026-01-01T00:00:00',
  ok: true,
  error: null,
  description: {
    path: '/bundles/b1',
    name: 'b1',
    created_at: null,
    kind: 'table',
    task: 'classification',
    target: 'label',
    classes: ['a', 'b'],
    features: [],
    text_column: null,
    reading: { loader: 'csv', options: {} },
    steps: [],
    item_steps: [],
    model: { name: 'm', inputs: {}, output: null, kind: 'logits' },
    run: null,
    conclusion: {},
    check: null,
    notes: [],
    format_version: 3,
    role: 'predict',
    output: { form: 'class' },
    column_output: true,
    target_info: { kind: 'column' },
    items: null,
    readable: true,
  } as unknown as Description,
  uses_problem: true,
}

/** つないでいない推論パッケージの問題の状態 */
const UNLINKED: ProblemState = {
  path: null,
  problem_id: null,
  linked: null,
  error: null,
  hint: null,
  hint_note: null,
  hint_project: false,
}

/** つないだ (が読めない) 問題の状態. 「つなぎを外す」を出す */
const LINKED: ProblemState = { ...UNLINKED, path: '/p/problem.yaml', error: '読めません' }

const EXPERIMENTS: ExperimentList = {
  problems: '/problems',
  projects: 1,
  truncated: false,
  experiments: [
    {
      path: '/project-a/outputs/run/1/inference',
      project: '/project-a',
      problem: '解約の予測',
      problem_ids: ['aaaa', 'cccc'],
      problems: [
        { id: 'aaaa', name: '解約の予測' },
        { id: 'cccc', name: '別の問題' },
      ],
      experiment: 'run/1',
      modified: '2026-01-02T00:00:00',
      bundle_id: null,
      verdict: {
        level: 'unknown',
        title: '判定できません',
        text: null,
        chance: null,
        reason: '判定に使う数の形が違います',
        split: null,
        rows: null,
        p_value: null,
      },
    },
  ],
}

const PREVIEW: ReadyPreview = {
  library: 'torchvision',
  model: 'resnet18',
  weights: 'IMAGENET1K_V1',
  classes: ['tench'],
  input: 'image',
  preprocess: { resize: 256, crop: 224, interpolation: 'bilinear', mean: [0], std: [1] },
  url: 'https://example.com/w.pth',
  file: 'w.pth',
  license: {
    license: 'mit',
    status: 'ok',
    redistributable: true,
    gated: false,
    alert: false,
    message: 'ライセンス: MIT',
    source: 'test',
    url: null,
  },
}

const POLICY = {
  id: 'p1',
  name: 'cartpole',
  path: '/outputs/cartpole/policy',
  added_at: '2026-01-01T00:00:00',
  ok: false,
  error: 'x',
  unused_keys: [],
  spec: null,
} as unknown as Policy

const RESULT: Result = {
  id: 'r1',
  bundle: { name: '来店数', path: '/bundles/shop' },
  bundle_id: 'b1',
  source: 'past.csv',
  created_at: null,
  task: 'regression',
  summary: null,
  sentences: [],
  columns: ['a', 'visitors', 'prediction'],
  has_target: true,
}

/** 方策でまとめて決めた結果 */
const POLICY_RESULT: PolicyResult = {
  id: 'pr1',
  policy_id: 'p1',
  policy: { name: 'cartpole', path: '/outputs/cartpole/policy' },
  source: '/data/obs.csv',
  created_at: '2026-01-01T00:00:00',
  rows: 0,
  counts: { ok: 0, clipped: 0, fallback: 0, stop: 0, handover: 0 },
}

/** 並べる推論パッケージ (ユーザーごとに並べる欄を出す) */
const RANK_BUNDLE: Bundle = {
  ...BUNDLE,
  description: {
    ...BUNDLE.description,
    rank: {
      users: 4,
      items: 6,
      width: 16,
      scale: 20,
      k: 3,
      columns: { user: 'member', item: 'item_id', reaction: 'qty' },
    },
  } as unknown as Description,
}

/** 探す推論パッケージ (似た写真を探す欄を出す) */
const SEARCH_BUNDLE: Bundle = {
  ...BUNDLE,
  description: {
    ...BUNDLE.description,
    search: {
      items: 10,
      width: 8,
      k: 5,
      max_latency_ms: null,
      labeled: false,
      root: null,
      evaluation: null,
    },
  } as unknown as Description,
}

const REMEASURE: Remeasure = {
  rows: 10,
  before: { coverage: { '80': 0.8, '90': 0.9 } },
  sentences: [],
  written: true,
  copied_to: null,
}

const A = vi.hoisted(() => {
  const bundleDescribed: { current: unknown } = { current: null }
  return {
    bundleDescribed,
    registerBundle: vi.fn(),
    autoRegister: vi.fn(),
    progress: vi.fn(),
    addSamples: vi.fn(),
    createBundle: vi.fn(),
    createReadyBundle: vi.fn(),
    deleteBundle: vi.fn(),
    restoreUncertainty: vi.fn(),
    linkProblem: vi.fn(),
    registerPolicy: vi.fn(),
    deletePolicy: vi.fn(),
    remeasure: vi.fn(),
    bundleProblem: vi.fn(),
    browse: vi.fn(),
    placeVerdict: vi.fn(),
    predict: vi.fn(),
    policyBatch: vi.fn(),
    deleteResult: vi.fn(),
    deletePolicyResult: vi.fn(),
  }
})

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      info: () => Promise.resolve({ ready_libraries: ['torchvision'], procedures: [] }),
      bundles: () => Promise.resolve([]),
      bundle: () => Promise.resolve(A.bundleDescribed.current),
      results: () => Promise.resolve([]),
      progress: (...args: unknown[]) => A.progress(...args),
      experiments: () => Promise.resolve(EXPERIMENTS),
      policyExperiments: () => Promise.resolve(EXPERIMENTS),
      policies: () => Promise.resolve([]),
      policy: () => Promise.resolve(POLICY),
      policyResults: () => Promise.resolve([]),
      readyPreview: () => Promise.resolve(PREVIEW),
      browse: (path: string) => A.browse(path),
      placeVerdict: (path: string) => A.placeVerdict(path),
      describeDataset: () => Promise.resolve({ format_version: 1 }),
      projectProblem: () => Promise.resolve({ usable: true, reason: null }),
      registerBundle: (...args: unknown[]) => A.registerBundle(...args),
      autoRegister: (...args: unknown[]) => A.autoRegister(...args),
      addSamples: () => A.addSamples(),
      createBundle: (...args: unknown[]) => A.createBundle(...args),
      createReadyBundle: (...args: unknown[]) => A.createReadyBundle(...args),
      deleteBundle: (...args: unknown[]) => A.deleteBundle(...args),
      restoreUncertainty: (...args: unknown[]) => A.restoreUncertainty(...args),
      linkProblem: (...args: unknown[]) => A.linkProblem(...args),
      bundleProblem: (...args: unknown[]) => A.bundleProblem(...args),
      registerPolicy: (...args: unknown[]) => A.registerPolicy(...args),
      deletePolicy: (...args: unknown[]) => A.deletePolicy(...args),
      remeasure: (...args: unknown[]) => A.remeasure(...args),
      predict: (...args: unknown[]) => A.predict(...args),
      // 学習のときと同じ読み方で読めるファイル
      bundleReading: () =>
        Promise.resolve({
          recorded: {},
          shape: null,
          needs: [],
          answers: [],
          error: null,
          columns: ['a'],
          rows: 3,
          missing: [],
          part: null,
          by_reading: false,
          columns_known: true,
        }),
      policyBatch: (...args: unknown[]) => A.policyBatch(...args),
      result: () => Promise.resolve(RESULT),
      rows: () => Promise.resolve({ total: 0, offset: 0, columns: RESULT.columns, rows: [] }),
      downloadUrl: (id: string) => `/api/results/${id}/download`,
      deleteResult: (...args: unknown[]) => A.deleteResult(...args),
      policyResult: () => Promise.resolve(POLICY_RESULT),
      policyResultRows: () => Promise.resolve({ total: 0, offset: 0, rows: [] }),
      policyResultDownloadUrl: (id: string) => `/api/policy-results/${id}/download`,
      deletePolicyResult: (...args: unknown[]) => A.deletePolicyResult(...args),
    },
  }),
)

/** ML-Studio に載せたときの形で, 進みの通知を数えながら描く */
function renderIn(
  element: React.ReactNode,
  path: string,
  route: string,
  project: string | null = null,
) {
  const onProgressChange = vi.fn()
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(
    <QueryClientProvider client={client}>
      <StageContext.Provider
        value={{ project, onProjectChange: vi.fn(), embedded: true, onProgressChange }}
      >
        <MemoryRouter initialEntries={[route]}>
          <Routes>
            <Route path={path} element={element} />
            <Route path="/bundles/:id" element={<BundlePage />} />
            <Route path="/chains/aaaa" element={<p>段をつなぐ画面</p>} />
            <Route path="*" element={<p>移った先</p>} />
          </Routes>
        </MemoryRouter>
      </StageContext.Provider>
    </QueryClientProvider>,
  )
  return onProgressChange
}

beforeEach(() => {
  HTMLDialogElement.prototype.showModal = function (this: HTMLDialogElement) {
    this.setAttribute('open', '')
  }
  vi.spyOn(window, 'confirm').mockReturnValue(true)
  A.bundleDescribed.current = BUNDLE
  A.bundleProblem.mockResolvedValue(UNLINKED)
  forgetTries()
  A.registerBundle.mockResolvedValue(BUNDLE)
  A.autoRegister.mockResolvedValue({
    created: false,
    bundle: null,
    problem_name: null,
    reason: null,
  })
  A.progress.mockResolvedValue({ state: 'none', summary: '', back: null })
  A.createReadyBundle.mockResolvedValue(BUNDLE)
  A.deleteBundle.mockResolvedValue(undefined)
  A.deletePolicy.mockResolvedValue(undefined)
  A.deleteResult.mockResolvedValue(undefined)
  A.deletePolicyResult.mockResolvedValue(undefined)
  A.registerPolicy.mockResolvedValue(POLICY)
  A.linkProblem.mockResolvedValue(UNLINKED)
  A.restoreUncertainty.mockResolvedValue(BUNDLE)
  A.remeasure.mockImplementation((_id: string, write: boolean) =>
    Promise.resolve({ ...REMEASURE, written: write }),
  )
  // 場所の元の実験の判定 (既定はたどれない灰)
  A.placeVerdict.mockResolvedValue({
    experiment: null,
    verdict: { ...EXPERIMENTS.experiments[0]!.verdict, reason: '元の実験をたどれません' },
  })
  A.browse.mockResolvedValue({
    path: '/b',
    parent: null,
    home: '/b',
    entries: [],
    truncated: false,
  })
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  vi.restoreAllMocks()
})

/** 1 度だけ呼ばれたことを待って確かめる (後からもう 1 度呼ばれないことも見る) */
/** 見出しの「…」のメニューを開いて操作を選ぶ (消す, 登録を外すはメニューの中にある) */
async function chooseFromMenu(label: string) {
  fireEvent.click(await screen.findByRole('button', { name: 'その他の操作' }))
  fireEvent.click(await screen.findByRole('menuitem', { name: label }))
}

async function calledOnce(onProgressChange: ReturnType<typeof vi.fn>) {
  await waitFor(() => expect(onProgressChange).toHaveBeenCalledTimes(1))
  // 残りの更新を流し切っても増えない
  await act(async () => {})
  expect(onProgressChange).toHaveBeenCalledTimes(1)
}

describe('段階の物が変わったときの onProgressChange', () => {
  it('見本の推論パッケージを入れると 1 度呼び、足した推論パッケージが無ければ呼ばない', async () => {
    A.addSamples.mockResolvedValueOnce([BUNDLE]).mockResolvedValueOnce([])
    const onProgressChange = renderIn(<BundlesPage />, '/', '/')
    fireEvent.click(await findAddWay('見本の推論パッケージを入れる'))
    await calledOnce(onProgressChange)
    fireEvent.click(await findAddWay('見本の推論パッケージを入れる'))
    await screen.findByText(/既に入っている/)
    expect(onProgressChange).toHaveBeenCalledTimes(1)
  })

  it('既製のモデルから推論パッケージを作ると 1 度呼ぶ', async () => {
    const onProgressChange = renderIn(<BundlesPage />, '/', '/')
    fireEvent.click(await findAddWay('既製のモデルから作る'))
    await screen.findByText('1 種類')
    fireEvent.click(screen.getByRole('button', { name: '作って登録' }))
    await calledOnce(onProgressChange)
  })

  it('学習の結果から推論パッケージを作ると 1 度呼ぶ', async () => {
    A.createBundle.mockResolvedValue(BUNDLE)
    const onProgressChange = renderIn(<BundlesPage />, '/', '/')
    fireEvent.click(await findAddWay('学習の結果から作る'))
    fireEvent.change(await screen.findByLabelText('名前'), { target: { value: 'm' } })
    fireEvent.change(screen.getByLabelText('モデルの定義 (YAML か JSON)'), {
      target: { value: '/s.yaml' },
    })
    fireEvent.change(screen.getByLabelText('実験のフォルダか重みのファイル'), {
      target: { value: '/run' },
    })
    fireEvent.change(screen.getByLabelText('データセット (dataset.yaml が入ったフォルダ)'), {
      target: { value: '/a' },
    })
    const submit = screen.getByRole('button', { name: '作る' })
    await waitFor(() => expect(submit).toBeEnabled())
    fireEvent.click(submit)
    await calledOnce(onProgressChange)
  })

  it('実験の一覧から登録すると 1 度呼ぶ', async () => {
    const onProgressChange = renderIn(<BundlesPage />, '/', '/')
    fireEvent.click(await findAddWay('実験の一覧から登録'))
    fireEvent.click(await screen.findByRole('button', { name: '解約の予測 (run/1) を登録' }))
    await calledOnce(onProgressChange)
    expect(A.registerBundle).toHaveBeenCalled()
  })

  it('選んだ問題の実験から登録すると問題へつなぎ、つないだ旨と進捗の読み直しが出る', async () => {
    A.registerBundle.mockResolvedValue({ ...BUNDLE, problem: '/p/aaaa/problem.yaml' })
    const onProgressChange = renderIn(<BundlesPage />, '/', '/', 'aaaa')
    await waitFor(() => expect(A.progress).toHaveBeenCalledTimes(1))
    fireEvent.click(await findAddWay('実験の一覧から登録'))
    expect(await screen.findByText(/登録と同時にその問題につなぎます/)).toBeInTheDocument()
    fireEvent.click(await screen.findByRole('button', { name: '解約の予測 (run/1) を登録' }))
    expect(await screen.findByText(/選んだ問題「解約の予測」につなぎました。/)).toBeInTheDocument()
    expect(A.registerBundle).toHaveBeenCalledWith(
      '/project-a/outputs/run/1/inference',
      '解約の予測 (run/1)',
      'aaaa',
    )
    // 進みを読み直し, ML-Studio にも通知する
    await waitFor(() => expect(A.progress.mock.calls.length).toBeGreaterThan(1))
    await calledOnce(onProgressChange)
  })

  it('選んだ問題に推論パッケージが無ければ、自動で登録してその画面へ移り、1 度呼ぶ', async () => {
    A.autoRegister.mockResolvedValue({
      created: true,
      bundle: { ...BUNDLE, problem: '/p/aaaa/problem.yaml' },
      problem_name: '解約の予測',
      reason: null,
    })
    const onProgressChange = renderIn(<BundlesPage />, '/', '/', 'aaaa')
    expect(await screen.findByText(/学習した最も新しい実験/)).toBeInTheDocument()
    expect(screen.getByText(/選んだ問題「解約の予測」につなぎました。/)).toBeInTheDocument()
    expect(A.autoRegister).toHaveBeenCalledTimes(1)
    expect(A.autoRegister).toHaveBeenCalledWith('aaaa')
    expect(A.registerBundle).not.toHaveBeenCalled()
    await calledOnce(onProgressChange)
  })

  it('自動の登録は、登録を外した後と開き直したときは同じ問題で呼び直さない', async () => {
    A.autoRegister.mockResolvedValue({
      created: true,
      bundle: { ...BUNDLE, problem: '/p/aaaa/problem.yaml' },
      problem_name: '解約の予測',
      reason: null,
    })
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    expect(await screen.findByText(/学習した最も新しい実験/)).toBeInTheDocument()
    // 推論パッケージの画面で外すと一覧へ戻る (進捗は none のまま)
    await chooseFromMenu('消す')
    await waitFor(() => expect(A.deleteBundle).toHaveBeenCalled())
    await findAddWay('実験の一覧から登録')
    await act(async () => {})
    expect(A.autoRegister).toHaveBeenCalledTimes(1)
    // 描き直しても (ML-Studio で段階を開き直したときと同じ) 呼ばない
    cleanup()
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    await findAddWay('実験の一覧から登録')
    await waitFor(() => expect(A.progress).toHaveBeenCalled())
    await act(async () => {})
    expect(A.autoRegister).toHaveBeenCalledTimes(1)
  })

  it('別の画面が先に登録していれば、移らずに一覧と進捗を読み直して 1 度呼ぶ', async () => {
    A.autoRegister.mockResolvedValue({
      created: false,
      bundle: BUNDLE,
      problem_name: null,
      reason: null,
    })
    const onProgressChange = renderIn(<BundlesPage />, '/', '/', 'aaaa')
    await calledOnce(onProgressChange)
    expect(screen.queryByText(/学習した最も新しい実験/)).toBeNull()
  })

  it('自動の登録は、問題を選んでいないときと進捗が none でないときは呼ばない', async () => {
    renderIn(<BundlesPage />, '/', '/')
    await findAddWay('実験の一覧から登録')
    await act(async () => {})
    expect(A.autoRegister).not.toHaveBeenCalled()
    cleanup()
    A.progress.mockResolvedValue({ state: 'done', summary: '', back: null })
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    await waitFor(() => expect(A.progress).toHaveBeenCalled())
    await act(async () => {})
    expect(A.autoRegister).not.toHaveBeenCalled()
    // 推論パッケージがあってまだ推論していない none (行き先が推論パッケージの画面) でも呼ばない
    cleanup()
    A.progress.mockResolvedValue({
      state: 'none',
      summary: '推論パッケージはありますが、まだ推論していません。',
      back: null,
      next: { label: '推論する', detail: '', path: '/bundles/b1' },
    })
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    await waitFor(() => expect(A.progress).toHaveBeenCalledTimes(2))
    await act(async () => {})
    expect(A.autoRegister).not.toHaveBeenCalled()
  })

  it('学習し直した新しい実験があれば (stale で戻る段階が学習・評価)、前に登録した問題でも登録する', async () => {
    A.autoRegister.mockResolvedValue({
      created: true,
      bundle: { ...BUNDLE, problem: '/p/aaaa/problem.yaml' },
      problem_name: '解約の予測',
      reason: null,
      chained: false,
    })
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    expect(await screen.findByText(/学習した最も新しい実験/)).toBeInTheDocument()
    expect(A.autoRegister).toHaveBeenCalledTimes(1)
    // 同じページのまま学習し直した後に, 推論の段階を開き直す
    cleanup()
    A.progress.mockResolvedValue({
      state: 'stale',
      summary: 'まだ推論パッケージを登録していない新しい実験があります。',
      back: 'train',
    })
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    await waitFor(() => expect(A.autoRegister).toHaveBeenCalledTimes(2))
    expect(await screen.findByText(/学習した最も新しい実験/)).toBeInTheDocument()
    // 問題とずれた stale (戻る段階が問題の設定) では呼ばない
    cleanup()
    A.progress.mockResolvedValue({ state: 'stale', summary: '', back: 'problem' })
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    await waitFor(() => expect(A.progress).toHaveBeenCalled())
    await act(async () => {})
    expect(A.autoRegister).toHaveBeenCalledTimes(2)
    // 新しく登録したパッケージでまだ推論していない stale (行き先がパッケージの画面) でも
    // 呼ばない
    cleanup()
    A.progress.mockClear()
    A.progress.mockResolvedValue({
      state: 'stale',
      summary: '新しく登録した推論パッケージでは、まだ推論していません。',
      back: 'train',
      next: { label: '推論する', detail: '', path: '/bundles/b1' },
    })
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    await waitFor(() => expect(A.progress).toHaveBeenCalled())
    await act(async () => {})
    expect(A.autoRegister).toHaveBeenCalledTimes(2)
  })

  it('段に分けた問題では、自動で登録した後に段をつなぐ画面へ移る', async () => {
    A.autoRegister.mockResolvedValue({
      created: true,
      bundle: BUNDLE,
      problem_name: '傘を持っていくか',
      reason: null,
      chained: true,
    })
    const onProgressChange = renderIn(<BundlesPage />, '/', '/', 'aaaa')
    expect(await screen.findByText('段をつなぐ画面')).toBeInTheDocument()
    expect(A.autoRegister).toHaveBeenCalledWith('aaaa')
    await calledOnce(onProgressChange)
  })

  it('自動の登録に失敗したら理由を出し、手動の登録に戻れる', async () => {
    A.autoRegister.mockRejectedValue(new Error('推論パッケージを読めません'))
    const onProgressChange = renderIn(<BundlesPage />, '/', '/', 'aaaa')
    expect(await screen.findByText(/自動で登録できなかった/)).toBeInTheDocument()
    expect(screen.getByText(/推論パッケージを読めません/)).toBeInTheDocument()
    const manual = await findAddWay('実験の一覧から登録')
    expect(manual).toBeEnabled()
    fireEvent.click(manual)
    fireEvent.click(await screen.findByRole('button', { name: '解約の予測 (run/1) を登録' }))
    await calledOnce(onProgressChange)
    expect(A.registerBundle).toHaveBeenCalled()
  })

  it('赤の実験しか無くて登録しなければ記録を残さず、学習し直した後に開くと登録する', async () => {
    A.autoRegister.mockResolvedValueOnce({
      created: false,
      bundle: null,
      problem_name: null,
      reason: '学習した実験はどれも比べる相手を明らかに下回りました',
    })
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    expect(await screen.findByText(/どれも比べる相手を明らかに下回りました/)).toBeInTheDocument()
    expect(A.autoRegister).toHaveBeenCalledTimes(1)
    // 学習し直して赤でない実験ができた後に, 推論の段階を開き直す
    cleanup()
    A.autoRegister.mockResolvedValueOnce({
      created: true,
      bundle: { ...BUNDLE, problem: '/p/aaaa/problem.yaml' },
      problem_name: '解約の予測',
      reason: null,
    })
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    expect(await screen.findByText(/学習した最も新しい実験/)).toBeInTheDocument()
    expect(A.autoRegister).toHaveBeenCalledTimes(2)
  })

  it('一時的なエラーでも記録を残さず、開き直すとまた試す', async () => {
    A.autoRegister.mockRejectedValueOnce(new Error('一時的なエラー'))
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    expect(await screen.findByText(/自動で登録できなかった/)).toBeInTheDocument()
    cleanup()
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    await waitFor(() => expect(A.autoRegister).toHaveBeenCalledTimes(2))
  })

  it('赤の実験しか無ければ登録せず、理由を出す', async () => {
    A.autoRegister.mockResolvedValue({
      created: false,
      bundle: null,
      problem_name: null,
      reason: '学習した実験はどれも比べる相手を明らかに下回りました',
    })
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    expect(await screen.findByText(/どれも比べる相手を明らかに下回りました/)).toBeInTheDocument()
  })

  it('次にすることが実験の一覧のダイアログを指すときは、自動の登録を呼ばずに理由を出す', async () => {
    A.progress.mockResolvedValue({
      state: 'none',
      summary: '推論パッケージをまだ作っていません。',
      back: null,
      next: {
        label: '実験の一覧から登録',
        detail:
          '学習した実験はどれも比べる相手を明らかに下回りました。「実験の一覧から登録」で判定を確認してから選びます。',
        path: '/?add=experiments',
      },
    })
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    expect(
      await screen.findByText(/^学習した実験はどれも比べる相手を明らかに下回りました。/),
    ).toHaveAttribute('role', 'status')
    await act(async () => {})
    expect(A.autoRegister).not.toHaveBeenCalled()
  })

  it('実験の一覧のダイアログは、選んだ問題を名前で出し、登録の文字を折らない', async () => {
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    fireEvent.click(await findAddWay('実験の一覧から登録'))
    expect(
      await screen.findByText(/選んだ問題「解約の予測」の実験から登録した推論パッケージは/),
    ).toBeInTheDocument()
    expect(screen.getByLabelText(/選んだ問題「解約の予測」の実験だけ/)).toBeInTheDocument()
    expect(screen.queryByText(/選んだ問題 aaaa/)).toBeNull()
    expect(screen.getByRole('button', { name: '解約の予測 (run/1) を登録' })).toHaveClass(
      'whitespace-nowrap',
    )
  })

  it('同じプロジェクトを記録した別の問題を選んでも、選んだ問題の名前で出す', async () => {
    renderIn(<BundlesPage />, '/', '/', 'cccc')
    fireEvent.click(await findAddWay('実験の一覧から登録'))
    expect(
      await screen.findByText(/選んだ問題「別の問題」の実験から登録した推論パッケージは/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/選んだ問題「解約の予測」の実験から/)).toBeNull()
  })

  it('つないでいない推論パッケージの画面は、つなぐまで古さを判定しないことを書く', async () => {
    renderIn(<BundlePage />, '/bundles/:id', '/bundles/b1')
    expect(
      await screen.findByText(/つなぐまでは、問題の設定を直しても推論の段階が古いと判定されない。/),
    ).toBeInTheDocument()
  })

  it('つなげなかった理由は、つないだ旨の代わりに出る', async () => {
    A.registerBundle.mockResolvedValue({ ...BUNDLE, problem_note: '推論に渡せません' })
    renderIn(<BundlesPage />, '/', '/', 'aaaa')
    fireEvent.click(await findAddWay('実験の一覧から登録'))
    fireEvent.click(await screen.findByRole('button', { name: '解約の予測 (run/1) を登録' }))
    expect(
      await screen.findByText(/選んだ問題につながずに登録しました: 推論に渡せません/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/につなぎました。/)).toBeNull()
  })

  it('選んだ問題と違う問題の実験と、問題を選んでいないときはつながない', async () => {
    const other = renderIn(<BundlesPage />, '/', '/', 'bbbb')
    fireEvent.click(await findAddWay('実験の一覧から登録'))
    // 違う問題 (aaaa) の実験の行も出て, つなぐ文が選んだ問題を指す (名前を読めないので識別子は書かない)
    expect(
      await screen.findByText(/^選んだ問題の実験から登録した推論パッケージは/),
    ).toBeInTheDocument()
    fireEvent.click(await screen.findByRole('button', { name: '解約の予測 (run/1) を登録' }))
    // 推論パッケージの画面に移った後 (肯定) に, つないだ旨が無いことを確かめる
    await screen.findByRole('heading', { level: 1, name: '解約の予測' })
    expect(A.registerBundle).toHaveBeenLastCalledWith(
      '/project-a/outputs/run/1/inference',
      '解約の予測 (run/1)',
      undefined,
    )
    expect(screen.queryByText(/につなぎました。/)).toBeNull()
    await calledOnce(other)
    cleanup()
    renderIn(<BundlesPage />, '/', '/')
    fireEvent.click(await findAddWay('実験の一覧から登録'))
    const row = await screen.findByRole('button', { name: '解約の予測 (run/1) を登録' })
    expect(screen.queryByText(/登録と同時にその問題につなぎます/)).toBeNull()
    fireEvent.click(row)
    await screen.findByRole('heading', { level: 1, name: '解約の予測' })
    expect(A.registerBundle).toHaveBeenLastCalledWith(
      '/project-a/outputs/run/1/inference',
      '解約の予測 (run/1)',
      undefined,
    )
    expect(screen.queryByText(/につなぎました。/)).toBeNull()
  })

  it('場所で登録すると 1 度呼ぶ', async () => {
    const onProgressChange = renderIn(<BundlesPage />, '/', '/')
    fireEvent.click(await findAddWay('場所で登録'))
    const dialog = await screen.findByRole('dialog')
    fireEvent.change(within(dialog).getByLabelText('パス'), { target: { value: '/b' } })
    fireEvent.keyDown(within(dialog).getByLabelText('パス'), { key: 'Enter' })
    await waitFor(() => expect(A.browse).toHaveBeenCalledWith('/b'))
    fireEvent.click(await within(dialog).findByRole('button', { name: 'このフォルダを選ぶ' }))
    fireEvent.click(within(dialog).getByRole('button', { name: '選ぶ' }))
    await calledOnce(onProgressChange)
  })

  it('場所で選んだ推論パッケージの元の実験が赤なら、判定と「承知の上で登録する」を出してから登録する', async () => {
    A.placeVerdict.mockResolvedValue({
      experiment: '/b/run',
      verdict: {
        level: 'bad',
        title: '比べる相手を明らかに下回りました',
        text: 'テスト用の 12 行で、accuracy は 41.7% (5/12) でした。同じ 12 行で、いつも「no」と答えるだけで 75.0% 当たります。',
        chance: 'この差が偶然で起きる見込み: 50 回に 1 回ほど',
        reason: null,
        split: 'test',
        rows: 12,
        p_value: 0.0143,
      },
    })
    const onProgressChange = renderIn(<BundlesPage />, '/', '/')
    fireEvent.click(await findAddWay('場所で登録'))
    const picker = await screen.findByRole('dialog')
    fireEvent.change(within(picker).getByLabelText('パス'), { target: { value: '/b' } })
    fireEvent.keyDown(within(picker).getByLabelText('パス'), { key: 'Enter' })
    await waitFor(() => expect(A.browse).toHaveBeenCalledWith('/b'))
    fireEvent.click(await within(picker).findByRole('button', { name: 'このフォルダを選ぶ' }))
    fireEvent.click(within(picker).getByRole('button', { name: '選ぶ' }))
    // 登録せずに, 判定と「承知の上で登録する」を出す
    const dialog = await screen.findByRole('dialog', { name: '推論パッケージを場所で登録' })
    expect(A.placeVerdict).toHaveBeenCalledWith('/b')
    expect(dialog).toHaveTextContent('比べる相手を明らかに下回りました')
    expect(dialog).toHaveTextContent('いつも「no」と答えるだけで 75.0% 当たります。')
    expect(dialog).toHaveTextContent('この差が偶然で起きる見込み: 50 回に 1 回ほど')
    expect(within(dialog).queryByRole('button', { name: '登録' })).toBeNull()
    expect(A.registerBundle).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole('button', { name: '承知の上で登録する' }))
    await calledOnce(onProgressChange)
    expect(A.registerBundle).toHaveBeenCalledWith('/b', undefined, undefined)
  })

  it('場所で選んだ推論パッケージの元の実験が黄なら、注意を添えて「登録」を出す', async () => {
    A.placeVerdict.mockResolvedValue({
      experiment: '/b/run',
      verdict: {
        level: 'unclear',
        title: '比べる相手と差があるとは言えません',
        text: 'テスト用の 12 行で、accuracy は 75.0% (9/12) でした。同じ 12 行で、いつも「no」と答えるだけで 75.0% 当たります。',
        chance: 'この差は偶然でもよく起きます',
        reason: null,
        split: 'test',
        rows: 12,
        p_value: 0.61,
      },
    })
    renderIn(<BundlesPage />, '/', '/')
    fireEvent.click(await findAddWay('場所で登録'))
    const picker = await screen.findByRole('dialog')
    fireEvent.click(await within(picker).findByRole('button', { name: 'このフォルダを選ぶ' }))
    fireEvent.click(within(picker).getByRole('button', { name: '選ぶ' }))
    const dialog = await screen.findByRole('dialog', { name: '推論パッケージを場所で登録' })
    expect(dialog).toHaveTextContent('注意: 比べる相手と差があるとは言えません')
    fireEvent.click(within(dialog).getByRole('button', { name: '登録' }))
    await waitFor(() => expect(A.registerBundle).toHaveBeenCalledWith('/b', undefined, undefined))
  })

  it('場所で選んだ推論パッケージの判定を読めなければ、判定を出さずにそのまま登録する', async () => {
    A.placeVerdict.mockRejectedValue(new Error('読めません'))
    renderIn(<BundlesPage />, '/', '/')
    fireEvent.click(await findAddWay('場所で登録'))
    const picker = await screen.findByRole('dialog')
    fireEvent.click(await within(picker).findByRole('button', { name: 'このフォルダを選ぶ' }))
    fireEvent.click(within(picker).getByRole('button', { name: '選ぶ' }))
    await waitFor(() => expect(A.registerBundle).toHaveBeenCalledWith('/b', undefined, undefined))
    expect(screen.queryByRole('dialog', { name: '推論パッケージを場所で登録' })).toBeNull()
  })

  it('場所で登録のダイアログの「移動」のボタンで打ったパスを開き、変換の確定の Enter では開かない', async () => {
    renderIn(<BundlesPage />, '/', '/')
    fireEvent.click(await findAddWay('場所で登録'))
    const dialog = await screen.findByRole('dialog')
    const field = within(dialog).getByLabelText('パス')
    fireEvent.change(field, { target: { value: '/c' } })
    // 変換の確定の Enter (isComposing と keyCode 229 のそれぞれ) は移らない
    fireEvent.keyDown(field, { key: 'Enter', isComposing: true })
    fireEvent.keyDown(field, { key: 'Enter', keyCode: 229 })
    expect(A.browse).not.toHaveBeenCalledWith('/c')
    // 移動のボタンは打ったパスを開く
    fireEvent.click(within(dialog).getByRole('button', { name: '移動' }))
    await waitFor(() => expect(A.browse).toHaveBeenCalledWith('/c'))
  })

  it('推論パッケージの登録を外す (消す) と 1 度呼ぶ', async () => {
    const onProgressChange = renderIn(<BundlePage />, '/bundles/:id', '/bundles/b1')
    await chooseFromMenu('消す')
    await calledOnce(onProgressChange)
    expect(A.deleteBundle).toHaveBeenCalled()
  })

  it('消すの確認で取り消すと, 推論パッケージを消さない', async () => {
    vi.spyOn(window, 'confirm').mockReturnValue(false)
    renderIn(<BundlePage />, '/bundles/:id', '/bundles/b1')
    await chooseFromMenu('消す')
    await act(async () => {})
    expect(window.confirm).toHaveBeenCalled()
    expect(A.deleteBundle).not.toHaveBeenCalled()
    // 取り消した後もメニューのボタンは残る (画面は推論パッケージのまま)
    expect(screen.getByRole('button', { name: 'その他の操作' })).toBeInTheDocument()
  })

  it('問題をつなぐと 1 度呼ぶ', async () => {
    const onProgressChange = renderIn(<BundlePage />, '/bundles/:id', '/bundles/b1')
    fireEvent.change(await screen.findByLabelText(/^問題 \(problem.yaml/), {
      target: { value: '/p/problem.yaml' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'つなぐ' }))
    await calledOnce(onProgressChange)
  })

  it('問題のつなぎを外すと 1 度呼ぶ', async () => {
    A.bundleProblem.mockResolvedValue(LINKED)
    const onProgressChange = renderIn(<BundlePage />, '/bundles/:id', '/bundles/b1')
    fireEvent.click(await screen.findByRole('button', { name: 'つなぎを外す' }))
    await calledOnce(onProgressChange)
  })

  it('予測誤差を作ったときの記録に戻すと 1 度呼ぶ', async () => {
    A.bundleDescribed.current = {
      ...BUNDLE,
      description: { ...BUNDLE.description, uncertainty: { restorable: true } },
    }
    const onProgressChange = renderIn(<BundlePage />, '/bundles/:id', '/bundles/b1')
    fireEvent.click(await screen.findByRole('button', { name: /作ったときの記録に戻す/ }))
    await calledOnce(onProgressChange)
  })

  it('予測誤差を推論パッケージに反映すると 1 度呼ぶが、確認するだけでは呼ばない', async () => {
    const onProgressChange = renderIn(
      <RemeasureCard result={RESULT} bundleAlive forecastable={false} groupColumns={[]} />,
      '/',
      '/',
    )
    fireEvent.click(screen.getByRole('button', { name: '確認する' }))
    await screen.findByRole('button', { name: '推論パッケージに反映する' })
    expect(onProgressChange).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: '推論パッケージに反映する' }))
    await calledOnce(onProgressChange)
  })

  it('方策パッケージを登録すると 1 度呼び、外すと 1 度呼ぶ', async () => {
    const registered = renderIn(<PoliciesPage />, '/', '/')
    fireEvent.click(await screen.findByRole('button', { name: '実験の一覧から登録' }))
    fireEvent.click(await screen.findByRole('button', { name: '解約の予測 (run/1) を登録' }))
    await calledOnce(registered)
    cleanup()
    const removed = renderIn(<PolicyPage />, '/policies/:id', '/policies/p1')
    await chooseFromMenu('登録を外す')
    await calledOnce(removed)
  })

  it('推論すると 1 度呼び、失敗したら呼ばない', async () => {
    A.predict.mockRejectedValueOnce(new Error('失敗')).mockResolvedValue({ id: 'r1' })
    const onProgressChange = renderIn(<BundlePage />, '/bundles/:id', '/bundles/b1')
    fireEvent.change(await screen.findByLabelText(/^推論するデータ \(学習のときと同じ列/), {
      target: { value: '/data/new.csv' },
    })
    // 読み方を確認し終えるまでは押せない
    expect(screen.getByRole('button', { name: '推論する' })).toBeDisabled()
    expect(await screen.findByText('学習のときと同じ読み方で読めます (3 行)。')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '推論する' }))
    await screen.findByRole('alert')
    expect(onProgressChange).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: '推論する' }))
    await calledOnce(onProgressChange)
    expect(await screen.findByText('移った先')).toBeInTheDocument()
  })

  it('ランキングの推論パッケージで並べると 1 度呼ぶ', async () => {
    A.bundleDescribed.current = RANK_BUNDLE
    A.predict.mockResolvedValue({ id: 'r1' })
    const onProgressChange = renderIn(<BundlePage />, '/bundles/:id', '/bundles/b1')
    fireEvent.change(await screen.findByRole('textbox', { name: /^並べるユーザー/ }), {
      target: { value: 'u1' },
    })
    fireEvent.click(screen.getByRole('button', { name: '並べる' }))
    await calledOnce(onProgressChange)
    expect(A.predict).toHaveBeenCalledWith('b1', expect.objectContaining({ users: ['u1'] }))
  })

  it('探す推論パッケージで探すと 1 度呼ぶ', async () => {
    A.bundleDescribed.current = SEARCH_BUNDLE
    A.predict.mockResolvedValue({ id: 'r1' })
    const onProgressChange = renderIn(<BundlePage />, '/bundles/:id', '/bundles/b1')
    fireEvent.change(await screen.findByLabelText(/^クエリの写真/), {
      target: { value: '/data/query.png' },
    })
    fireEvent.click(screen.getByRole('button', { name: '探す' }))
    await calledOnce(onProgressChange)
    expect(A.predict).toHaveBeenCalledWith(
      'b1',
      expect.objectContaining({ source: '/data/query.png' }),
    )
  })

  it('推論の結果を消すと 1 度呼ぶ', async () => {
    const onProgressChange = renderIn(<ResultPage />, '/results/:id', '/results/r1')
    await chooseFromMenu('消す')
    await calledOnce(onProgressChange)
    expect(A.deleteResult).toHaveBeenCalledWith('r1')
  })

  it('方策の結果を消すと 1 度呼ぶ', async () => {
    const onProgressChange = renderIn(
      <PolicyResultPage />,
      '/policy-results/:id',
      '/policy-results/pr1',
    )
    await chooseFromMenu('消す')
    await calledOnce(onProgressChange)
    expect(A.deletePolicyResult).toHaveBeenCalledWith('pr1')
  })

  it('方策の観測のファイルでまとめて行動を決めると 1 度呼ぶ', async () => {
    A.policyBatch.mockResolvedValue({ id: 'pr1' })
    const onProgressChange = renderIn(<BatchCard id="p1" />, '/', '/')
    fireEvent.change(screen.getByLabelText(/^観測のファイル \(/), {
      target: { value: '/data/obs.csv' },
    })
    fireEvent.click(screen.getByRole('button', { name: 'まとめて決める' }))
    await calledOnce(onProgressChange)
  })

  it('要求が失敗したときは呼ばない', async () => {
    A.deleteBundle.mockRejectedValue(new Error('失敗'))
    const onProgressChange = renderIn(<BundlePage />, '/bundles/:id', '/bundles/b1')
    await chooseFromMenu('消す')
    await screen.findByRole('alert')
    expect(A.deleteBundle).toHaveBeenCalled()
    expect(onProgressChange).not.toHaveBeenCalled()
  })
})
