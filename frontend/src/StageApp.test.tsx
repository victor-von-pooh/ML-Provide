import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { Bundle, Description, ExperimentList, ProblemState, StageProgress } from './api/types'
import { findAddWay } from './test/addWays'
import names from './test/names.json'
import { setNames } from './lib/labels'
import { ThemeProvider } from './lib/theme'
import { useTheme } from './lib/themeContext'
import { StageApp, type StageAppProps } from './StageApp'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('./components/common', async (importOriginal) =>
  (await import('./test/foldsOpen')).foldsOpen(importOriginal),
)

/** 問題の設定の保存場所 */
const ROOT = '/home/user/.ml-pathfinder/problems'

/** 問題の設定の欄を出す表の分類の推論パッケージ */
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
  } as unknown as Description,
  uses_problem: true,
}

/** つないでいない推論パッケージの状態 (ML-Studio で選んだ問題を候補にした形) */
function unlinked(project: string | null): ProblemState {
  return {
    path: null,
    problem_id: null,
    linked: null,
    error: null,
    hint: project ? `${ROOT}/${project}/problem.yaml` : null,
    hint_note: null,
    hint_project: project !== null,
  }
}

/** 2 つの問題の設定のプロジェクトの実験 */
const EXPERIMENTS: ExperimentList = {
  problems: ROOT,
  projects: 2,
  truncated: false,
  experiments: [
    {
      path: '/project-a/outputs/run/1/inference',
      project: '/project-a',
      problem: '解約の予測',
      problem_ids: ['aaaa'],
      problems: [{ id: 'aaaa', name: '解約の予測' }],
      experiment: 'run/1',
      modified: '2026-01-02T00:00:00',
      bundle_id: null,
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
    },
    {
      path: '/project-b/outputs/run/2/inference',
      project: '/project-b',
      problem: '総菜を作る量',
      problem_ids: ['bbbb'],
      problems: [{ id: 'bbbb', name: '総菜を作る量' }],
      experiment: 'run/2',
      modified: '2026-01-01T00:00:00',
      bundle_id: null,
      verdict: {
        level: 'unclear',
        title: '比べる相手と差があるとは言えません',
        text: 'テスト用の 12 行のうち、いつも平均を返す場合より誤差が小さい行が 6 行、大きい行が 6 行でした。',
        chance: 'この差は偶然でもよく起きます',
        reason: null,
        split: 'test',
        rows: 12,
        p_value: 0.61,
      },
    },
  ],
}

/**
 * API の頭 `/api/infer` の下だけに答える fetch (他の場所を呼べば 404)
 *
 * @param linkedId - つないだ後に返す問題の設定の識別子 (保存場所の外なら null)
 * @param bundles - 推論パッケージの一覧
 * @param progress - 進みの応答 (数は状態コードのエラー, 関数は読むたびに返す値, null は 404)
 */
function stubApi(
  linkedId: string | null = null,
  bundles: Bundle[] = [BUNDLE],
  progress: StageProgress | number | (() => StageProgress) | null = null,
  chains: { id: string; name: string; parts: string[]; joinable: boolean }[] = [],
) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input)
    const method = init?.method ?? 'GET'
    if (!url.startsWith('/api/infer/')) return new Response(null, { status: 404 })
    const [path, query = ''] = url.slice('/api/infer'.length).split('?')
    const params = new URLSearchParams(query)
    if (path === '/info') return new Promise<Response>(() => {})
    if (path === '/names') return Response.json(names)
    if (path === '/bundles' && method === 'GET') return Response.json(bundles)
    if (path === '/bundles/b1') return Response.json(BUNDLE)
    if (path === '/progress') {
      const value = typeof progress === 'function' ? progress() : progress
      if (value === null) return new Response(null, { status: 404 })
      if (typeof value === 'number') return new Response(null, { status: value })
      return Response.json(value)
    }
    if (path === '/chains') return Response.json(chains)
    if (path === '/samples' && method === 'POST') return Response.json([])
    if (path === '/results') return Response.json([])
    if (path === '/project-problem') return Response.json({ usable: true, reason: null })
    if (path === '/experiments') {
      const project = params.get('project')
      return Response.json({
        ...EXPERIMENTS,
        experiments: EXPERIMENTS.experiments.filter(
          (row) => project === null || row.problem_ids.includes(project),
        ),
      })
    }
    if (path === '/bundles/b1/problem' && method === 'GET')
      return Response.json(unlinked(params.get('project')))
    if (path === '/bundles/b1/problem' && method === 'PUT') {
      const { path: linked } = JSON.parse(String(init?.body)) as { path: string }
      return Response.json({ ...unlinked(null), path: linked, problem_id: linkedId, hint: null })
    }
    return new Response(null, { status: 404 })
  })
  vi.stubGlobal('fetch', fetchMock)
  return fetchMock
}

/** ML-Studio に載せたときの形 (パスの頭 `/infer`, API の頭 `/api/infer`) で描く */
function renderStage(props: Partial<StageAppProps> = {}) {
  const onProjectChange = vi.fn()
  const onProjectsChange = vi.fn()
  const element = (next: Partial<StageAppProps>) => (
    <StageApp
      basename="/infer"
      apiBase="/api/infer"
      project={null}
      onProjectChange={onProjectChange}
      onProjectsChange={onProjectsChange}
      embedded
      {...props}
      {...next}
    />
  )
  const view = render(element({}))
  return {
    ...view,
    onProjectChange,
    onProjectsChange,
    rerenderWith: (next: Partial<StageAppProps>) => view.rerender(element(next)),
  }
}

beforeEach(() => {
  // jsdom はダイアログを開けないので, 開いた目印だけを付ける
  HTMLDialogElement.prototype.showModal ??= function (this: HTMLDialogElement) {
    this.open = true
  }
  window.history.replaceState(null, '', '/infer')
  document.documentElement.classList.remove('dark')
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  setNames(names)
})

/** 学習が要るのに推論パッケージも, パッケージを持つ実験も無い進み */
const NEEDS_TRAIN: StageProgress = {
  state: 'blocked',
  summary: '推論パッケージも推論パッケージがある実験もありません',
  back: 'train',
}

/** 進みの応答を読み終え, 画面に反映されるまで待つ */
async function settled(fetchMock: ReturnType<typeof stubApi>) {
  await waitFor(() =>
    expect(fetchMock.mock.calls.map(([i]) => String(i))).toContain(
      '/api/infer/progress?problem=aaaa',
    ),
  )
  const index = fetchMock.mock.calls.findIndex(([i]) => String(i).includes('/progress'))
  await act(async () => {
    await fetchMock.mock.results[index]?.value
    await Promise.resolve()
  })
}

describe('StageApp', () => {
  it('学習が足りないときに、学習・評価の段階を名指す文と、押すと移るボタンを出す', async () => {
    const fetchMock = stubApi(null, [], NEEDS_TRAIN)
    const onStageChange = vi.fn()
    renderStage({ project: 'aaaa', onStageChange, nextStage: null })
    expect(await screen.findByText(/学習・評価の段階で学習する/)).toBeInTheDocument()
    expect(fetchMock.mock.calls.map(([input]) => String(input))).toContain(
      '/api/infer/progress?problem=aaaa',
    )
    fireEvent.click(screen.getByRole('button', { name: '学習・評価の段階へ' }))
    expect(onStageChange).toHaveBeenCalledExactlyOnceWith('train')
  })

  it('段に分けた問題では、学習が済んでいない段を書いたサーバーの文を出す', async () => {
    const summary =
      '「傘」の段の学習がまだ済んでいません。「傘」の段に切り替えて、学習してください。全ての段の学習が済むと、段をつないで推論できます。'
    stubApi(null, [], { state: 'blocked', summary, back: 'train' }, [
      { id: 'aaaa', name: '傘の課題', parts: ['1 段目', '傘'], joinable: true },
    ])
    const onStageChange = vi.fn()
    renderStage({ project: 'aaaa', onStageChange, nextStage: null })
    expect(await screen.findByText(summary)).toBeInTheDocument()
    expect(screen.queryByText(/作った実験もない/)).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole('button', { name: '学習・評価の段階へ' }))
    expect(onStageChange).toHaveBeenCalledExactlyOnceWith('train')
  })

  it('段に分けた問題で一部の段だけ学習した (none) か学習の結果が古い (stale) ときも、学習の残る段を書いた文を出す', async () => {
    const summary =
      '「傘」の段の学習がまだ済んでいません。「傘」の段に切り替えて、学習してください。全ての段の学習が済むと、段をつないで推論できます。'
    const cases: StageProgress[] = [
      { state: 'none', summary, back: null, next: null },
      { state: 'stale', summary, back: 'train', next: null },
    ]
    for (const progress of cases) {
      const fetchMock = stubApi(null, [], progress, [
        { id: 'aaaa', name: '傘の課題', parts: ['1 段目', '傘'], joinable: true },
      ])
      const onStageChange = vi.fn()
      renderStage({ project: 'aaaa', onStageChange, nextStage: null })
      expect(await screen.findByText(summary)).toBeInTheDocument()
      fireEvent.click(screen.getByRole('button', { name: '学習・評価の段階へ' }))
      expect(onStageChange).toHaveBeenCalledExactlyOnceWith('train')
      // 登録するものが無いので、自動の登録は呼ばない
      expect(
        fetchMock.mock.calls.some(([input]) => String(input).includes('/problems/aaaa/bundle')),
      ).toBe(false)
      cleanup()
    }
  })

  it('段に分けた問題でも、短い文が空なら段に分けない問題の文を出す', async () => {
    stubApi(null, [], { state: 'blocked', summary: '', back: 'train' }, [
      { id: 'aaaa', name: '傘の課題', parts: ['1 段目', '傘'], joinable: true },
    ])
    renderStage({ project: 'aaaa', onStageChange: vi.fn(), nextStage: null })
    expect(await screen.findByText(/学習・評価の段階で学習する/)).toBeInTheDocument()
  })

  it('単独 (onStageChange が無い) では文だけを出し、ボタンは出さない', async () => {
    stubApi(null, [], NEEDS_TRAIN)
    renderStage({ project: 'aaaa', embedded: false })
    expect(await screen.findByText(/学習・評価の段階で学習する/)).toBeInTheDocument()
    expect(screen.queryByRole('button', { name: '学習・評価の段階へ' })).not.toBeInTheDocument()
  })

  it('緑のボタンは、次にすること 1 つだけにする', async () => {
    // 緑のボタンは Button の primary (bg-primary-bg). ダイアログの外の画面で数える
    const greens = (container: HTMLElement) =>
      Array.from(container.querySelectorAll('button.bg-primary-bg')).map((b) => b.textContent)
    // 学習が足りなければ, 学習・評価の段階へだけが緑
    const fetchMock = stubApi(null, [], NEEDS_TRAIN)
    const first = renderStage({ project: 'aaaa', onStageChange: vi.fn(), nextStage: null })
    await screen.findByRole('button', { name: '学習・評価の段階へ' })
    await settled(fetchMock)
    expect(greens(first.container)).toEqual(['学習・評価の段階へ'])
    first.unmount()
    // 推論パッケージが 1 つも無ければ, 作るボタンだけが緑
    stubApi(null, [])
    const empty = renderStage()
    await screen.findByText('推論パッケージがありません')
    expect(greens(empty.container)).toEqual(['学習の結果から作る'])
    // ダイアログを開いている間は, 画面の側の緑を外し, ダイアログの緑だけにする
    fireEvent.click(await findAddWay('学習の結果から作る'))
    expect(greens(empty.container)).toEqual(['作る'])
    empty.unmount()
    // 推論パッケージがあれば, 次は行を選ぶことなので緑のボタンは無い
    stubApi(null, [BUNDLE])
    const listed = renderStage()
    await screen.findByRole('link', { name: '解約の予測' })
    expect(greens(listed.container)).toEqual([])
    expect(await findAddWay('学習の結果から作る')).toBeEnabled()
  })

  it('一覧は、要点、足すボタン、右の補足の順に並べ、状態をラベルで見せる', async () => {
    stubApi(null, [BUNDLE, { ...BUNDLE, id: 'b2', name: '壊れた物', ok: false, error: '壊れた' }])
    renderStage()
    expect(await screen.findByText('登録した推論パッケージは 2 個。')).toBeInTheDocument()
    expect(screen.getByText('読めないものがある')).toBeInTheDocument()
    expect(screen.getByText('読めない')).toBeInTheDocument()
    const list = screen.getByRole('list', { name: '登録した推論パッケージ' })
    const add = screen.getByRole('button', { name: '推論パッケージを足す' })
    expect(list.compareDocumentPosition(add) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
    // 足すボタンは 1 つで, 押すと 4 つの足し方をそれぞれの説明と並べる
    expect(add).toHaveAttribute('aria-expanded', 'false')
    fireEvent.click(add)
    expect(add).toHaveAttribute('aria-expanded', 'true')
    const ways = within(screen.getByRole('list', { name: '推論パッケージの足し方' })).getAllByRole(
      'button',
    )
    expect(ways.map((way) => way.textContent)).toEqual([
      '実験の一覧から登録',
      '場所で登録',
      '学習の結果から作る',
      '見本の推論パッケージを入れる',
    ])
    for (const way of ways) expect(way).toHaveAccessibleDescription(/。$/)
    // もう一度押すと閉じる
    fireEvent.click(add)
    expect(screen.queryByRole('list', { name: '推論パッケージの足し方' })).toBeNull()
    expect(screen.getByRole('complementary', { name: 'この画面の補足' })).toBeInTheDocument()
  })

  it('選んだ問題の推論パッケージが無ければ、ほかの問題の分があっても足し方を開き、作るボタンを緑にする', async () => {
    stubApi(null, [BUNDLE], { state: 'skip', summary: '', back: null })
    const { container } = renderStage({ project: 'aaaa', onStageChange: vi.fn() })
    await screen.findByText(/選んだ問題の推論パッケージはまだ無い/)
    expect(screen.getByRole('button', { name: '推論パッケージを足す' })).toHaveAttribute(
      'aria-expanded',
      'true',
    )
    const green = Array.from(container.querySelectorAll('button.bg-primary-bg'))
    expect(green.map((button) => button.textContent)).toEqual(['学習の結果から作る'])
  })

  it('進捗が学習の足りない状態でなければ、応答を読み終えても出さない', async () => {
    const cases: (StageProgress | number)[] = [
      { state: 'none', summary: '', back: null },
      { state: 'blocked', summary: '', back: 'problem' },
      { state: 'stale', summary: '', back: 'problem' },
      { state: 'skip', summary: '', back: null },
      500,
    ]
    for (const progress of cases) {
      const fetchMock = stubApi(null, [BUNDLE], progress)
      renderStage({ project: 'aaaa', onStageChange: vi.fn() })
      await screen.findByText(/選んだ問題の推論パッケージはまだ無い/)
      await settled(fetchMock)
      expect(screen.queryByText(/学習・評価の段階で学習する/)).not.toBeInTheDocument()
      cleanup()
    }
  })

  it('project が無ければ進捗を読まず、文も出さない', async () => {
    const fetchMock = stubApi(null, [BUNDLE], NEEDS_TRAIN)
    renderStage({ project: null, onStageChange: vi.fn() })
    await screen.findByRole('link', { name: '解約の予測' })
    expect(screen.queryByText(/学習・評価の段階で学習する/)).not.toBeInTheDocument()
    expect(fetchMock.mock.calls.map(([i]) => String(i)).some((u) => u.includes('/progress'))).toBe(
      false,
    )
  })

  it('推論パッケージを足したら進捗を読み直し、文が消える', async () => {
    let progress: StageProgress = NEEDS_TRAIN
    stubApi(null, [], () => progress)
    renderStage({ project: 'aaaa', onStageChange: vi.fn() })
    expect(await screen.findByText(/学習・評価の段階で学習する/)).toBeInTheDocument()
    progress = { state: 'none', summary: '', back: null }
    fireEvent.click(await findAddWay('見本の推論パッケージを入れる'))
    await waitFor(() =>
      expect(screen.queryByText(/学習・評価の段階で学習する/)).not.toBeInTheDocument(),
    )
  })

  it('名前の表を読めたら、通知を出さない', async () => {
    stubApi()
    renderStage()
    await screen.findByRole('link', { name: '解約の予測' })
    expect(screen.queryByText(/名前の表を読めませんでした/)).not.toBeInTheDocument()
  })

  it('名前の表を読めなかったら、英字の名前で出していることを 1 か所だけ通知する', async () => {
    const fetchMock = stubApi()
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) =>
        String(input).startsWith('/api/infer/names')
          ? new Response(null, { status: 500 })
          : fetchMock(input, init),
      ),
    )
    renderStage()
    expect(
      await screen.findByText('名前の表を読めませんでした。英字の名前で出しています。'),
    ).toBeInTheDocument()
    expect(screen.getAllByText(/名前の表を読めませんでした/)).toHaveLength(1)
  })

  it('API を全て apiBase の下に呼び、パスを basename の下に置く', async () => {
    const fetchMock = stubApi()
    renderStage()
    expect(await screen.findByRole('link', { name: '解約の予測' })).toHaveAttribute(
      'href',
      '/infer/bundles/b1',
    )
    expect(screen.getByRole('link', { name: '結果' })).toHaveAttribute('href', '/infer/results')
    const urls = fetchMock.mock.calls.map(([input]) => String(input))
    expect(urls.length).toBeGreaterThan(0)
    for (const url of urls) expect(url.startsWith('/api/infer/')).toBe(true)
  })

  it('embedded ではアプリの名前とライトモードとダークモードの切り替えを出さず、左の欄の移動は出す', async () => {
    stubApi()
    renderStage()
    await screen.findByRole('link', { name: '解約の予測' })
    expect(screen.queryByText('ML-Provide')).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /表示にする/ })).not.toBeInTheDocument()
    expect(screen.getByRole('link', { name: '推論パッケージ' })).toBeInTheDocument()
  })

  it('単独ではアプリの名前とライトモードとダークモードの切り替えを出し、切り替えで html のクラスを書く', async () => {
    stubApi()
    renderStage({ embedded: false })
    // 左の欄に出す (狭い画面の上部のバーにも同じものを出す)
    const side = screen.getByRole('navigation', { name: '移動' })
    expect(within(side).getByText('ML-Provide')).toBeInTheDocument()
    fireEvent.click(within(side).getByRole('button', { name: 'ダークモードにする' }))
    expect(document.documentElement.classList.contains('dark')).toBe(true)
    expect(window.localStorage.getItem('theme')).toBe('dark')
  })

  it('読むだけの明暗は html のクラスを書き換えず、ML-Studio の切り替えを読み直す', async () => {
    function Shown() {
      return <p>{useTheme().theme}</p>
    }
    render(
      <ThemeProvider readOnly>
        <Shown />
      </ThemeProvider>,
    )
    expect(screen.getByText('light')).toBeInTheDocument()
    expect(document.documentElement.classList.contains('dark')).toBe(false)
    document.documentElement.classList.add('dark')
    expect(await screen.findByText('dark')).toBeInTheDocument()
    document.documentElement.classList.remove('dark')
    expect(await screen.findByText('light')).toBeInTheDocument()
  })

  it('部品の範囲に data-stage-root を付け、ダイアログもその中に出す', async () => {
    stubApi()
    const { container } = renderStage()
    await screen.findByRole('link', { name: '解約の予測' })
    const root = container.querySelector('[data-stage-root]')
    expect(root).not.toBeNull()
    expect(root).toContainElement(screen.getByRole('navigation', { name: '移動' }))
    fireEvent.click(await findAddWay('実験の一覧から登録'))
    expect(root).toContainElement(await screen.findByRole('dialog'))
  })

  it('project を渡すと、実験の一覧をその問題の設定の実験に絞り、外せる', async () => {
    const fetchMock = stubApi()
    renderStage({ project: 'aaaa' })
    fireEvent.click(await findAddWay('実験の一覧から登録'))
    const dialog = await screen.findByRole('dialog')
    expect(await within(dialog).findByText('run/1')).toBeInTheDocument()
    expect(within(dialog).queryByText('run/2')).not.toBeInTheDocument()
    // 絞りは上限で打ち切る前に効くように API に渡す
    const asked = fetchMock.mock.calls.map(([input]) => String(input))
    expect(asked).toContain('/api/infer/experiments?project=aaaa')
    fireEvent.click(within(dialog).getByRole('checkbox', { name: /全ての問題の実験を出す/ }))
    expect(await within(dialog).findByText('run/2')).toBeInTheDocument()
  })

  it('赤の実験は判定と「承知の上で登録する」を出し、黄の実験は注意の見出しと数の文を添える', async () => {
    const fetchMock = stubApi()
    renderStage()
    fireEvent.click(await findAddWay('実験の一覧から登録'))
    const dialog = await screen.findByRole('dialog')
    const table = await within(dialog).findByRole('table')
    // 赤: 見出しと数の文と偶然の見込み. 「登録」の代わりに承知の上で登録する
    const rows = within(table).getAllByRole('row')
    const bad = rows[1]!
    const unclear = rows[2]!
    expect(bad).toHaveTextContent('比べる相手を明らかに下回りました')
    expect(bad).toHaveTextContent('いつも「no」と答えるだけで 75.0% 当たります。')
    expect(bad).toHaveTextContent('この差が偶然で起きる見込み: 50 回に 1 回ほど')
    expect(
      within(bad).queryByRole('button', { name: '解約の予測 (run/1) を登録' }),
    ).not.toBeInTheDocument()
    // 黄: 注意の見出しと数の文と, いつもの「登録」
    expect(unclear).toHaveTextContent('注意: 比べる相手と差があるとは言えません')
    expect(
      within(unclear).getByRole('button', { name: '総菜を作る量 (run/2) を登録' }),
    ).toBeInTheDocument()
    // 承知の上で登録すると, いつもの登録と同じ要求を送る
    fireEvent.click(
      within(bad).getByRole('button', { name: '解約の予測 (run/1) を承知の上で登録する' }),
    )
    await waitFor(() =>
      expect(
        fetchMock.mock.calls.some(
          ([input, init]) => String(input) === '/api/infer/bundles' && init?.method === 'POST',
        ),
      ).toBe(true),
    )
  })

  it('project が null なら実験の一覧を絞らず、絞りの欄も出さない', async () => {
    stubApi()
    renderStage()
    fireEvent.click(await findAddWay('実験の一覧から登録'))
    const dialog = await screen.findByRole('dialog')
    expect(await within(dialog).findByText('run/1')).toBeInTheDocument()
    expect(within(dialog).getByText('run/2')).toBeInTheDocument()
    expect(within(dialog).queryByRole('checkbox')).not.toBeInTheDocument()
  })

  it('絞りのチェックの文は、問題の識別子でなく名前で書く', async () => {
    stubApi(null, [{ ...BUNDLE, id: 'b1', name: '推論パッケージ A', problem_id: 'aaaa' }], {
      state: 'done',
      summary: '',
      back: null,
      problem_name: '傘を持っていくか',
    })
    renderStage({ project: 'aaaa' })
    expect(
      await screen.findByRole('checkbox', {
        name: '全ての推論パッケージを出す (出さなければ、選んだ問題「傘を持っていくか」の推論パッケージだけ)',
      }),
    ).toBeInTheDocument()
    expect(screen.queryByText(/aaaa/)).not.toBeInTheDocument()
  })

  it('project を渡すと、推論パッケージの一覧をその問題をつないだ推論パッケージに絞り、外せる', async () => {
    // 選んだ問題, 他の問題, 保存場所の外の問題かつないでいない推論パッケージ
    stubApi(null, [
      { ...BUNDLE, id: 'b1', name: '推論パッケージ A', problem_id: 'aaaa' },
      { ...BUNDLE, id: 'b2', name: '推論パッケージ B', problem_id: 'bbbb' },
      { ...BUNDLE, id: 'b3', name: '推論パッケージ C', problem_id: null },
      // 問題の実験から登録した推論パッケージ (問題はつないでいない)
      { ...BUNDLE, id: 'b4', name: '推論パッケージ D', problem_id: null, problem_ids: ['aaaa'] },
    ])
    const view = renderStage({ project: 'aaaa' })
    expect(await screen.findByRole('link', { name: '推論パッケージ A' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: '推論パッケージ D' })).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: '推論パッケージ B' })).not.toBeInTheDocument()
    expect(screen.queryByRole('link', { name: '推論パッケージ C' })).not.toBeInTheDocument()
    expect(screen.getByText(/選んだ問題のものでない推論パッケージが 2 件ある/)).toBeInTheDocument()
    expect(screen.getByText(/全て出せば、ほかの問題の推論パッケージも出る。/)).toBeInTheDocument()
    expect(
      screen.getByRole('checkbox', {
        // (進みを読めず問題の名前が分からないので, 識別子を書かずに「選んだ問題」とだけ書く)
        name: '全ての推論パッケージを出す (出さなければ、選んだ問題の推論パッケージだけ)',
      }),
    ).toBeInTheDocument()
    const all = screen.getByRole('checkbox', { name: /全ての推論パッケージを出す/ })
    expect(all).not.toBeChecked()
    fireEvent.click(all)
    expect(screen.getByRole('link', { name: '推論パッケージ B' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: '推論パッケージ C' })).toBeInTheDocument()
    // ML-Studio で選び直すとまた絞る (画面は移さない)
    view.rerenderWith({ project: 'bbbb' })
    expect(screen.getByRole('link', { name: '推論パッケージ B' })).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: '推論パッケージ A' })).not.toBeInTheDocument()
    expect(screen.getByRole('checkbox', { name: /全ての推論パッケージを出す/ })).not.toBeChecked()
    // 外してから A → B → A と替えても, 外した状態は残らない
    fireEvent.click(screen.getByRole('checkbox', { name: /全ての推論パッケージを出す/ }))
    expect(screen.getByRole('link', { name: '推論パッケージ A' })).toBeInTheDocument()
    view.rerenderWith({ project: 'aaaa' })
    expect(screen.getByRole('checkbox', { name: /全ての推論パッケージを出す/ })).not.toBeChecked()
    expect(screen.queryByRole('link', { name: '推論パッケージ B' })).not.toBeInTheDocument()
    view.rerenderWith({ project: 'bbbb' })
    view.rerenderWith({ project: 'aaaa' })
    expect(screen.getByRole('checkbox', { name: /全ての推論パッケージを出す/ })).not.toBeChecked()
    // 選んだ問題の推論パッケージが無ければ, 無いことと出し方を通知する
    view.rerenderWith({ project: 'cccc' })
    expect(screen.getByRole('status')).toHaveTextContent(
      /選んだ問題の推論パッケージはまだ無い。\s*ほかの問題の分は「全ての推論パッケージを出す」で出る。/,
    )
    expect(window.location.pathname).toBe('/infer')
  })

  it('project が null なら推論パッケージの一覧を絞らず、絞りの欄も出さない', async () => {
    stubApi(null, [
      { ...BUNDLE, id: 'b1', name: '推論パッケージ A', problem_id: 'aaaa' },
      { ...BUNDLE, id: 'b3', name: '推論パッケージ C', problem_id: null },
    ])
    renderStage()
    expect(await screen.findByRole('link', { name: '推論パッケージ A' })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: '推論パッケージ C' })).toBeInTheDocument()
    expect(
      screen.queryByRole('checkbox', { name: /全ての推論パッケージを出す/ }),
    ).not.toBeInTheDocument()
  })

  it('project を問題の設定の候補に渡し、保存先の別の問題の設定をつなぐと通知する', async () => {
    window.history.replaceState(null, '', '/infer/bundles/b1')
    const fetchMock = stubApi('bbbb')
    const { onProjectChange } = renderStage({ project: 'aaaa' })
    expect(await screen.findByText(/選んだ問題を候補にした。/)).toBeVisible()
    const asked = fetchMock.mock.calls.map(([input]) => String(input))
    expect(asked).toContain('/api/infer/bundles/b1/problem?project=aaaa')
    fireEvent.click(screen.getByRole('button', { name: 'これをつなぐ' }))
    await waitFor(() => expect(onProjectChange).toHaveBeenCalledWith('bbbb'))
    // つなぐ (外す) 要求にも渡し, 外した後の候補に使う
    const linked = fetchMock.mock.calls.find(([, init]) => init?.method === 'PUT')
    expect(String(linked?.[0])).toBe('/api/infer/bundles/b1/problem?project=aaaa')
    expect(onProjectChange).toHaveBeenCalledTimes(1)
  })

  it('同じ識別子と、保存先の外の問題の設定をつないだときは通知しない', async () => {
    for (const linkedId of ['aaaa', null]) {
      window.history.replaceState(null, '', '/infer/bundles/b1')
      stubApi(linkedId)
      const { onProjectChange, unmount } = renderStage({ project: 'aaaa' })
      fireEvent.click(await screen.findByRole('button', { name: 'これをつなぐ' }))
      expect(
        await screen.findByText(/^つないだ。推論の意思決定と結論の決め方の既定を読み込み直した。$/),
      ).toBeInTheDocument()
      expect(onProjectChange).not.toHaveBeenCalled()
      unmount()
    }
  })

  it('推論パッケージを作る欄の下書きは、外されるときと project が替わるときに待たずに下書きに書く', async () => {
    stubApi()
    const view = renderStage({ project: 'aaaa' })
    fireEvent.click(await findAddWay('学習の結果から作る'))
    fireEvent.change(await screen.findByLabelText('名前'), { target: { value: '下書き' } })
    expect(window.localStorage.getItem('ml-provide:drafts')).toBeNull()
    // ML-Studio でプロジェクトを替えると, 待たずに書く
    view.rerenderWith({ project: 'bbbb' })
    expect(window.localStorage.getItem('ml-provide:drafts')).toContain('下書き')
    // 外されるときも待たずに書く
    fireEvent.change(screen.getByLabelText('名前'), { target: { value: '下書き 2' } })
    view.unmount()
    expect(window.localStorage.getItem('ml-provide:drafts')).toContain('下書き 2')

    // 次に開くと戻し, 捨てると空の欄にして下書きも消す
    renderStage()
    fireEvent.click(await findAddWay('学習の結果から作る'))
    expect(await screen.findByLabelText('名前')).toHaveValue('下書き 2')
    // 戻しただけでは書き直さない (下書きの時刻を保つ)
    const stored = window.localStorage.getItem('ml-provide:drafts')
    await act(async () => {
      await new Promise((resolve) => window.setTimeout(resolve, 1100))
    })
    expect(window.localStorage.getItem('ml-provide:drafts')).toBe(stored)
    fireEvent.click(screen.getByRole('button', { name: '下書きを捨てる' }))
    expect(screen.getByLabelText('名前')).toHaveValue('')
    await act(async () => {})
    expect(window.localStorage.getItem('ml-provide:drafts') ?? '{}').not.toContain('下書き')
  })

  describe('開いている推論パッケージと選んだ問題の食い違い', () => {
    const MISMATCH = '開いている推論パッケージは、選んだ問題のものではありません。'

    /** 一覧を読んだ回数 */
    const listCalls = (fetchMock: ReturnType<typeof stubApi>) =>
      fetchMock.mock.calls.filter(
        ([i, init]) => String(i) === '/api/infer/bundles' && (init?.method ?? 'GET') === 'GET',
      ).length

    it('問題 A の推論パッケージを問題 B を選んで開くと、文と推論パッケージの一覧へのボタンを出す', async () => {
      window.history.replaceState(null, '', '/infer/bundles/b1')
      const fetchMock = stubApi(null, [{ ...BUNDLE, problem_id: 'aaaa', problem_ids: ['aaaa'] }])
      renderStage({ project: 'bbbb' })
      expect(await screen.findByText(MISMATCH)).toBeVisible()
      fireEvent.click(screen.getByRole('button', { name: '推論パッケージの一覧へ' }))
      expect(window.location.pathname).toBe('/infer')
      expect(fetchMock).toHaveBeenCalled()
    })

    it.each([
      ['つないだ問題', { problem_id: 'aaaa', problem_ids: [] }],
      ['出どころ', { problem_id: null, problem_ids: ['aaaa'] }],
    ])('同じ問題の推論パッケージ (%s) では出さない', async (_name, row) => {
      window.history.replaceState(null, '', '/infer/bundles/b1')
      const fetchMock = stubApi(null, [{ ...BUNDLE, ...row }])
      const view = renderStage({ project: 'aaaa' })
      await screen.findByRole('button', { name: 'その他の操作' })
      await waitFor(() => expect(listCalls(fetchMock)).toBe(1))
      // 一覧が画面に反映されたことを, 別の問題を選ぶと文が出ることで確かめてから否定を見る
      view.rerenderWith({ project: 'bbbb' })
      expect(await screen.findByText(MISMATCH)).toBeVisible()
      view.rerenderWith({ project: 'aaaa' })
      await waitFor(() => expect(screen.queryByText(MISMATCH)).toBeNull())
    })

    it('project が無いときは出さず、一覧も読まない', async () => {
      window.history.replaceState(null, '', '/infer/bundles/b1')
      const fetchMock = stubApi(null, [{ ...BUNDLE, problem_id: 'aaaa' }])
      const view = renderStage({ project: null })
      await screen.findByRole('button', { name: 'その他の操作' })
      expect(screen.queryByText(MISMATCH)).toBeNull()
      expect(listCalls(fetchMock)).toBe(0)
      // 画面が動いていることを, 問題を選ぶと一覧を読んで文が出ることで確かめる
      view.rerenderWith({ project: 'bbbb' })
      expect(await screen.findByText(MISMATCH)).toBeVisible()
      expect(listCalls(fetchMock)).toBe(1)
    })

    it('一覧を読み直せなかったときは、出していた文を消す', async () => {
      window.history.replaceState(null, '', '/infer/bundles/b1')
      let fail = false
      const base = stubApi(null, [{ ...BUNDLE, problem_id: 'aaaa' }])
      const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) =>
        fail && String(input) === '/api/infer/bundles' && (init?.method ?? 'GET') === 'GET'
          ? new Response(null, { status: 500 })
          : base(input, init),
      )
      vi.stubGlobal('fetch', fetchMock)
      renderStage({ project: 'bbbb' })
      expect(await screen.findByText(MISMATCH)).toBeVisible()
      // 一覧へ移って読み直しを失敗させ (retry の後に isError), 推論パッケージの画面へ戻る
      fail = true
      fireEvent.click(screen.getByRole('button', { name: '推論パッケージの一覧へ' }))
      await waitFor(() => expect(listCalls(fetchMock as never)).toBe(3))
      await act(async () => {
        window.history.back()
        await new Promise((resolve) => window.setTimeout(resolve, 0))
      })
      await screen.findByRole('button', { name: 'その他の操作' })
      await waitFor(() => expect(listCalls(fetchMock as never)).toBe(5))
      await waitFor(() => expect(screen.queryByText(MISMATCH)).toBeNull())
    })
  })
})
