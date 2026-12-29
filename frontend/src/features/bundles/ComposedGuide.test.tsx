import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter } from 'react-router'

import type { Answers, ExperimentRow, StageProgress } from '../../api/types'
import { composedStep } from '../../lib/composed'
import { StageContext, type StageValue } from '../../lib/stage'
import { BundlesPage } from './BundlesPage'

const PROJECT = '0123456789ab'

/** 使う値 1 つの, 実験の一覧の行 */
function valueRow(value: string, reason: string | null = null, run = '1'): ExperimentRow {
  return {
    path: reason === null ? `/project/outputs/${run}/inference/${value}` : null,
    value,
    reason,
    project: '/project',
    problem: '画像を縮める',
    problem_ids: [PROJECT],
    problems: [{ id: PROJECT, name: '画像を縮める' }],
    experiment: `squeeze/${run}`,
    modified: '2026-01-02T00:00:00',
    bundle_id: null,
    verdict: {
      level: 'unknown',
      title: '判定できません',
      text: null,
      chance: null,
      reason: '比べる相手がありません',
      split: null,
      rows: null,
      p_value: null,
    },
  }
}

const NONE: StageProgress = { state: 'none', summary: '', back: null, next: null }

const stage: StageValue = {
  project: PROJECT,
  onProjectChange: vi.fn(),
  embedded: true,
  onStageChange: vi.fn(),
  onProgressChange: vi.fn(),
}

/** 推論パッケージが 1 つも無い問題の一覧の画面を, 答えを差し替えて描く */
function show(answers: object, rows: ExperimentRow[], progress: StageProgress) {
  vi.stubGlobal(
    'fetch',
    vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url.includes('/answers?')) return Response.json({ solved: false, runs: [], ...answers })
      if (url.includes('/progress')) return Response.json(progress)
      if (url.includes('/experiments'))
        return Response.json({
          problems: '/problems',
          projects: 1,
          truncated: false,
          experiments: rows,
        })
      return Response.json([])
    }),
  )
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <StageContext value={stage}>
        <MemoryRouter>
          <BundlesPage />
        </MemoryRouter>
      </StageContext>
    </QueryClientProvider>,
  )
}

/** 緑のボタンの文 */
const greens = (container: HTMLElement) =>
  Array.from(container.querySelectorAll('button.bg-primary-bg')).map((b) => b.textContent)

/** 足し方の一覧のボタンの文 */
function ways(): (string | null)[] {
  fireEvent.click(screen.getByRole('button', { name: '推論パッケージを足す' }))
  const list = screen.getByRole('list', { name: '推論パッケージの足し方' })
  return within(list)
    .getAllByRole('button')
    .map((way) => way.textContent)
}

beforeEach(() => {
  // jsdom は dialog の showModal を持たないので, 開いた目印だけ付ける
  HTMLDialogElement.prototype.showModal = function (this: HTMLDialogElement) {
    this.setAttribute('open', '')
  }
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  vi.clearAllMocks()
})

describe('式で組み立てた課題の、次にすることの決め方', () => {
  const written = { uses: true, writes: false, makes: true, runs: [] }

  it('推論パッケージのある実験が 1 つでもあれば、登録する', () => {
    const rows = [valueRow('戻した画像', '計算できません。', '2'), valueRow('縮めた数')]
    expect(composedStep(written, rows, NONE).action).toBe('register')
  })

  it('使う値を書いていなければ、問題の設定の問いを名指す', () => {
    const step = composedStep({ ...written, uses: false, makes: false }, [], NONE)
    expect(step.action).toBe('problem')
    expect(step.text).toContain('「学習の後に使う値は何ですか」')
  })

  it('値を書いても推論の段階で計算できない課題では、その理由だけを出す', () => {
    const skip: StageProgress = { state: 'skip', summary: 'まだ作れません。', back: null }
    expect(composedStep(written, [], skip)).toEqual({
      text: 'まだ作れません。',
      reasons: [],
      action: null,
    })
  })

  it('作れなかった理由は、最も新しい実験の分だけを出す', () => {
    const rows = [
      valueRow('戻した画像', '複素数の値は渡せません。', '2'),
      valueRow('縮めた数', '古い理由。'),
    ]
    const step = composedStep(written, rows, NONE)
    expect(step.action).toBe('problem')
    expect(step.reasons).toEqual([{ name: '戻した画像', reason: '複素数の値は渡せません。' }])
  })

  it('推論パッケージを作る学習のコードが無ければ、学習ではなく書き出しへ送る', () => {
    const step = composedStep({ ...written, makes: false }, [], NONE)
    expect(step.action).toBe('problem')
    expect(step.text).toContain('書き出してから学習する')
  })

  it('学習のコードが推論パッケージを作るなら、学習へ送る', () => {
    expect(composedStep(written, [], NONE).action).toBe('train')
    expect(composedStep(written, [], undefined).action).toBe('train')
  })

  it('文を書かせる言語モデルの課題では、使う値を書かせずに、書き出しか学習へ送る', () => {
    const writer = { ...written, uses: false, writes: true }
    const before = composedStep({ ...writer, makes: false }, [], NONE)
    expect(before.action).toBe('problem')
    expect(before.text).toContain('書き出してから学習する')
    const ready = composedStep(writer, [], NONE)
    expect(ready.action).toBe('train')
    expect(ready.text).toContain('先に学習・評価の段階で学習する')
    for (const step of [before, ready]) {
      expect(step.text).toContain('新しい文を渡して書かせる言語モデルごとに作る')
      expect(step.text).not.toContain('学習の後に使う値')
    }
    const made = composedStep(writer, [valueRow('policy が書く文')], NONE)
    expect(made.action).toBe('register')
    expect(made.text).toContain('新しい文を渡して続きを書かせられる')
    // 使う値も書いた課題では, 両方ができる
    expect(composedStep({ ...writer, uses: true }, [], NONE).text).toContain(
      '「学習の後に使う値」と、新しい文を渡して書かせる言語モデルごとに作る',
    )
  })

  it('済んだ学習に言語モデルの推論パッケージが無ければ、確かめる設定を名指す', () => {
    const run = { finished: true } as Answers['runs'][number]
    const writer = { ...written, uses: false, writes: true }
    const step = composedStep({ ...writer, runs: [run] }, [], NONE)
    expect(step.action).toBe('train')
    expect(step.text).toContain('language.inference が false')
    const running = composedStep({ ...writer, runs: [{ ...run, finished: false }] }, [], NONE)
    expect(running.text).not.toContain('language.inference')
  })

  it('問題の設定が仕上がっていなければ、学習へ送らない', () => {
    const summary = '問題の設定が仕上がっていません。'
    const step = composedStep(written, [], { state: 'blocked', summary, back: 'problem' })
    expect(step).toEqual({ text: summary, reasons: [], action: 'problem' })
  })
})

describe('式で組み立てた課題の、推論パッケージの一覧', () => {
  it('学習の結果から作る欄を出さず、問題の設定の段階へ送る', async () => {
    const { container } = show({ uses: false, makes: false }, [], {
      state: 'blocked',
      summary: '',
      back: 'train',
    })
    const go = await screen.findByRole('button', { name: '問題の設定の段階へ' })
    expect(greens(container)).toEqual(['問題の設定の段階へ'])
    // 学習の足りない問題の案内は, 式で組み立てた課題の案内に替わる
    expect(screen.queryByRole('button', { name: '学習・評価の段階へ' })).toBeNull()
    expect(ways()).toEqual(['実験の一覧から登録', '場所で登録', '見本の推論パッケージを入れる'])
    fireEvent.click(go)
    expect(stage.onStageChange).toHaveBeenCalledWith('problem')
  })

  it('学習が作った推論パッケージがあれば、登録するボタンだけを緑にし、実験の一覧を開く', async () => {
    const { container } = show({ uses: true, makes: true }, [valueRow('縮めた数')], {
      ...NONE,
      next: { label: '登録', detail: '判定を確認してから選びます。', path: '/?add=experiments' },
    })
    const button = await screen.findByRole('button', {
      name: '学習が作った推論パッケージを登録する',
    })
    expect(greens(container)).toEqual(['学習が作った推論パッケージを登録する'])
    fireEvent.click(button)
    const dialog = await screen.findByRole('dialog', { name: '実験の一覧から登録' })
    expect(await within(dialog).findByText('縮めた数')).toBeInTheDocument()
  })

  it('作れなかった値を、理由と並べる', async () => {
    show({ uses: true, makes: true }, [valueRow('戻した画像', '複素数の値は渡せません。')], NONE)
    const list = await screen.findByRole('list', { name: '作れなかった値と理由' })
    expect(list).toHaveTextContent('戻した画像: 複素数の値は渡せません。')
  })

  it('ほかの課題では、学習の結果から作るボタンを今までどおり緑にする', async () => {
    const { container } = show({ uses: null, makes: false }, [], {
      state: 'skip',
      summary: '',
      back: null,
    })
    await screen.findByRole('button', { name: '学習の結果から作る' })
    expect(greens(container)).toEqual(['学習の結果から作る'])
  })
})
