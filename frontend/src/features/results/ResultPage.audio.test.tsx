import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { ArtifactPreview, Result, ResultArrays, Rows } from '../../api/types'
import type { ArrayViewData } from '../../components/array-view-utils'
import { AUDIO_UNPLAYABLE, SHOWN_PARTS } from './AudioCard'
import { ResultPage } from './ResultPage'

// たたむ欄の中身を確かめるので, 欄を開いた形で描く
vi.mock('../../components/common', async (importOriginal) =>
  (await import('../../test/foldsOpen')).foldsOpen(importOriginal),
)

// 雑音の入った音声 4 件の音声の結果. 3 件を推論し, 4 件目は読めない
const measured =
  '渡したデータの、学習に使っていない 3 件で測った SI-SDR は 12.5 です。予測できなかった 1 件は外しました。'
const result: Result = {
  id: 'r1',
  bundle: { name: 'denoise', path: '/bundles/denoise', target: 'clean' },
  bundle_id: 'a1',
  source: '/data/fresh',
  created_at: '2026-01-01T00:00:00',
  task: 'none',
  rules: {},
  summary: { rows: 4, predicted: 3, skipped: 1, seconds: 0.75 },
  sentences: ['4 件のうち 3 件を推論 (1 件は推論できず)。', '出力の音声は合計 0.75 秒。'],
  overall_count: 2,
  columns: ['path', 'sample_rate', 'duration', 'status', 'reason', 'artifact', 'seconds'],
  input_columns: ['path', 'sample_rate', 'duration'],
  kind: 'audio',
  role: 'predict',
  output_form: 'audio',
  column_output: false,
  artifacts: {
    directory: 'artifacts',
    column: 'artifact',
    format: 'wav',
    form: 'audio',
    count: 3,
    rate: 8000,
  },
  brief: {
    decided: '3 件を推論し、出力の音声を 3 件書き出しました。',
    verdict: 'unknown',
    level: 'unknown',
    reason: '比べる相手が無いので判定していません。渡したデータの正解と比べた数は参考です。',
    next: '1 件ずつ入力と出力の音声を聞き比べて、思った音になっているかを確認してください。',
    points: [measured],
    measures: [{ text: measured, role: 'other' }],
    headline: '3 件を推論し、出力の音声を 3 件書き出した',
    headline_note: '出力の音声は合計 0.75 秒。推論しなかったのは 1 件。',
  },
}

/** 予測の表の 1 行 */
function row(index: number, ok = true) {
  return {
    index,
    path: `noisy/0${index}.wav`,
    sample_rate: 8000,
    duration: 0.25,
    status: ok ? 'ok' : 'skipped',
    reason: ok ? '' : '音声を読めませんでした。',
    artifact: ok ? `artifacts/00000${index}.wav` : '',
    seconds: ok ? 0.25 : null,
    decision: ok ? '' : '予測なし',
  }
}

const rows: Rows = {
  total: 4,
  offset: 0,
  columns: ['index', ...(result.columns ?? []), 'decision'],
  rows: [row(0), row(1), row(2), row(3, false)],
  sort: null,
  title_column: null,
  titles: [null, null, null, null],
}

/** 1 件の音声の見本 (入力が動かされた行は入力の場所の代わりに理由) */
function preview(index: number): ArtifactPreview {
  const moved = index === 2
  return {
    row: index,
    file: `00000${index}.wav`,
    form: 'audio',
    view: 'audio',
    shape: [1, 2000],
    dtype: 'int16',
    values: [],
    size: 2000,
    norm: null,
    rate: 8000,
    seconds: 0.25,
    input: moved ? null : `noisy/0${index}.wav`,
    input_note: moved
      ? '入力の音声 noisy/02.wav が、推論したデータの場所 /data/fresh の中に見つかりません (動かしたか消した可能性があります)。'
      : null,
  }
}

/** 波形の図の値 */
function wave(values: number[], channels = ['0']): ArrayViewData {
  return {
    form: 'array',
    view: 'line',
    slice: null,
    values,
    shape: [channels.length, 2000],
    channels,
    min: Math.min(...values),
    max: Math.max(...values),
    reduced: true,
  }
}

const moved =
  '入力の音声 noisy/02.wav が、推論したデータの場所 /data/fresh の中に見つかりません (推論した後にデータが変わった可能性があります)。推論したときのデータに戻すか、今のデータで推論し直してください。'

const outlined = '長い音の波形は、短い区間ごとの一番小さい値と一番大きい値を結んで描いています。'

/** 1 件の入力か出力の波形 (出力はチャンネルごとに大きさが違う) */
function arrays(index: number, side: 'input' | 'output', channel: number): ResultArrays {
  const input = side === 'input'
  // 動かした入力は図も読めない
  if (input && index === 2) return { row: index, name: null, panels: {}, note: moved }
  const view = wave(
    input ? [-0.8, 0.8] : [-0.2 * (channel + 1), 0.2 * (channel + 1)],
    input || !now.extra.parts?.length ? ['0'] : now.extra.parts,
  )
  return {
    row: index,
    name: `noisy/0${index}.wav`,
    panels: input ? { input: view } : { prediction: view },
    note: outlined,
    ...(input ? now.given : {}),
  }
}

/** 今のテストで返す結果と, 音声の見本と入力の図に足す項目 */
const now: {
  result: Result
  extra: Partial<ArtifactPreview>
  given: Partial<ResultArrays>
  asked: number[]
} = {
  result,
  extra: {},
  given: {},
  asked: [],
}

// 「見る」でカードへ移る (jsdom は scrollIntoView を持たない)
Element.prototype.scrollIntoView = vi.fn()

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(now.result),
      bundle: () => Promise.reject(new Error('無い')),
      rows: () => Promise.resolve(rows),
      artifact: (_id: string, index: number) =>
        Promise.resolve({ ...preview(index), ...now.extra }),
      artifactUrl: (id: string, index: number, channel?: number) =>
        `/api/results/${id}/artifacts/${index}/file${channel === undefined ? '' : `?channel=${channel}`}`,
      resultArrays: (
        _id: string,
        index: number,
        params: { side: 'input' | 'output'; channel: number },
      ) => {
        if (params.side === 'output') now.asked.push(params.channel)
        return Promise.resolve(arrays(index, params.side, params.channel))
      },
      inputUrl: (id: string, index: number) => `/api/results/${id}/inputs/${index}/file`,
      runUrl: (id: string, index: number, channel?: number) =>
        `/api/results/${id}/runs/${index}/file${channel === undefined ? '' : `?channel=${channel}`}`,
      runInputUrl: (id: string, index: number) => `/api/results/${id}/runs/${index}/input`,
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

beforeEach(() => {
  Object.assign(now, { result, extra: {}, given: {}, asked: [] })
})

describe('音声の結果の画面', () => {
  it('件で数えた結論、出力の秒の合計、正解と比べた SI-SDR を出す', async () => {
    renderPage()
    expect(await screen.findByText('3 件を推論し、出力の音声を 3 件書き出した')).toBeInTheDocument()
    expect(
      screen.getByText('出力の音声は合計 0.75 秒。推論しなかったのは 1 件。'),
    ).toBeInTheDocument()
    expect(screen.getByText('音声ごとに、出力の音声を書き出しました。')).toBeInTheDocument()
    expect(screen.getAllByText(measured).length).toBeGreaterThan(0)

    // 件数の札の 4 つ目は出力の音声の秒の合計と書き出した数
    const more = screen.getByRole('region', { name: '詳しく' })
    expect(within(more).getByText('出力の音声')).toBeInTheDocument()
    expect(within(more).getByText('0.75 秒')).toBeInTheDocument()
    expect(within(more).getByText('書き出した wav 3 件')).toBeInTheDocument()
    expect(within(more).getByText('1 件ごとの音声と予測の表 (4 件)')).toBeInTheDocument()
    // 結論の決め方の欄は出さない
    expect(screen.queryByText('結論の決め方')).not.toBeInTheDocument()
  })

  it('1 件ごとに入力と出力の音声を並べて鳴らし、行を選び直せる', async () => {
    renderPage()
    // 推論した最初の行の入力と出力 (配列の見本は出さない)
    const input = await screen.findByLabelText('入力の音声')
    const output = screen.getByLabelText('出力の音声')
    expect(input).toHaveAttribute('src', '/api/results/r1/inputs/0/file')
    expect(output).toHaveAttribute('src', '/api/results/r1/artifacts/0/file')
    expect(input.tagName).toBe('AUDIO')
    expect(screen.getByText('入力の音声 (noisy/00.wav)')).toBeInTheDocument()
    expect(screen.getByText(/出力は 0.25 秒、8,000 Hz、1 チャンネル/)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: '.wav' })).toHaveAttribute(
      'href',
      '/api/results/r1/artifacts/0/file',
    )
    expect(screen.queryByText(/1 件の出力/)).not.toBeInTheDocument()

    // 表の「見る」で行を選ぶと, その行の音声に替わる
    fireEvent.click(await screen.findByRole('button', { name: '1 行目の出力を見る' }))
    expect(await screen.findByText('入力の音声 (noisy/01.wav)')).toBeInTheDocument()
    expect(screen.getByLabelText('入力の音声')).toHaveAttribute(
      'src',
      '/api/results/r1/inputs/1/file',
    )

    // 入力を動かした行は出力だけを鳴らして理由を出す
    fireEvent.change(screen.getByLabelText('行 (#)'), { target: { value: '2' } })
    expect(await screen.findByText(/入力の音声 noisy\/02.wav が/)).toBeInTheDocument()
    expect(screen.getByLabelText('出力の音声')).toHaveAttribute(
      'src',
      '/api/results/r1/artifacts/2/file',
    )
    expect(screen.queryByLabelText('入力の音声')).not.toBeInTheDocument()

    // 鳴らせなかったときは, 考えられる理由を言う. 行を替えると, その行の音声で出し直す
    fireEvent.error(screen.getByLabelText('出力の音声'))
    expect(screen.getByText(AUDIO_UNPLAYABLE)).toBeInTheDocument()
    fireEvent.change(screen.getByLabelText('行 (#)'), { target: { value: '1' } })
    expect(await screen.findByText('入力の音声 (noisy/01.wav)')).toBeInTheDocument()
    expect(screen.queryByText(AUDIO_UNPLAYABLE)).not.toBeInTheDocument()
  })

  it('組の片方だけを使う式の結果では、使った側の音声を聞け、その名前と場所が出る', async () => {
    const place = '人の声/00.wav'
    now.extra = { input: place }
    now.given = { given: { name: '人の声', place } }
    renderPage()
    const input = await screen.findByLabelText('入力「人の声」')
    expect(input).toHaveAttribute('src', '/api/results/r1/inputs/0/file')
    expect(screen.getByText(`入力「人の声」 (${place})`)).toBeInTheDocument()
    expect(screen.queryByLabelText('入力の音声')).not.toBeInTheDocument()
    cleanup()

    // 使った側が画像などで聞けないときは, 理由を探させず, 図だけを出す
    const grid = { ...wave([0, 1]), view: 'grid' as const, shape: [1, 1, 2], values: [[0, 1]] }
    now.extra = { input: null, input_note: null }
    now.given = {
      given: { name: '地図', place: '地図/00.npy' },
      panels: { input: grid },
      note: null,
    }
    renderPage()
    const map = await screen.findByRole('figure', { name: /^入力「地図」/ })
    expect(map).toHaveTextContent('地図/00.npy')
    const labelled = screen.getAllByLabelText(/^入力/).map((element) => element.tagName)
    expect(labelled).not.toContain('AUDIO')
  })

  it('長い録音を区間に分けた結果では、録音ごとに、渡した録音とつないだ出力を聞き比べられる', async () => {
    now.result = {
      ...result,
      output_runs: [
        { name: 'mix/06.wav', steps: 80, empty: 0, seconds: 120 },
        { name: 'mix/07.wav', steps: 80, empty: 3, seconds: 120.5 },
        { name: 'mix/08.wav', steps: 2, empty: 2, seconds: 3 },
      ],
    }
    renderPage()
    const output = await screen.findByLabelText('出力の音声 (録音の全体)')
    expect(output).toHaveAttribute('src', '/api/results/r1/runs/0/file')
    expect(screen.getByLabelText('渡した録音')).toHaveAttribute(
      'src',
      '/api/results/r1/runs/0/input',
    )
    expect(screen.getByText('渡した録音 (mix/06.wav)')).toBeInTheDocument()
    const link = () => screen.queryByRole('link', { name: '録音と同じ長さの .wav' })
    expect(link()).toHaveAttribute('href', '/api/results/r1/runs/0/file')
    expect(screen.queryByText(/推論できなかった区間/)).not.toBeInTheDocument()
    // 区間ごとの欄も, 下に残す
    expect(screen.getByText('区間ごとの入力と出力 (音声)')).toBeInTheDocument()

    const field = screen.getByLabelText('録音')
    expect(within(field).getByText('mix/07.wav (120.5 秒)')).toBeInTheDocument()
    fireEvent.change(field, { target: { value: '1' } })
    expect(screen.getByLabelText('出力の音声 (録音の全体)')).toHaveAttribute(
      'src',
      '/api/results/r1/runs/1/file',
    )
    expect(
      screen.getByText(/推論できなかった区間が 3 件あります。その所は無音です。/),
    ).toBeInTheDocument()

    // 答えの無い録音は渡した録音だけを聞ける
    fireEvent.change(field, { target: { value: '2' } })
    expect(screen.queryByLabelText('出力の音声 (録音の全体)')).not.toBeInTheDocument()
    expect(link()).toBeNull()
    expect(screen.getByText('この録音には、推論できた区間がありません。')).toBeInTheDocument()
  })

  it('別々の音に分けた録音の出力は録音の長さのまま 1 つずつ聞ける', async () => {
    now.result = {
      ...result,
      output_runs: [{ name: 'mix/06.wav', steps: 80, empty: 0, seconds: 120 }],
    }
    now.extra = { parts: ['声', '伴奏'], apart: true, shape: [2, 2000] }
    renderPage()
    const voice = await screen.findByLabelText('出力の音声 (声、録音の全体)')
    expect(voice).toHaveAttribute('src', '/api/results/r1/runs/0/file?channel=0')
    expect(screen.getByLabelText('出力の音声 (伴奏、録音の全体)')).toHaveAttribute(
      'src',
      '/api/results/r1/runs/0/file?channel=1',
    )
  })

  it('区間に分けていない結果には、録音ごとの欄を出さない', async () => {
    renderPage()
    await screen.findByLabelText('出力の音声')
    expect(screen.getByText('1 件の入力と出力 (音声)')).toBeInTheDocument()
    expect(screen.queryByText('録音ごとの入力と出力')).not.toBeInTheDocument()
  })

  it('入力と出力の波形を、同じ範囲で並べる', async () => {
    renderPage()
    const input = await screen.findByRole('figure', { name: '入力の音声の波形' })
    const output = await screen.findByRole('figure', { name: '出力の音声の波形' })
    // 小さい出力の波も, 入力と同じ範囲で描く
    await waitFor(() => {
      for (const figure of [input, output]) {
        expect(within(figure).getByText('0.8')).toBeInTheDocument()
        expect(within(figure).getByText('-0.8')).toBeInTheDocument()
      }
      // 説明には, 図ごとの範囲を書く
      expect(within(input).getByText('値の範囲 -0.8 から 0.8')).toBeInTheDocument()
      expect(within(output).getByText('値の範囲 -0.2 から 0.2')).toBeInTheDocument()
    })
    // 入力と出力に共通の断りは 1 度だけ
    expect(screen.getAllByText(outlined)).toHaveLength(1)
  })

  it('左右の音は一緒にも 1 つずつも聞ける', async () => {
    now.extra = { shape: [2, 2000], parts: ['左', '右'], apart: false }
    renderPage()
    expect(await screen.findByLabelText('出力の音声')).toHaveAttribute(
      'src',
      '/api/results/r1/artifacts/0/file',
    )
    expect(screen.getByLabelText('出力の音声 (左)')).toHaveAttribute(
      'src',
      '/api/results/r1/artifacts/0/file?channel=0',
    )
    expect(screen.getByLabelText('出力の音声 (右)')).toHaveAttribute(
      'src',
      '/api/results/r1/artifacts/0/file?channel=1',
    )
    // 波形は 1 つの枠で, 左右を切り替えて見る
    const figure = await screen.findByRole('figure', { name: '出力の音声の波形' })
    expect(within(figure).getByRole('button', { name: '左' })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
    fireEvent.click(within(figure).getByRole('button', { name: '右' }))
    expect(within(figure).getByRole('button', { name: '右' })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
    expect(screen.queryByText(/別々の音を/)).not.toBeInTheDocument()
  })

  it('式で分けた音は値の名前で 1 つずつ並べる', async () => {
    const formula = {
      name: '分けた音',
      formula: 'S(audio)',
      whole: false,
      seed: null,
      sentences: [],
    }
    now.result = { ...result, formula }
    now.extra = { shape: [2, 2000], parts: ['1 つ目', '2 つ目'], apart: true, gain: 0.5 }
    renderPage()
    expect(await screen.findByLabelText('分けた音 (1 つ目)')).toBeInTheDocument()
    expect(screen.getByLabelText('分けた音 (2 つ目)')).toBeInTheDocument()
    // 重ねて鳴らすと元の音に戻るので, 一緒の再生は出さない
    expect(screen.queryByLabelText('分けた音')).not.toBeInTheDocument()
    expect(screen.getByText(/別々の音を、1 つの .wav のチャンネルに分けて/)).toBeInTheDocument()
    expect(screen.getByText(/割れるので、0.5 倍に小さくして/)).toBeInTheDocument()
    expect(screen.getByText('「分けた音」を計算し、音声を書き出しました。')).toBeInTheDocument()
  })

  it('音が多いときは、初めのいくつかだけを並べる', async () => {
    const parts = Array.from({ length: 12 }, (_, at) => `${at + 1} つ目`)
    now.extra = { shape: [12, 2000], parts, apart: true }
    renderPage()
    expect(await screen.findByLabelText(`出力の音声 (${SHOWN_PARTS} つ目)`)).toBeInTheDocument()
    expect(screen.queryByLabelText('出力の音声 (9 つ目)')).not.toBeInTheDocument()
    expect(screen.getByText(/残りの 4 つは .wav のファイルに入っています/)).toBeInTheDocument()
    expect(Math.max(...now.asked)).toBe(SHOWN_PARTS - 1)
  })
})
