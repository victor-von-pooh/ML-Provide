import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { ArtifactPreview, Result, Rows } from '../../api/types'
import { AUDIO_UNPLAYABLE } from './AudioCard'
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

/** 1 件の音声の見本 (入力が動かされた行は, 入力の場所の代わりに理由) */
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

// 「見る」でカードへ移る (jsdom は scrollIntoView を持たない)
Element.prototype.scrollIntoView = vi.fn()

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(result),
      bundle: () => Promise.reject(new Error('無い')),
      rows: () => Promise.resolve(rows),
      artifact: (_id: string, index: number) => Promise.resolve(preview(index)),
      artifactUrl: (id: string, index: number) => `/api/results/${id}/artifacts/${index}/file`,
      inputUrl: (id: string, index: number) => `/api/results/${id}/inputs/${index}/file`,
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

    // 入力を動かした行は, 出力だけを鳴らして理由を出す
    fireEvent.change(screen.getByLabelText('行 (#)'), { target: { value: '2' } })
    expect(await screen.findByText(/入力の音声 noisy\/02.wav が/)).toBeInTheDocument()
    expect(screen.getByLabelText('出力の音声')).toHaveAttribute(
      'src',
      '/api/results/r1/artifacts/2/file',
    )
    expect(screen.queryByLabelText('入力の音声')).not.toBeInTheDocument()

    // 鳴らせなかったときは, 考えられる理由を言う. 行を替えると, その行の音声で出し直す
    fireEvent.error(screen.getByLabelText('出力の音声'))
    expect(screen.getByRole('status')).toHaveTextContent(AUDIO_UNPLAYABLE)
    fireEvent.change(screen.getByLabelText('行 (#)'), { target: { value: '1' } })
    expect(await screen.findByText('入力の音声 (noisy/01.wav)')).toBeInTheDocument()
    expect(screen.queryByText(AUDIO_UNPLAYABLE)).not.toBeInTheDocument()
  })
})
