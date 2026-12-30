import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, Route, Routes } from 'react-router'

import type { ArtifactPreview, Result, Rows } from '../../api/types'
import { ResultPage } from './ResultPage'

/** 書いた式で画像を 3 枚作った結果 */
const picture: Result = {
  id: 'r1',
  bundle: { name: '作った画像', path: '/bundles/made', target: null },
  bundle_id: 'a1',
  source: null,
  created_at: '2026-01-01T00:00:00',
  task: 'none',
  rules: {},
  summary: { rows: 3, predicted: 3, skipped: 0 },
  sentences: ['3 件のうち 3 件を推論。'],
  overall_count: 1,
  columns: ['sample', 'seed', 'status', 'reason', 'artifact'],
  input_columns: [],
  kind: 'noise',
  role: 'generate',
  output_form: 'image',
  column_output: false,
  artifacts: { directory: 'artifacts', column: 'artifact', format: 'npy', form: 'image', count: 3 },
  brief: {
    decided: '3 件で「作った画像」を求めました。',
    verdict: 'unknown',
    level: 'unknown',
    reason: '正解とは比べていません。',
    next: '出力を見て、思った形になっているかを確認してください。',
    points: ['正解とは比べていません。'],
    headline: '3 件で「作った画像」を求めた',
    headline_note: null,
  },
}

const rows: Rows = {
  total: 3,
  offset: 0,
  columns: ['index', ...(picture.columns ?? []), 'decision'],
  rows: [0, 1, 2].map((index) => ({
    index,
    sample: index,
    seed: 0,
    status: 'ok',
    reason: '',
    artifact: `artifacts/00000${index}.npy`,
    decision: '',
  })),
  sort: null,
  title_column: null,
  titles: [null, null, null],
}

/** 渡したファイルの名前 (ファイルを渡さずに作った結果では空) */
let named: string[] = []

/** 1 件の見本 (画像か, 数の並び) */
function preview(index: number): ArtifactPreview {
  const base = {
    row: index,
    file: `00000${index}.npy`,
    name: named[index] ?? null,
    dtype: 'float32',
    values: [0.5],
    norm: 1,
  }
  return shown.output_form === 'image'
    ? {
        ...base,
        form: 'image',
        view: 'image',
        shape: [1, 1],
        size: 1,
        image: [[index]],
        ...painted,
      }
    : shown.output_form === 'audio'
      ? { ...base, form: 'audio', view: 'audio', shape: [1, 8], size: 8, rate: 8, seconds: 1 }
      : { ...base, form: 'vector', view: 'values', shape: [1], size: 1 }
}

let shown = picture

/** 画面と同じ絵を .png で受け取れる画像か (深度などの数の並びでは, 描き方の文が無い) */
let painted: Pick<ArtifactPreview, 'shade' | 'cut'> = {}
const pictures = vi.fn()
const inputs = vi.fn()
const saved = vi.fn()

vi.mock('../../lib/saveFile', () => ({ saveFile: (...args: unknown[]) => saved(...args) }))

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      result: () => Promise.resolve(shown),
      bundle: () => Promise.reject(new Error('無い')),
      rows: () => Promise.resolve(rows),
      artifact: (_id: string, index: number) => Promise.resolve(preview(index)),
      artifactUrl: (id: string, index: number) => `/api/results/${id}/artifacts/${index}/file`,
      pictureUrl: (id: string, index: number) => `/api/results/${id}/artifacts/${index}/picture`,
      pictures: (id: string) => pictures(id) as unknown,
      inputPictures: (id: string, index: number) => inputs(id, index) as unknown,
      inputSoundUrl: (id: string, index: number, column: string | null) =>
        `/api/results/${id}/inputs/${index}/sound?column=${column}`,
      downloadUrl: (id: string) => `/api/results/${id}/download`,
    },
  }),
)

/** 結果の画面を描く (たたむ欄は閉じたまま) */
function show(result: Result) {
  shown = result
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

// 「見る」でカードへ移る (jsdom は scrollIntoView を持たない)
const scrolled = vi.fn()
Element.prototype.scrollIntoView = scrolled

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  painted = {}
  named = []
})

/** 音声を 3 件書き出した結果 */
const sound: Result = {
  ...picture,
  output_form: 'audio',
  artifacts: { ...picture.artifacts!, format: 'wav', form: 'audio' },
}

describe('作ったものの結果の画面', () => {
  it('作った画像を、欄を開かなくても結論のすぐ下に出し、番号でほかの件に替えられる', async () => {
    show(picture)
    const image = await screen.findByRole('img', { name: /^画像 \(0 行目/ })
    const conclusion = screen.getByText('3 件で「作った画像」を求めた')
    const write = screen.getByRole('button', { name: '1 枚に書き出す' })
    expect(conclusion.compareDocumentPosition(image)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
    expect(image.compareDocumentPosition(write)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
    expect(screen.getByText(/0 から 2 の番号で件を選ぶ/)).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText('行 (#)'), { target: { value: '2' } })
    expect(await screen.findByRole('img', { name: /^画像 \(2 行目/ })).toBeInTheDocument()
  })

  it('選んだ件の番号の横に、渡したファイルの名前を出す', async () => {
    named = ['左/01.png', '左/02.png', '左/03.png']
    show(picture)
    expect(await screen.findByText('左/01.png')).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText('行 (#)'), { target: { value: '2' } })
    expect(await screen.findByText('左/03.png')).toBeInTheDocument()
    expect(screen.queryByText('左/01.png')).not.toBeInTheDocument()
  })

  it('件の名前が計算に使っていないファイルのものなら、名前のすぐ下で伝える', async () => {
    named = ['前/00.png']
    const name_note =
      '件の名前は「前」のファイルです。計算に使った画像は「後」で、場所は結果の表の「後」の列にあります。'
    show({ ...picture, name_note })
    const name = await screen.findByText('前/00.png')
    const note = screen.getByText(name_note)
    const image = await screen.findByRole('img', { name: /^画像 \(0 行目/ })
    expect(name.compareDocumentPosition(note)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
    expect(note.compareDocumentPosition(image)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)
  })

  it('写真を渡した結果では、使った元の画像を、選んだ件の出力の横に並べる', async () => {
    const image = [[0, 255]]
    inputs.mockImplementation((_id: string, index: number) =>
      Promise.resolve({
        row: index,
        pictures: [
          {
            name: '前',
            place: `前/0${index}.png`,
            picture: { shape: [1, 1, 2], image, shade: null, lost: null },
            note: null,
          },
          { name: '後', place: `後/0${index}.png`, picture: null, note: '後が見つからない。' },
        ],
        sounds: [],
      }),
    )
    show({ ...picture, kind: 'image', role: 'predict' })
    expect(await screen.findByRole('img', { name: '入力「前」 (前/00.png)' })).toBeInTheDocument()
    expect(screen.getByText('後が見つからない。')).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText('行 (#)'), { target: { value: '2' } })
    expect(await screen.findByRole('img', { name: '入力「前」 (前/02.png)' })).toBeInTheDocument()
    expect(screen.queryByRole('img', { name: '入力「前」 (前/00.png)' })).not.toBeInTheDocument()
  })

  it('深度の画像や配列は、どの値を黒と白にしたかと、測れなかった所の文と一緒に並べる', async () => {
    const shade = 'ファイルに入っている数の 1,000 を黒、3,000 を白にして描いている。'
    const lost = '測れなかった所 (印の 65,535) が 24 個 (全体の 5.0%) あり、黒で描いている。'
    inputs.mockResolvedValue({
      row: 0,
      pictures: [
        {
          name: '深度',
          place: '深度/00.npy',
          picture: { shape: [1, 2], image: [[0, 255]], shade, lost },
          note: '推論した後にこのファイルが書き換えられています。',
        },
      ],
      sounds: [],
    })
    show({ ...picture, kind: 'array', role: 'predict' })
    expect(
      await screen.findByRole('img', { name: '入力「深度」 (深度/00.npy)' }),
    ).toBeInTheDocument()
    expect(screen.getByText(shade)).toBeInTheDocument()
    expect(screen.getByText(lost)).toBeInTheDocument()
    expect(screen.getByText(/書き換えられています/)).toBeInTheDocument()
  })

  it('写真と音の組の結果では、使った写真の横で、使った音を聞ける', async () => {
    inputs.mockImplementation((_id: string, index: number) =>
      Promise.resolve({
        row: index,
        pictures: [
          {
            name: '写真',
            place: `写真/0${index}.png`,
            picture: { shape: [1, 1, 2], image: [[0, 255]], shade: null, lost: null },
            note: null,
          },
        ],
        sounds: [{ name: '音', column: 'audio', place: `音/0${index}.wav`, note: null }],
      }),
    )
    show({ ...picture, kind: 'image', role: 'predict' })
    const photo = await screen.findByRole('img', { name: '入力「写真」 (写真/00.png)' })
    const heard = screen.getByLabelText('入力「音」')
    expect(heard).toHaveAttribute('src', '/api/results/r1/inputs/0/sound?column=audio')
    expect(screen.getByText('入力「音」 (音/00.wav)')).toBeInTheDocument()
    expect(photo.compareDocumentPosition(heard)).toBe(Node.DOCUMENT_POSITION_FOLLOWING)

    fireEvent.change(screen.getByLabelText('行 (#)'), { target: { value: '2' } })
    expect(await screen.findByText('入力「音」 (音/02.wav)')).toBeInTheDocument()
    expect(screen.getByLabelText('入力「音」')).toHaveAttribute(
      'src',
      '/api/results/r1/inputs/2/sound?column=audio',
    )
  })

  it('音だけを渡した結果でも聞け、聞けない音は理由を出す', async () => {
    const note = '入力の音声 01.wav が見つかりません。'
    inputs.mockResolvedValue({
      row: 0,
      pictures: [],
      sounds: [
        { name: null, column: null, place: '00.wav', note: null },
        { name: '声', column: 'voice', place: '01.wav', note },
      ],
    })
    show({ ...picture, kind: 'audio', role: 'predict' })
    expect(await screen.findByLabelText('入力の音声')).toBeInTheDocument()
    expect(screen.getByText(note)).toBeInTheDocument()
    expect(screen.queryByLabelText('入力「声」')).toBeNull()
  })

  it('入力を読めなければ、理由を出し、出力はそのまま見せる', async () => {
    inputs.mockRejectedValue(new Error('表を読めません。'))
    show({ ...picture, kind: 'image', role: 'predict' })
    expect(await screen.findByText('入力を出せない: 表を読めません。')).toBeInTheDocument()
    expect(screen.getByRole('img', { name: /^画像 \(0 行目/ })).toBeInTheDocument()
  })

  it('写真も音も渡さない結果では、入力を探さない', async () => {
    show(picture)
    expect(await screen.findByRole('img', { name: /^画像 \(0 行目/ })).toBeInTheDocument()
    expect(inputs).not.toHaveBeenCalled()
  })

  it('画像を、選んだ 1 枚でも、全ての件をまとめてでも .png で受け取れる', async () => {
    painted = {
      shade: '0 を黒、1 を白にして描いている。この結果の全ての画像で同じにしている。',
      cut: 'この範囲の外の値が 2 個 (全体の 0.4%) あり、黒か白に切った。元の値は .npy で受け取れる。',
    }
    const file = new Blob(['zip'])
    pictures.mockResolvedValue({ file, told: { count: 2, cut: 1, values: 2, skipped: 1 } })
    show({ ...picture, summary: { rows: 3, predicted: 2, skipped: 1 } })
    expect(await screen.findByText(painted.shade!)).toBeInTheDocument()
    expect(screen.getByText(painted.cut!)).toBeInTheDocument()
    expect(screen.getByRole('link', { name: '.png' })).toHaveAttribute(
      'href',
      '/api/results/r1/artifacts/0/picture',
    )
    expect(screen.getByRole('link', { name: '.npy' })).toBeInTheDocument()

    fireEvent.click(screen.getByRole('button', { name: '2 枚を全て .png で受け取る (zip)' }))
    expect(
      await screen.findByText(
        '画像 2 枚を zip で受け取った。このうち 1 枚で、範囲の外の値を黒か白に切った (合わせて 2 個)。画像ごとの数は、zip の中の一覧.csv にある。推論しなかった 1 件の画像は無い。',
      ),
    ).toBeInTheDocument()
    expect(pictures).toHaveBeenCalledWith('r1')
    expect(saved).toHaveBeenCalledWith(file, 'r1-png.zip')
  })

  it('zip を受け取れなければ、理由を出す', async () => {
    painted = { shade: '0 を黒、1 を白にして描いている。', cut: null }
    pictures.mockRejectedValue(new Error('配列を読めません。'))
    show(picture)
    fireEvent.click(await screen.findByRole('button', { name: /^3 枚を全て/ }))
    expect(await screen.findByText('配列を読めません。')).toBeInTheDocument()
    expect(saved).not.toHaveBeenCalled()
  })

  it('深度のような数の並びでは、.npy だけを渡す', async () => {
    show(picture)
    expect(await screen.findByRole('img', { name: /^画像 \(0 行目/ })).toBeInTheDocument()
    expect(screen.getByRole('link', { name: '.npy' })).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: '.png' })).not.toBeInTheDocument()
    expect(screen.queryByRole('button', { name: /\.png/ })).not.toBeInTheDocument()
  })

  it('数の並びのベクトルは、今までどおり「詳しく見る」にたたむ', async () => {
    show({
      ...picture,
      output_form: 'vector',
      artifacts: { ...picture.artifacts!, form: 'vector' },
    })
    expect(await screen.findByText('3 件で「作った画像」を求めた')).toBeInTheDocument()
    expect(screen.queryByLabelText('行 (#)')).not.toBeInTheDocument()
  })

  it.each([
    ['画像', picture, '1 件の出力 (画像)'],
    ['音声', sound, '1 件の入力と出力 (音声)'],
  ])('%sの表の「見る」を押すと、カードへ移って選んだ件を見せる', async (_name, result, title) => {
    show(result)
    fireEvent.click(await screen.findByRole('button', { name: /^詳しく見る/ }))
    fireEvent.click(await screen.findByRole('button', { name: '2 行目の出力を見る', hidden: true }))
    const card = screen.getByRole('heading', { name: title }).closest('#result-made')
    expect(card).not.toBeNull()
    expect(scrolled.mock.contexts.at(-1)).toBe(card)
    expect(screen.getByLabelText('行 (#)')).toHaveValue(2)
    expect(screen.getByLabelText('行 (#)')).toHaveFocus()
  })

  it.each([
    ['画像', picture],
    ['音声', sound],
  ])('1 件も推論できなかった%sの結果には、選ぶカードを出さない', async (_name, result) => {
    show({
      ...result,
      summary: { rows: 3, predicted: 0, skipped: 3 },
      brief: { ...result.brief!, headline: '「作った画像」を 1 件も求められなかった' },
    })
    expect(await screen.findByText('「作った画像」を 1 件も求められなかった')).toBeInTheDocument()
    expect(screen.queryByLabelText('行 (#)')).not.toBeInTheDocument()
    expect(screen.queryByText('推論した行がない。')).not.toBeInTheDocument()
  })
})
