import { cleanup, fireEvent, render, screen } from '@testing-library/react'

import type { ArtifactPreview, Description } from '../../api/types'
import { ArtifactBody } from '../results/ArtifactCard'
import { OutputNotices, OutputView } from './OutputView'
import { WeightLicenses } from './WeightLicenses'

const base: Description = {
  path: '/b',
  name: 'mask',
  created_at: null,
  kind: 'table',
  task: 'none',
  target: null,
  classes: [],
  features: ['a'],
  text_column: null,
  reading: { loader: null, options: {} },
  steps: [],
  item_steps: [],
  model: { name: null, inputs: {}, output: null, kind: 'logits' },
  run: null,
  conclusion: {},
  check: null,
  notes: [],
}

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('列の出力でない推論パッケージの画面', () => {
  it('役割、出力の形、正解、手順、学習済みの重みを出す', () => {
    render(
      <OutputView
        description={{
          ...base,
          format_version: 3,
          role: 'generate',
          output: { form: 'vector', shape: [16] },
          column_output: false,
          target_info: { kind: 'mask', origin: { type: 'process', name: '今の判定' } },
          procedure: { name: 'ddim', steps: 50, seed: 0, options: { eta: 0 } },
          pretrained: [
            {
              node: 'backbone',
              hub_id: 'org/model',
              pinned_revision: 'abc',
              license: 'other',
              redistributable: false,
              place: 'source',
            },
          ],
        }}
        modelLoaded={false}
      />,
    )
    expect(screen.getByText('生成する')).toBeInTheDocument()
    expect(screen.getByText(/ベクトル/)).toBeInTheDocument()
    expect(screen.getByText(/結論は件数だけです/)).toBeInTheDocument()
    expect(screen.getByText(/今ある処理の出力/)).toBeInTheDocument()
    expect(screen.getByText('ddim')).toBeInTheDocument()
    expect(screen.getByText(/50 回、乱数の種/)).toBeInTheDocument()
    expect(screen.getByRole('list', { name: '学習済みの重みの置き方' })).toHaveTextContent(
      'org/model @ abc',
    )
    expect(screen.getByText(/再配布できない/)).toBeInTheDocument()
    expect(screen.getByText(/推論のときに読み/)).toBeInTheDocument()
  })

  it('重みのライセンスの欄が情報を出すときは、学習済みの重みの欄に同じ情報を出さない', () => {
    const pretrained = [
      {
        node: 'backbone',
        hub_id: 'org/model',
        pinned_revision: 'abc',
        license: 'other',
        redistributable: false,
        place: 'bundle',
        source: '読み取り不可',
      },
    ]
    const entry = {
      node: 'backbone',
      name: 'org/model',
      trained: true,
      license: 'other',
      status: 'unknown',
      status_name: '商用で使えるか分からない',
      unknown_reason: null,
      reason: null,
      steps: null,
      basis: 'source',
      url: null,
      source: '読み取り不可',
      attribution: null,
      credit: null,
    }
    // 画面の全体では, 欄の側が 1 回だけ出す. 1 つの公開のモデルの 2 つの部分は, 文が同じなのでまとめる
    const { container } = render(
      <>
        <WeightLicenses licenses={[entry, { ...entry, node: 'decoder' }]} />
        <OutputView description={{ ...base, pretrained, licenses: [entry] }} modelLoaded={false} />
      </>,
    )
    expect(container.textContent?.match(/情報: 読み取り不可/g)).toHaveLength(1)
    container.remove()
    // ライセンスの欄が無い前のキャッシュは、この欄に出す
    render(<OutputView description={{ ...base, pretrained }} modelLoaded={false} />)
    expect(screen.getAllByText(/情報: 読み取り不可/)).toHaveLength(1)
    cleanup()
    render(<OutputView description={{ ...base, pretrained, licenses: [] }} modelLoaded={false} />)
    expect(screen.getAllByText(/情報: 読み取り不可/)).toHaveLength(1)
  })

  it('表の出力の推論パッケージは列の名前と型、種類の数を出し、作った表を CSV で書き出せると書く', () => {
    render(
      <OutputView
        description={{
          ...base,
          kind: 'noise',
          format_version: 7,
          role: 'generate',
          output: {
            form: 'table',
            shape: [5],
            columns: [
              { name: 'price', type: 'number', mean: 100, std: 20, integer: false },
              { name: 'count', type: 'number', mean: 3, std: 1.5, integer: true },
              { name: 'color', type: 'category', categories: ['blue', 'green', 'red'] },
            ],
          },
          column_output: false,
        }}
        modelLoaded={false}
      />,
    )
    expect(screen.getByText('(列 3、1 件の幅 5)')).toBeInTheDocument()
    expect(screen.getByText(/CSV で書き出せます/)).toBeInTheDocument()
    const list = screen.getByRole('list', { name: '表の列の名前と型' })
    expect(list).toHaveTextContent('price: 数 (平均 100、標準偏差 20)')
    expect(list).toHaveTextContent('count: 整数 (平均 3、標準偏差 1.5)')
    expect(list).toHaveTextContent('color: 種類 (3 種類: blue, green, red)')
  })

  it('バージョン 2 の推論パッケージは予測するとクラスで、件数だけとは書かない', () => {
    render(
      <OutputView
        description={{ ...base, format_version: 2, role: 'predict', output: { form: 'class' } }}
        modelLoaded={false}
      />,
    )
    expect(screen.getByText('予測する')).toBeInTheDocument()
    expect(screen.queryByText(/結論は件数だけです/)).not.toBeInTheDocument()
    // 繰り返しの手順と学習済みの重みは, 欄の値が「-」
    for (const name of ['繰り返しの手順', '学習済みの重み']) {
      expect(screen.getByText(name, { selector: 'dt' }).nextElementSibling).toHaveTextContent(/^-$/)
    }
  })

  it('数値の配列の推論パッケージは、値の範囲まで出す結論を書く', () => {
    render(
      <OutputView
        description={{ ...base, kind: 'array', output: { form: 'array' }, column_output: false }}
        modelLoaded={false}
      />,
    )
    expect(screen.getByText(/結論は件数と予測の値の範囲です/)).toBeInTheDocument()
    expect(screen.queryByText(/結論は件数だけです/)).toBeNull()
  })

  it('予測を元の単位の値と言えない推論パッケージには、注意と直し方を出す', () => {
    const { container, rerender } = render(<OutputNotices target={null} warnings={[]} />)
    expect(container).toBeEmptyDOMElement()
    rerender(
      <OutputNotices
        target={null}
        warnings={[]}
        unit={{ text: '標準化されたままの値です。', next: '作り直してください。' }}
      />,
    )
    const note = screen.getByRole('note', { name: '推論パッケージの注意' })
    expect(note).toHaveTextContent('標準化されたままの値です。')
    expect(note).toHaveTextContent('作り直してください。')
  })

  it('時間の区間の推論パッケージは区間に戻す決め方と、区間の数まで出す結論を書く', () => {
    render(
      <OutputView
        description={{
          ...base,
          kind: 'audio',
          format_version: 21,
          role: 'predict',
          output: {
            form: 'segments',
            classes: ['speech', 'music'],
            step: 0.02,
            threshold: 0.5,
            min_seconds: 0.1,
          },
          column_output: false,
        }}
        modelLoaded={false}
      />,
    )
    expect(screen.getByText(/時間の区間/)).toHaveTextContent('番号ごとの名前 0: speech, 1: music')
    expect(
      screen.getByText(
        '確率 0.5 以上の刻みが続く所を区間にし、0.1 秒より短い隙間を埋めてから 0.1 秒より短い区間を除く (モデルの出力の 1 刻みは 0.02 秒)。',
      ),
    ).toBeInTheDocument()
    expect(
      screen.getByText(/結論は件数、見つけた区間の数、クラスごとの秒の合計です/),
    ).toBeInTheDocument()
    expect(screen.queryByText(/結論は件数だけです/)).not.toBeInTheDocument()
  })

  it('音声の推論パッケージは、結論に出力の秒の合計まで出し、結果の画面で聞き比べられると書く', () => {
    render(
      <OutputView
        description={{
          ...base,
          kind: 'audio',
          format_version: 22,
          role: 'predict',
          output: { form: 'audio' },
          column_output: false,
        }}
        modelLoaded={false}
      />,
    )
    expect(screen.getByText('音声')).toBeInTheDocument()
    expect(screen.getByText(/結論は件数と出力の音声の秒の合計です/)).toHaveTextContent(
      '1 件ごとに入力と出力の音声を結果の画面で聞き比べて、wav で書き出せます',
    )
    expect(screen.queryByText(/結論は件数だけです/)).not.toBeInTheDocument()
  })

  it('正解の出どころの注意と重みの警告を必ず出す', () => {
    const { container } = render(
      <OutputNotices
        target={{ kind: 'mask', origin: { type: 'process', name: '今の判定' } }}
        warnings={['backbone の重みが記録と違います']}
      />,
    )
    expect(screen.getByRole('note')).toHaveTextContent('その処理を超えられません')
    expect(screen.getByRole('note')).toHaveTextContent('学習済みの重みの警告: backbone')
    container.remove()
    const { container: empty } = render(<OutputNotices target={null} warnings={[]} />)
    expect(empty).toBeEmptyDOMElement()
  })

  it('配列の形ごとに見せる', () => {
    const preview: ArtifactPreview = {
      row: 0,
      file: '000000.npy',
      form: 'mask',
      shape: [2, 2],
      dtype: 'int64',
      view: 'grid',
      values: [0, 1, 1, 0],
      size: 4,
      norm: 1.41,
      grid: [
        [0, 1],
        [1, 0],
      ],
      labels: [
        { label: 0, count: 2 },
        { label: 1, count: 2 },
      ],
    }
    const { unmount } = render(<ArtifactBody preview={preview} names={['背景', '物']} />)
    expect(screen.getByRole('img', { name: /^領域/ })).toBeInTheDocument()
    expect(screen.getByRole('list', { name: '領域の番号ごとの画素' })).toHaveTextContent(
      '1 (物): 2',
    )
    unmount()
    render(
      <ArtifactBody
        preview={{ ...preview, form: 'vector', shape: [4], view: 'values', grid: undefined }}
        names={[]}
      />,
    )
    expect(screen.getByLabelText('最初の値')).toHaveTextContent('0, 1, 1, 0')
    expect(screen.getByText(/長さ \(L2\)/)).toBeInTheDocument()
  })

  it('点群は回せる 3D の図にし、平面の散布図にも切り替えられ、描いた点の数を言う', () => {
    vi.stubGlobal(
      'ResizeObserver',
      class {
        observe() {}
        disconnect() {}
      },
    )
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(null)
    const preview: ArtifactPreview = {
      row: 0,
      file: '000000.npy',
      form: 'point_cloud',
      shape: [3, 3],
      dtype: 'float32',
      view: 'points',
      values: [],
      size: 9,
      norm: 1,
      points: [
        [0, 0, 0],
        [1, 1, 1],
        [2, 0, 1],
      ],
      total: 3,
    }
    const { rerender } = render(<ArtifactBody preview={preview} names={[]} />)
    expect(screen.getByRole('img', { name: '点群の散布図 (3 点)' })).toHaveAccessibleDescription(
      /ドラッグか矢印キーで回し/,
    )
    expect(screen.queryByLabelText('縦の次元')).toBeNull()
    expect(screen.getByText('3 点を全て描いています。')).toBeInTheDocument()

    fireEvent.click(screen.getByRole('radio', { name: '平面' }))
    expect(screen.getByRole('img', { name: '点群の散布図 (3 点)' })).toBeInTheDocument()
    expect(screen.getByLabelText('縦の次元')).toBeInTheDocument()

    // 平面の散布図は 2,000 点まで, 3D の図は渡された点を全て描く
    const points = Array.from({ length: 5000 }, (_, i) => [i, i % 7, i % 11])
    rerender(
      <ArtifactBody preview={{ ...preview, shape: [90000, 3], points, total: 90000 }} names={[]} />,
    )
    expect(screen.getByText('90,000 点のうち 1,667 点を描いています。')).toBeInTheDocument()
    fireEvent.click(screen.getByRole('radio', { name: '3D' }))
    expect(screen.getByText('90,000 点のうち 5,000 点を描いています。')).toBeInTheDocument()
    expect(screen.queryByText(/全て描いています/)).toBeNull()

    // 高さの無い点群は平面だけ. 描ける点が 1 つも無くても止まらない
    const flat = points.map((point) => point.slice(0, 2))
    rerender(<ArtifactBody preview={{ ...preview, points: flat, total: 5000 }} names={[]} />)
    expect(screen.queryByRole('radiogroup')).toBeNull()
    expect(screen.getByLabelText('縦の次元')).toBeInTheDocument()
    rerender(<ArtifactBody preview={{ ...preview, points: [], total: 3 }} names={[]} />)
    expect(screen.getByText('3 点のうち 0 点を描いています。')).toBeInTheDocument()
  })
})
