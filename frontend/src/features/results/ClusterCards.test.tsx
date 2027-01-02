import { fireEvent, render, screen, within } from '@testing-library/react'

import type { ClusterRepresentatives } from '../../api/types'
import {
  ClusterRepresentativesTable,
  ClusterStabilityView,
  ClusterSummaryTable,
  ComparedSetsView,
} from './ClusterCards'

// 学習済みの埋め込みの群分けの推論パッケージ (バージョン 10) の代表の行 (値は写真の場所と幅と高さ)
const groups = [
  {
    group: 0,
    rows: [
      { row: 1, distance: 0.1, values: { path: 'red/a.png', width: 40, height: 30 } },
      { row: 0, distance: 0.2, values: { path: 'red/b.png', width: 32, height: 24 } },
    ],
  },
  { group: 1, rows: [] },
]
const summary = [
  { group: 0, rows: 2, share: 1, stability: 0.9, width: 36, height: 27 },
  { group: 1, rows: 0, share: 0, stability: 0.8, width: null, height: null },
  { group: '全体', rows: 2, share: 1, stability: null, width: 36, height: 27 },
]

describe('グループの代表の行の表', () => {
  it('グループを作る列に無い写真の場所を、グループを作る列の前に出す', () => {
    render(
      <ClusterRepresentativesTable
        groups={groups}
        columns={['width', 'height']}
        summary={summary}
        caption="代表の行"
      />,
    )
    const table = screen.getByRole('table', { name: '代表の行' })
    const headings = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent)
    expect(headings).toEqual(['グループ', '順位', '#', '距離', 'path', 'width', 'height'])
    const rows = within(table).getAllByRole('row')
    expect(rows[1]).toHaveTextContent('red/a.png')
    // 行の無い群の 1 行は写真の場所の列の分も横に伸ばす
    expect(within(rows[3]!).getByText('割り当てた行はない。')).toHaveAttribute('colspan', '6')
  })

  it('名前が数字の列があっても、グループを作る列は要約の表と同じ順に出す', () => {
    render(
      <ClusterRepresentativesTable
        groups={[
          { group: 0, rows: [{ row: 0, distance: 0.1, values: { area: 3, 2019: 1, 2020: 2 } }] },
        ]}
        columns={['area', '2019', '2020']}
        summary={[{ group: 0, rows: 1, share: 1, stability: null, area: 3, 2019: 1, 2020: 2 }]}
        caption="代表の行"
      />,
    )
    const headings = screen.getAllByRole('columnheader').map((cell) => cell.textContent)
    expect(headings.slice(4)).toEqual(['area', '2019', '2020'])
  })

  it('写真をグループに分けた結果はグループの列の次に代表の写真の縮小画像を出し、読めない写真は文で出す', () => {
    render(
      <ClusterRepresentativesTable
        groups={groups}
        columns={['width', 'height']}
        summary={summary}
        photoUrl={(path) => `/photo?path=${path}`}
        caption="代表の行"
      />,
    )
    const table = screen.getByRole('table', { name: '代表の行' })
    const headings = within(table)
      .getAllByRole('columnheader')
      .map((cell) => cell.textContent)
    expect(headings).toEqual(['グループ', '写真', '順位', '#', '距離', 'path', 'width', 'height'])
    const image = screen.getByRole('img', { name: 'グループ 0 の 1 番目の代表の写真 red/a.png' })
    expect(image).toHaveAttribute('src', '/photo?path=red/a.png')
    expect(image).toHaveAttribute('loading', 'lazy')
    expect(screen.getAllByRole('img')).toHaveLength(2)
    // 読めない写真は画像の代わりに「読めません」
    fireEvent.error(image)
    expect(
      screen.getByRole('img', { name: 'グループ 0 の 1 番目の代表の写真 red/a.png (読めない)' }),
    ).toHaveTextContent('読めない')
    // 行の無い群の 1 行は写真の列の分も横に伸ばす
    const rows = within(table).getAllByRole('row')
    expect(within(rows[3]!).getByText('割り当てた行はない。')).toHaveAttribute('colspan', '7')
  })
})

// 機械の録音を公開モデルの特徴で分けた結果の代表 (値は録音の場所と件ごとの情報. 群ごとの安定性は無い)
const sounds: ClusterRepresentatives[] = [
  {
    group: 0,
    rows: [
      {
        row: 4,
        distance: 0.1,
        values: { path: 'pump/a.wav', machine: 'ポンプ 1', year: 2012, hours: 12345 },
      },
      {
        row: 2,
        distance: 0.2,
        values: { path: 'pump/b.wav', machine: 'ポンプ 2', year: 2014, hours: 2021 },
      },
    ],
  },
  { group: 1, rows: [] },
]
const soundSummary = [
  { group: 0, rows: 3, share: 1, year: 2013, hours: 7174 },
  { group: 1, rows: 0, share: 0, year: null, hours: null },
  { group: '全体', rows: 3, share: 1, year: 2013.3333, hours: 7174 },
]

/** 表の見出しの文 */
const headingsOf = (table: HTMLElement) =>
  within(table)
    .getAllByRole('columnheader')
    .map((cell) => cell.textContent)

describe('公開モデルの特徴で分けた結果の代表の表', () => {
  it('音声は行ごとに再生の欄を出し、1 つを鳴らすとほかを止める', () => {
    render(
      <ClusterRepresentativesTable
        groups={sounds}
        columns={['year', 'hours']}
        summary={soundSummary}
        soundUrl={(row) => `/sound/${row}`}
        kind="audio"
        caption="代表の音声"
      />,
    )
    const table = screen.getByRole('table', { name: '代表の音声' })
    expect(headingsOf(table)).toEqual([
      'グループ',
      '音声',
      '順位',
      '#',
      '距離',
      'path',
      'machine',
      'year',
      'hours',
    ])
    const first = screen.getByLabelText('グループ 0 の 1 番目の代表の音声 pump/a.wav')
    const second = screen.getByLabelText('グループ 0 の 2 番目の代表の音声 pump/b.wav')
    expect(first).toHaveAttribute('src', '/sound/4')
    // 行の数だけ並ぶので, 押すまで音声を読まない
    expect(first).toHaveAttribute('preload', 'none')
    expect(second).toHaveAttribute('src', '/sound/2')
    // 年は桁を区切らず, 同じ大きさのほかの数は区切る
    const rows = within(table).getAllByRole('row')
    expect(rows[1]).toHaveTextContent(/2012\s*12,345$/)
    expect(rows[2]).toHaveTextContent(/2014\s*2,021$/)
    expect(within(rows[3]!).getByText('割り当てた音声はない。')).toHaveAttribute('colspan', '8')

    const stops = [first, second].map((audio) =>
      vi.spyOn(audio as HTMLAudioElement, 'pause').mockImplementation(() => {}),
    )
    fireEvent.play(second)
    expect(stops[0]).toHaveBeenCalledTimes(1)
    expect(stops[1]).not.toHaveBeenCalled()
  })

  it('鳴らせない音声は理由を出す', () => {
    render(
      <ClusterRepresentativesTable
        groups={sounds}
        columns={[]}
        summary={soundSummary}
        soundUrl={(row) => `/sound/${row}`}
        kind="audio"
        caption="代表の音声"
      />,
    )
    fireEvent.error(screen.getByLabelText('グループ 0 の 1 番目の代表の音声 pump/a.wav'))
    expect(screen.getAllByRole('status')).toHaveLength(1)
  })

  it('画像は縮小画像を画像の見出しで出す', () => {
    render(
      <ClusterRepresentativesTable
        groups={groups}
        columns={[]}
        summary={summary}
        photoUrl={(path) => `/photo?path=${path}`}
        kind="image"
        caption="代表の画像"
      />,
    )
    expect(headingsOf(screen.getByRole('table', { name: '代表の画像' }))[1]).toBe('画像')
    expect(
      screen.getByRole('img', { name: 'グループ 0 の 1 番目の代表の画像 red/a.png' }),
    ).toHaveAttribute('src', '/photo?path=red/a.png')
  })

  it('文の列は省かず、改行も残して全て読める', () => {
    const body = `1 行目の文。\n${'長い文。'.repeat(80)}`
    render(
      <ClusterRepresentativesTable
        groups={[{ group: 0, rows: [{ row: 0, distance: 0.1, values: { body, memo: 'メモ' } }] }]}
        columns={[]}
        summary={[]}
        kind="text"
        textColumn="body"
        caption="代表の文"
      />,
    )
    const cell = screen.getByText(/^1 行目の文。/)
    expect(cell.textContent).toBe(body)
    expect(cell).toHaveClass('whitespace-pre-wrap')
    expect(cell.closest('td')).not.toHaveClass('truncate')
    expect(screen.queryByRole('columnheader', { name: '文' })).not.toBeInTheDocument()
  })
})

describe('公開モデルの特徴で分けたグループの要約と安定性', () => {
  it('グループごとの安定性が無い要約は安定性の列を出さず、年の平均を桁区切り無しで出す', () => {
    render(<ClusterSummaryTable rows={soundSummary} columns={['year', 'hours']} caption="要約" />)
    const table = screen.getByRole('table', { name: '要約' })
    expect(headingsOf(table)).toEqual(['グループ', '件数', '割合', 'year (平均)', 'hours (平均)'])
    const rows = within(table).getAllByRole('row')
    expect(rows[1]).toHaveTextContent(/2013\s*7,174$/)
    expect(rows[3]).toHaveTextContent(/2013\.3\s*7,174$/)
  })

  it.each([
    [true, 'なる'],
    [false, '変わることがある'],
  ])('比べる相手が無い安定性は値だけを出し、分け直したときを言う (%s)', (stable, told) => {
    render(
      <ClusterStabilityView
        stability={{ k: 3, method: 'sample', repeats: 5, ari: 0.91, silhouette: 0.4, stable }}
      />,
    )
    const table = screen.getByRole('table', { name: '学習のグループの安定性' })
    expect(headingsOf(table)).toEqual(['指標', '値'])
    const rows = within(table).getAllByRole('row')
    expect(rows).toHaveLength(4)
    expect(rows[1]).toHaveTextContent('0.910')
    expect(rows[3]).toHaveTextContent(`分け直しても同じ分け方になるか${told}`)
    expect(within(table).queryByText(/最も低い値/)).not.toBeInTheDocument()
    expect(within(table).queryByText(/^[-–]$/)).not.toBeInTheDocument()
    const note = screen.getByText(/学習のときに/)
    expect(note).not.toHaveTextContent('比べる相手')
    expect(note).not.toHaveTextContent('。。')
  })

  it.each([
    [true, '離れている'],
    [false, '離れているとは言えない'],
    [null, '件数が少ないので決められない'],
  ])('挙げた 2 組を比べた値を出す (%s)', (apart, told) => {
    render(
      <ComparedSetsView
        compared={{
          first: 'ポンプ',
          second: 'ファン',
          column: 'machine',
          same: 0.88,
          chance: 0.5,
          apart,
        }}
      />,
    )
    expect(screen.getByText('machine が「ポンプ」の件と「ファン」の件')).toBeInTheDocument()
    expect(screen.getByText('88% (組を混ぜたときは 50%)')).toBeInTheDocument()
    expect(screen.getByText(told)).toBeInTheDocument()
  })
})
