import type { ClusterRow, Result } from '../api/types'
import {
  clusterFar,
  clusterHeadings,
  clusterName,
  clusterRepresentatives,
  clusterRowColumns,
  clusterRows,
  representativeValue,
  diffText,
  farMark,
  featureHeading,
  hasGroupPhotos,
  photoPath,
  quantileText,
  scoreText,
  stabilityLines,
  stabilityMethodText,
} from './clusters'

const stability = {
  k: 3,
  method: 'seed',
  repeats: 5,
  ari: 0.97,
  ari_baseline: 0.99,
  ari_diff: -0.02,
  ari_min: 0.95,
  ari_min_baseline: 0.98,
  ari_min_diff: -0.03,
  silhouette: 0.62,
  silhouette_baseline: 0.55,
  silhouette_diff: 0.07,
}

describe('グループ分けの結果と欄', () => {
  it('表の列は行の位置、グループ、距離、状態、理由、元の列の順で、判断の列は出さない', () => {
    expect(
      clusterRowColumns([
        'index',
        'customer',
        'spend',
        'status',
        'reason',
        'group',
        'distance',
        'decision',
      ]),
    ).toEqual(['index', 'group', 'distance', 'status', 'reason', 'customer', 'spend'])
  })

  it('遠さの上限がある推論パッケージの表は距離の次に中心から遠いかの列を並べる', () => {
    expect(
      clusterRowColumns(
        ['index', 'customer', 'status', 'reason', 'group', 'distance', 'far'],
        true,
      ),
    ).toEqual(['index', 'group', 'distance', 'far', 'status', 'reason', 'customer'])
    expect(clusterHeadings(true).far).toBe('中心から遠い')
    expect(farMark(true)).toBe('遠い')
    expect(farMark(false)).toBe('')
    expect(farMark(null)).toBe('')
  })

  it('遠さの上限が無い推論パッケージの結果の far は元の列のまま (見出しも並びも変えない)', () => {
    expect(
      clusterRowColumns(['index', 'far', 'customer', 'status', 'reason', 'group', 'distance']),
    ).toEqual(['index', 'group', 'distance', 'status', 'reason', 'far', 'customer'])
    expect(clusterHeadings(false).far).toBeUndefined()
    expect(clusterHeadings(false).group).toBe('グループ')
    expect(clusterHeadings(false).index).toBe('#')
  })

  it('遠い行の件数はグループ分けの結果の結論から読み、上限が無い推論パッケージの結果は undefined', () => {
    const far = { quantile: 0.99, rows: 1, groups: [{ group: 0, rows: 1, threshold: 0.5 }] }
    const base = { summary: { rows: 1, predicted: 1, skipped: 0, far } } as unknown as Result
    expect(clusterFar({ ...base, output_form: 'cluster' })).toEqual(far)
    expect(clusterFar({ ...base, output_form: 'class' })).toBeUndefined()
    const none = { summary: { rows: 1, predicted: 1, skipped: 0, far: null } } as unknown as Result
    expect(clusterFar({ ...none, output_form: 'cluster' })).toBeUndefined()
    expect(quantileText(0.99)).toBe('99 % 点')
    expect(quantileText(0.995)).toBe('99.5 % 点')
  })

  it('写真の縮小画像は写真をグループに分けた結果だけで、場所は空でない文字の path', () => {
    const grouping = { k: 2, columns: [], learned: [] }
    const photos = { output_form: 'cluster', grouping: { ...grouping, photos: true } }
    expect(hasGroupPhotos(photos as unknown as Result)).toBe(true)
    expect(hasGroupPhotos({ ...photos, output_form: 'class' } as unknown as Result)).toBe(false)
    expect(hasGroupPhotos({ output_form: 'cluster', grouping } as unknown as Result)).toBe(false)
    expect(hasGroupPhotos({ output_form: 'cluster', grouping: null } as unknown as Result)).toBe(
      false,
    )
    expect(photoPath({ path: 'red/a.png', width: 4 })).toBe('red/a.png')
    expect(photoPath({ path: '' })).toBeNull()
    expect(photoPath({ path: 3 })).toBeNull()
    expect(photoPath({ width: 4 })).toBeNull()
  })

  it('列の特徴の見出しは、数の列に「(平均)」、種類の列に「(最も多い値)」を付ける (行の無いグループの null は見ない)', () => {
    const rows = [
      { group: 0, rows: 0, share: 0, stability: 0.9, spend: null, region: null },
      { group: 1, rows: 2, share: 1, stability: 0.9, spend: 10.5, region: 'north (100 %)' },
    ] as ClusterRow[]
    expect(featureHeading('spend', rows)).toBe('spend (平均)')
    expect(featureHeading('region', rows)).toBe('region (最も多い値)')
    expect(featureHeading('missing', rows)).toBe('missing')
  })

  it('グループの要約はグループ分けの結果だけで読む', () => {
    const groups = [{ group: 0, rows: 1, share: 1, stability: null }]
    const base = { summary: { rows: 1, predicted: 1, skipped: 0, groups } } as unknown as Result
    expect(clusterRows({ ...base, output_form: 'cluster' })).toEqual(groups)
    expect(clusterRows({ ...base, output_form: 'class' })).toEqual([])
  })

  it('グループの安定性の 3 つの指標と、値と差と作り直し方の文', () => {
    const lines = stabilityLines(stability)
    expect(lines.map((line) => [line.key, line.model, line.baseline, line.diff])).toEqual([
      ['ari', 0.97, 0.99, -0.02],
      ['ari_min', 0.95, 0.98, -0.03],
      ['silhouette', 0.62, 0.55, 0.07],
    ])
    // 名前と意味の文は ML-Quest の表から引く (ari と ari_min は同じ文で, 違いは名前が言う)
    expect(lines.map((line) => [line.label, line.note])).toEqual([
      [
        '調整ランド指数 (ARI) の平均',
        '作り直したグループとの一致度。1 は同じグループ、0 は偶然と同じ。',
      ],
      [
        '調整ランド指数 (ARI) の最も低い値',
        '作り直したグループとの一致度。1 は同じグループ、0 は偶然と同じ。',
      ],
      ['シルエット係数', 'グループのまとまりの良さ。-1 から 1。'],
    ])
    expect(scoreText(0.62)).toBe('0.620')
    expect(scoreText(null)).toBe('-')
    expect(diffText(0.07)).toBe('+0.070')
    expect(diffText(-0.02)).toBe('-0.020')
    expect(diffText(0.00001)).toBe('±0.000')
    expect(stabilityMethodText(stability)).toBe('種を変えて作り直す、5 回')
    expect(stabilityMethodText({ ...stability, method: 'other' })).toBe('other、5 回')
    expect(clusterName(2)).toBe('グループ 2')
    expect(clusterName('全体')).toBe('全体')
  })

  it('結論のグループの代表の行はグループ分けの結果だけで、結論に無ければ undefined', () => {
    const representatives = [{ group: 0, rows: [{ row: 4, distance: 0.1, values: { a: 1 } }] }]
    const grouped = {
      output_form: 'cluster',
      summary: { rows: 1, predicted: 1, skipped: 0, representatives },
    } as unknown as Result
    expect(clusterRepresentatives(grouped)).toEqual(representatives)
    expect(
      clusterRepresentatives({ ...grouped, summary: { rows: 1, predicted: 1, skipped: 0 } }),
    ).toBeUndefined()
    expect(clusterRepresentatives({ ...grouped, output_form: 'class' })).toBeUndefined()
  })

  it('代表の行の数の列の値は文字でも数に読めれば数にする', () => {
    expect(representativeValue('1045.25', true)).toBe(1045.25)
    expect(representativeValue('001', false)).toBe('001')
    expect(representativeValue('?', true)).toBe('?')
    expect(representativeValue('', true)).toBe('')
    expect(representativeValue(null, true)).toBeNull()
    expect(representativeValue(3, true)).toBe(3)
  })
})
