import type {
  ClusterFar,
  ClusterRepresentatives,
  ClusterRow,
  ClusterStability,
  GroupInfo,
  GroupItemKind,
  Result,
} from '../api/types'
import { clusterColumnNames, metricName, metricNote, stabilityName } from './labels'

/** 群に割り当てるものの呼び方. 公開モデルの特徴で分けた音声, 画像, 文は「件」, 列の表と写真は「行」 */
export function clusterUnit(kind: GroupItemKind | undefined): '件' | '行' {
  return kind ? '件' : '行'
}

/** 群分けの推論パッケージで使えない機能 (出力が行か件ごとの群のため) */
export function clusterUnsupported(unit: '件' | '行'): string {
  return `この推論パッケージは${unit}ごとに最も近いグループを出すので、結論はグループごとの件数と特徴。結論の決め方と意思決定は数や種類を予測する推論パッケージで使うため、ここでは使えない。`
}

/** 群分けの推論パッケージの画面に問題の欄が無い理由 (学習した符号化器のパッケージ) */
export const CLUSTER_NO_PROBLEM =
  '問題の欄はない。グループの数とグループを作る列は推論パッケージを作るときに学習の実験からコピーした。'

/** 学習済みの埋め込みの群分けの推論パッケージの画面に問題の欄が無い理由 */
export const READY_CLUSTER_NO_PROBLEM =
  '問題の欄はない。グループの数とグループの中心は推論パッケージを作るときにテンプレートの成果物からコピーした。'

/** 公開モデルの特徴で分けた推論パッケージの画面に問題の欄が無い理由 */
export const FEATURE_CLUSTER_NO_PROBLEM =
  '問題の欄はない。グループの数とグループの中心は、推論パッケージを作るときに分けた結果からコピーした。'

/** 公開モデルの特徴で分けた件の種類ごとの, 呼び方と, 代表からどんなグループかを知る方法 */
export const ITEM_WORDS: Record<GroupItemKind, { name: string; compare: string }> = {
  audio: { name: '音声', compare: '聞き比べる' },
  image: { name: '画像', compare: '見比べる' },
  text: { name: '文', compare: '読み比べる' },
}

/** 群分けの推論パッケージの, 推論するデータの欄の名前と説明 */
export function groupInput(group: GroupInfo): { label: string; hint: string } {
  const extract = group.extract
  if (extract) {
    const { name } = ITEM_WORDS[extract.kind]
    const given = {
      audio: '音声のファイルか、音声を並べたフォルダ',
      image: '画像のファイルか、画像を並べたフォルダ',
      text: `文の列 ${group.id} がある表のファイルか、文のファイルを並べたフォルダ`,
    }[extract.kind]
    return {
      label: `グループに分ける${name} (${given})`,
      hint: `学習のときと同じ公開モデルの特徴を取り出し、最も近いグループの中心に割り当てる。学習に使った${name}は、推論パッケージに入っている特徴を使うので速い。読めない${name}は理由を付けて飛ばす。`,
    }
  }
  if (group.features === null)
    return {
      label: 'グループに分ける写真 (画像のファイルか、画像を並べたフォルダ)',
      hint: '重みの説明の前処理 (大きさ、切り出し、正規化) をかけ、学習済みのモデルの埋め込みを最も近いグループの中心に割り当てる。読めない画像は理由を付けて飛ばす。',
    }
  return {
    label: `グループに割り当てる行の表 (グループを作る列 ${group.columns.join(', ')} があるファイル)`,
    hint: '行ごとに学習のときと同じ式で列をエンコードし、最も近いグループの中心に割り当てる。数の列を数にできない行は理由を付けて飛ばす。',
  }
}

/** 群の要約の最後の行の名前 (ML-EDA と ML-Inference と同じ) */
export const ALL_ROWS = '全体'

/**
 * 群に割り当てた行の表の見出し. 行の位置 (index) は画面の行の番号なので「#」. 他の列 (グループ,
 * 距離など) の名前は ML-Inference の表を /api/names から読む (CSV の見出しは英字のまま).
 * 中心から遠いかの列 (far) の見出しは, 遠さの上限を持つ推論パッケージ (バージョン 16 と 17) の
 * 結果だけ (バージョン 9 と 10 の結果の far は元の列のため)
 */
export function clusterHeadings(farred: boolean): Record<string, string> {
  const { far, ...columns } = clusterColumnNames()
  return farred && far !== undefined ? { index: '#', ...columns, far } : { index: '#', ...columns }
}

/** 群に割り当てた行の表で, 先に並べる列 (行の位置, 群, 距離, 状態, 理由) */
const CLUSTER_LEAD = ['index', 'group', 'distance', 'status', 'reason']

/**
 * 群に割り当てた行の表の列の並び. 行の位置, 群, 距離, 中心から遠いか (遠さの上限を持つ推論パッケージ
 * だけ), 状態, 理由, 元の列の順.
 * 判断の列 (列の出力でないので割り当てた行は空) は出さない
 */
export function clusterRowColumns(columns: string[], farred = false): string[] {
  const present = new Set(columns)
  // 中心から遠いかの列は遠さの上限を持つ推論パッケージの結果だけ距離の次 (他の結果の far は元の列)
  const lead = farred ? ['index', 'group', 'distance', 'far', 'status', 'reason'] : CLUSTER_LEAD
  const ordered = lead.filter((name) => present.has(name))
  const placed = new Set([...ordered, 'decision'])
  return [...ordered, ...columns.filter((name) => !placed.has(name))]
}

/**
 * 群分けの結果の群の要約 (summary.groups). 群分けの結論では ML-Inference の
 * group_summary の行の並びで, まとめる列ごとの件数 (列の出力の結論) とは形が違う
 */
export function clusterRows(result: Result): ClusterRow[] {
  if (result.output_form !== 'cluster') return []
  return (result.summary?.groups ?? []) as unknown as ClusterRow[]
}

/**
 * 群を作る列の特徴の見出し. 数の列には「(平均)」, 種類の列には「(最も多い値)」を付ける (ML-EDA の群の要約の決まり).
 * 値の型は群の要約の行から見る (行の無い群は null なので, 値のある行で決める)
 */
export function featureHeading(name: string, rows: ClusterRow[]): string {
  const value = rows.map((row) => row[name]).find((item) => item !== null && item !== undefined)
  if (typeof value === 'number') return `${name} (平均)`
  if (typeof value === 'string') return `${name} (最も多い値)`
  return name
}

/** 群ごとの安定性を持つ要約か (公開モデルの特徴で分けた群は持たない) */
export function hasStability(rows: ClusterRow[]): boolean {
  return rows.some((row) => typeof row.stability === 'number')
}

/** 群の名前 (番号は「群 0」, 全体はそのまま) */
export function clusterName(group: number | string): string {
  return typeof group === 'number' ? `グループ ${group}` : String(group)
}

/** 群の安定性の表の 1 行 */
export interface StabilityLine {
  key: 'ari' | 'ari_min' | 'silhouette'
  label: string
  /** 意味の文 (ML-Quest の表の文. 読み込む前は null) */
  note: string | null
  model: number | undefined
  baseline: number | undefined
  diff: number | undefined
}

/**
 * 群の安定性の指標の, モデルの値, 比べる相手の値, 差 (モデル − 比べる相手). 推論パッケージに値の無い指標は
 * 並べない
 */
export function stabilityLines(stability: ClusterStability): StabilityLine[] {
  const lines: StabilityLine[] = [
    {
      key: 'ari',
      label: metricName('ari'),
      note: metricNote('ari'),
      model: stability.ari,
      baseline: stability.ari_baseline,
      diff: stability.ari_diff,
    },
    {
      key: 'ari_min',
      label: metricName('ari_min'),
      note: metricNote('ari_min'),
      model: stability.ari_min,
      baseline: stability.ari_min_baseline,
      diff: stability.ari_min_diff,
    },
    {
      key: 'silhouette',
      label: metricName('silhouette'),
      note: metricNote('silhouette'),
      model: stability.silhouette,
      baseline: stability.silhouette_baseline,
      diff: stability.silhouette_diff,
    },
  ]
  return lines.filter((line) => line.model !== undefined)
}

/** 安定性の値を小数 3 桁で (無い値は –) */
export function scoreText(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '-'
  return value.toFixed(3)
}

/** 差を符号付きの小数 3 桁で (+0.070, -0.020) */
export function diffText(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return '-'
  const text = Math.abs(value).toFixed(3)
  if (Number(text) === 0) return '±0.000'
  return `${value > 0 ? '+' : '-'}${text}`
}

/** 作り直し方と回数の文 (種を変えて作り直す, 5 回) */
export function stabilityMethodText(stability: ClusterStability): string {
  const method = stabilityName(stability.method)
  return `${method}、${stability.repeats} 回`
}

/** 群の代表の行の既定の件数 (ML-Inference の結論の件数と同じ) */
export const DEFAULT_REPRESENTATIVES = 3

/** 群の代表の行の件数の選択肢 (API の上限は 20) */
export const REPRESENTATIVE_COUNTS = [1, 3, 5, 10, 20]

/**
 * 群分けの結論の群の代表の行 (summary.representatives. 既定の 3 件).
 * 結論に無い結果 (代表の行を持つ前に作った結果) は undefined
 */
export function clusterRepresentatives(result: Result): ClusterRepresentatives[] | undefined {
  if (result.output_form !== 'cluster') return undefined
  return result.summary?.representatives
}

/**
 * 代表の行の, 群を作る列の値の見せ方. 数の列 (群の要約が平均の列) の値は, 文字でも数に
 * 読めれば数として見せる (数にできない値を含む列は予測の表で文字の列になるため)
 */
export function representativeValue(value: unknown, numeric: boolean): unknown {
  if (numeric && typeof value === 'string' && value.trim() !== '') {
    const number = Number(value)
    if (Number.isFinite(number)) return number
  }
  return value
}

/** 推論した写真の縮小画像を読める結果か (写真を群に分けた結果だけ) */
export function hasGroupPhotos(result: Result): boolean {
  return result.output_form === 'cluster' && result.grouping?.photos === true
}

/** 代表の行の写真の場所 (値の path). 場所が空でない文字で無ければ null */
export function photoPath(values: Record<string, unknown>): string | null {
  const path = values.path
  return typeof path === 'string' && path !== '' ? path : null
}

/**
 * 群分けの結論の群の中心から遠い行の件数 (summary.far). 遠さの上限を持たない推論パッケージ
 * (バージョン 9 と 10) の結果と群分けでない結果は undefined
 */
export function clusterFar(result: Result): ClusterFar | undefined {
  if (result.output_form !== 'cluster') return undefined
  return result.summary?.far ?? undefined
}

/** 遠さの分位点の文 (0.99 は「99 % 点」. ML-Inference の文と同じ書き方) */
export function quantileText(quantile: number): string {
  return `${Number((quantile * 100).toPrecision(6))} % 点`
}

/** 群に割り当てた行の表の, 中心から遠い列の値の見せ方 (遠い行は「遠い」, 他は空) */
export function farMark(value: unknown): string {
  return value === true ? '遠い' : ''
}

/** 遠さで絞る欄の選択肢 (値は API の far. 空は絞らない) */
export function farFilters(unit: '件' | '行'): { value: '' | 'true' | 'false'; label: string }[] {
  return [
    { value: '', label: '遠さを問わない' },
    { value: 'true', label: `中心から遠い${unit}` },
    { value: 'false', label: `遠くない${unit}` },
  ]
}
