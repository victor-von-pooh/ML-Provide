import type { OutputInfo, ResultSegments } from '../api/types'
import { formatNumber } from './format'

/** 時間の区間の出力の形 (ML-Inference の出力の形 segments) */
export const SEGMENTS_FORM = 'segments'

/** 時間の区間の推論パッケージの結論 (推論パッケージの画面の推論の欄と, 結果の画面の補足) */
export const SEGMENTS_UNSUPPORTED =
  'この推論パッケージは音声の中の時間の区間を出すので、結論は推論した件数、見つけた区間の数、クラスごとの秒の合計だけ。結論の決め方と意思決定は使えない。'

/** 時間の区間の表の見出しの日本語の名前 (CSV の見出しは英字のまま) */
export const SEGMENT_HEADINGS: Record<string, string> = {
  index: '#',
  item: '件',
  start: '始まり (秒)',
  end: '終わり (秒)',
  label: 'ラベル',
  score: '確率',
  status: '状態',
  reason: '理由',
  learned: '学習に使った分け方',
}

/** 時間の区間の表で先に並べる列 (行の位置, 件, 区間の始まり, 終わり, ラベル, 確率, 状態, 理由) */
const SEGMENT_LEAD = ['index', 'item', 'start', 'end', 'label', 'score', 'status', 'reason']

/**
 * 時間の区間の表の列の並び. 行の位置, 件, 始まり, 終わり, ラベル, 確率, 状態, 理由, 残りの列の順.
 * 判断の列 (列の出力でないので推論した行は空) は出さない
 */
export function segmentRowColumns(columns: string[]): string[] {
  const present = new Set(columns)
  const ordered = SEGMENT_LEAD.filter((name) => present.has(name))
  const placed = new Set([...ordered, 'decision'])
  return [...ordered, ...columns.filter((name) => !placed.has(name))]
}

/**
 * 区間の列が空の行の, ラベルの欄に出す文. 推論したのに区間が無い件は「区間なし」, 推論しなかった件は
 * 理由の欄があるので空. 区間のある行は null (値をそのまま出す)
 */
export function emptySegmentText(row: Record<string, unknown>): string | null {
  if (row.label !== null && row.label !== undefined) return null
  return row.status === 'ok' ? '区間なし' : ''
}

/**
 * 時間の区間の表の上の説明. 1 行が 1 つの区間であることと, 区間の無い件の行を書く (区間に戻した
 * 決め方は「クラスごとの区間」のカードに書く)
 */
export const SEGMENTS_TABLE_NOTE =
  '1 つの区間が 1 行で、件ごとに始まりの順に並ぶ。区間が無かった件は、ラベルの列に「区間なし」と出す 1 行で残す。推論しなかった件も 1 行で残し、理由を出す。確率は区間の中の刻みの確率の平均。表の全ての行は CSV で書き出せる。'

/**
 * 区間に戻す決め方の文 (「確率 0.5 以上の刻みが続く所を区間にし、0.1 秒より短い隙間を埋めてから
 * 0.1 秒より短い区間を除く (モデルの出力の 1 刻みは 0.02 秒)」). 結果の画面では済んだ形で書く
 *
 * @param settings - 1 刻みの秒, 区間にする確率の境目, 除く短い区間と隙間の秒
 * @param done - 推論した後の文か (「除いた」と書く)
 */
export function segmentsRuleText(
  settings: Pick<ResultSegments, 'step' | 'threshold' | 'min_seconds'>,
  done = false,
): string {
  const threshold = formatNumber(settings.threshold)
  const step = `(モデルの出力の 1 刻みは ${formatNumber(settings.step)} 秒)`
  if (settings.min_seconds <= 0) {
    return `確率 ${threshold} 以上の刻みが続く所を区間に${done ? 'した' : 'する'} ${step}`
  }
  const shortest = formatNumber(settings.min_seconds)
  return `確率 ${threshold} 以上の刻みが続く所を区間にし、${shortest} 秒より短い隙間を埋めてから ${shortest} 秒より短い区間を${done ? '除いた' : '除く'} ${step}`
}

/**
 * 推論パッケージの出力の欄に添える, 区間に戻す決め方の文. 時間の区間でないか設定が欠けていれば null
 */
export function segmentsOutputText(output: OutputInfo | undefined): string | null {
  if (output?.form !== SEGMENTS_FORM) return null
  const { step, threshold, min_seconds: minSeconds } = output
  if (typeof step !== 'number' || typeof threshold !== 'number' || typeof minSeconds !== 'number')
    return null
  return segmentsRuleText({ step, threshold, min_seconds: minSeconds })
}
