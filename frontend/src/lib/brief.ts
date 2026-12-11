import type { Brief, RunVerdict, Verdict } from '../api/types'

export type { Brief, Verdict } from '../api/types'

/** 当てになるかの判定の言葉 (バックエンドの理由の文の頭と同じ. バッジは言葉にだけ色を付ける) */
export const VERDICT_LABELS: Record<Verdict, string> = {
  reliable: '当てになる',
  unreliable: '当てにならない',
  unknown: '確認できない',
}

/** 古い API の判定の言葉 */
const LEGACY_LABELS: Record<Verdict, string> = {
  reliable: '当てになります',
  unreliable: '当てになりません',
  unknown: '確認できません',
}

/** 結果の画面で何についての判定かを書く見出し (この推論の結果と, 元の実験の学習の評価) */
export const RESULT_HEADING = 'この結果'
export const TRAINING_HEADING = '学習の評価'

/** 先頭の 1 行に出す判定 (どちらの判定か, 赤か黄か) */
export interface WorstVerdict {
  source: 'result' | 'training'
  bad: boolean
}

/**
 * この結果の判定と学習の評価の判定のうち, 悪い方を選ぶ (赤 > 黄 > 緑. 灰は比べない)
 *
 * @param brief - この結果の要約 (無ければ null)
 * @param verdict - 元の実験の判定 (無ければ null)
 * @returns 悪い方 (同じ悪さならこの結果. 黄より良ければ null)
 */
export function worstVerdict(
  brief: Pick<Brief, 'verdict'> | null,
  verdict: Pick<RunVerdict, 'level'> | null,
): WorstVerdict | null {
  if (brief?.verdict === 'unreliable') return { source: 'result', bad: true }
  if (verdict?.level === 'bad') return { source: 'training', bad: true }
  if (verdict?.level === 'unclear') return { source: 'training', bad: false }
  return null
}

/**
 * 理由の文を, 判定の言葉と続きに分ける (理由の文は判定の言葉から始まる)
 *
 * @param brief - 要約
 * @returns 判定の言葉と, 理由の続き
 */
export function splitReason(brief: Pick<Brief, 'verdict' | 'reason'>): [string, string] {
  const head = VERDICT_LABELS[brief.verdict]
  // 古い API の理由は「です・ます」の言葉で始まる
  const found = [head, LEGACY_LABELS[brief.verdict]].find((label) => brief.reason.startsWith(label))
  const rest = found ? brief.reason.slice(found.length) : ` ${brief.reason}`
  return [head, rest]
}

/**
 * 「この結果: 注意」のラベルに添える, 何に注意するかの文. 判定が「確認できない」の結果だけ, 理由の文から
 * 判定の言葉を除いた続きを返す (ラベルだけでは何を気にすればよいか分からないため. 「失敗」は
 * 画面の先頭の 1 行が理由を出すので返さない)
 *
 * @param brief - この結果の要約 (無ければ null)
 * @returns 注意の中身の文 (「確認できない」でないか, 続きが無ければ null)
 */
export function cautionText(brief: Pick<Brief, 'verdict' | 'reason'> | null): string | null {
  if (brief?.verdict !== 'unknown') return null
  const rest = splitReason(brief)[1]
    .replace(/^[.。]/, '')
    .trim()
  return rest || null
}
