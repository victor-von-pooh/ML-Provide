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

/** 確認できない理由の箇条の終わり (バックエンドの briefs.py の「…ので、まだ判断できません。」) */
const UNDECIDED_TAIL = 'まだ判断できません。'

/** 理由の文で, 確認できない理由の前に置く接続の語 (バックエンドの「ただし、…ので、まだ判断できません。」) */
const BUT = 'ただし、'

/**
 * 「この結果: 注意」のラベルに添える, なぜ確認できないかの文. 判定が「確認できない」の結果だけ返す
 * (ラベルだけでは何を気にすればよいか分からないため. 「失敗」は画面の先頭の 1 行が理由を出すので返さない).
 * 理由の文の全文は長く, 一覧で 2 行に切ると本当の理由が切れるので, 理由の部分だけを取る.
 * 箇条に「…まだ判断できません。」があればそれを使い, 無ければ理由の文の最後の「ただし、」の後ろ,
 * それも無ければ理由の文から判定の言葉を除いた続きを使う. 頭の「ただし、」は外す
 * (前の文が無いのに接続の語で始まるため)
 *
 * @param brief - この結果の要約 (無ければ null)
 * @returns なぜ確認できないかの文 (「確認できない」でないか, 理由が無ければ null)
 */
export function cautionText(
  brief: Pick<Brief, 'verdict' | 'reason' | 'points'> | null,
): string | null {
  if (brief?.verdict !== 'unknown') return null
  const point = brief.points?.find((item) => item.endsWith(UNDECIDED_TAIL))
  const rest = splitReason(brief)[1]
    .replace(/^[.。]/, '')
    .trim()
  const at = rest.lastIndexOf(BUT)
  const found = (point ?? (at >= 0 ? rest.slice(at) : rest)).trim()
  const text = found.startsWith(BUT) ? found.slice(BUT.length) : found
  return text || null
}
