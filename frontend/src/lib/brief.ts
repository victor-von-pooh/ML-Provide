import type { Brief, RunVerdict, Verdict } from '../api/types'
import { verdictHead } from './labels'

export type { Brief, Verdict } from '../api/types'

/** 古い API の判定の言葉 (今の判定の言葉はバックエンドの verdict_names.py が持ち, verdictHead で引く) */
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
  const head = verdictHead(brief.verdict)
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

/**
 * 文を「。」ごとに分ける. かぎ括弧 (「」) の中の「。」では分けない (相手の名前などの中にあるため)
 *
 * @param text - 文
 * @returns 「。」で終わる文の並び (最後に「。」の無い残りがあれば, それも 1 つの文にする)
 */
export function splitSentences(text: string): string[] {
  const sentences: string[] = []
  let depth = 0
  let start = 0
  for (let at = 0; at < text.length; at += 1) {
    const char = text[at]
    if (char === '「') depth += 1
    else if (char === '」') depth = Math.max(0, depth - 1)
    else if (char === '。' && depth === 0) {
      sentences.push(text.slice(start, at + 1).trim())
      start = at + 1
    }
  }
  const rest = text.slice(start).trim()
  if (rest) sentences.push(rest)
  return sentences.filter((sentence) => sentence !== '')
}

/**
 * 理由の箇条から, 同じ文の重なりを除く. 次の 2 つを除き, 空になった箇条は外す.
 * 1. 箇条の途中の文が, 別の箇条の頭の文と同じなら, その文から後ろ (同じ事柄の続き) を除く.
 *    その事柄はその別の箇条が言うため
 * 2. 前の箇条か, 箇条の外 (結論のカードなど) に出した文と同じ文
 *
 * @param points - 理由の箇条
 * @param shown - 箇条の外に出した文
 * @returns 重なりを除いた箇条
 */
export function distinctPoints(points: string[], shown: string[] = []): string[] {
  const split = points.map(splitSentences)
  const heads = split.map((sentences) => sentences[0])
  const seen = new Set(shown.flatMap(splitSentences))
  const result: string[] = []
  split.forEach((sentences, index) => {
    // 別の箇条の頭の文と同じ文が途中にあれば, そこで切る
    const cut = sentences.findIndex(
      (sentence, at) => at > 0 && heads.some((head, other) => other !== index && head === sentence),
    )
    const kept = (cut >= 0 ? sentences.slice(0, cut) : sentences).filter(
      (sentence) => !seen.has(sentence),
    )
    kept.forEach((sentence) => seen.add(sentence))
    if (kept.length === 0) return
    // 何も除かなければ, 元の箇条のまま (文の間の空白を変えない)
    result.push(kept.length === sentences.length ? (points[index] ?? '') : kept.join(''))
  })
  return result
}

/**
 * 結論のカードに出す注意の文. 2 文以上あり, 2 文目から後ろが全て理由の箇条にあれば,
 * 頭の 1 文だけにする (同じ説明を結論のカードと理由の欄の両方に出さないため).
 * 箇条に無い文があれば, 削らずに全文を返す
 *
 * @param caution - cautionText の文
 * @param points - 理由の箇条 (重なりを除く前)
 * @returns 頭の 1 文にしたか (short) と, 出す文 (text)
 */
export function shortCaution(
  caution: string | null,
  points: string[],
): { text: string; short: boolean } | null {
  if (!caution) return null
  const [head, ...rest] = splitSentences(caution)
  if (!head || rest.length === 0) return { text: caution, short: false }
  const covered = rest.every((sentence) => points.some((point) => point.includes(sentence)))
  return covered ? { text: head, short: true } : { text: caution, short: false }
}
