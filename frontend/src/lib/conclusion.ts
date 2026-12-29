import type { VerdictLevel } from '../components/common'
import type {
  ActionCounts,
  Brief,
  Decision,
  DecisionResult,
  BriefLevel,
  RunVerdict,
} from '../api/types'
import { formatMetric, formatNumber } from './format'
import { decisionFieldName, evaluationColumnName } from './labels'
import { splitReason } from './brief'
import { candidatesText, limitText } from './price'

/**
 * 結論の 1 文に使う, 問題の設定の言葉 (何をするか `action` と, 何を数えるか `unit`).
 * 両方があれば「12 人のうち 7 人に連絡する。」にし, 無ければ「12 件のうち 7 件を選ぶ。」
 * (振り分ける型は「回す」) にする
 */
export interface ConclusionTerms {
  /** 何をするか (助詞から書く. 例: に連絡する, を発注する) */
  action?: string | null
  /** 何を数えるか (例: 人) */
  unit?: string | null
  /** 助詞を除いた行動の言い方 (例: 連絡する. 表の行動の列に使う) */
  verb?: string | null
  /** 行動しない言い方 (verb の否定. 例: 連絡しない. 確実に作れなければ無い) */
  negative?: string | null
  /** 損得の値の単位 (例: 分, 円. 答えていなければ無い) */
  loss_unit?: string | null
}

/**
 * 行動の言い方の頭に書く助詞 (ML-Quest の TERMS_PARTICLES と同じ組. 両方のテストが
 * conclusion-cases.json の particles と同じかを確認する)
 */
export const TERMS_PARTICLES = 'にをへでとの'

/** 行動の言い方の頭の助詞 (1 文字の助詞に動詞が続くもの) */
const PARTICLE = new RegExp(`^[${TERMS_PARTICLES}].`)

/** 助詞だけの行動の言い方 */
const PARTICLE_ONLY = new RegExp(`^[${TERMS_PARTICLES}]$`)

/**
 * この結果の判定の色ごとの良し悪し (共通の部品の VerdictBadge の level). 黄と灰を分ける.
 * ラベルの文字はバックエンドの verdict_names.py が持ち, verdictName で引く
 */
export const VERDICT_LEVELS: Record<BriefLevel, VerdictLevel> = {
  good: 'good',
  unclear: 'caution',
  bad: 'bad',
  unknown: 'unknown',
}

/**
 * 元の学習の評価の判定ごとの良し悪し (判定できない評価は, この結果の判定に使わない).
 * バッジの「:」の後の語は ML-Quest の表を /api/names から読み, levelBadge で引く
 */
export const TRAINING_LEVELS: Record<RunVerdict['level'], VerdictLevel> = {
  good: 'good',
  unclear: 'caution',
  bad: 'bad',
  unknown: 'unknown',
}

/**
 * 推論した全体の集計の箇条の頭 (backend の briefs.py の total_head と同じ). 答えが出なかった行が
 * あれば「答えが出た」で始める (補足の「推論した 21 日 … 答えが出たのは 20 日」と数を合わせるため).
 * 意思決定の無い量の結果は, 答えが出なかった行があると頭を付けず「15 件の答えが出た (平均 12.5)。」
 * とする (前提を変えて試せないので, 数え直さない). 文字は backend の test_latest.py で確認する
 */
const TOTAL_HEADS = ['推論した全体では、', '答えが出た '] as const

/**
 * 理由の先頭の箇条が推論した全体の集計なら, その頭を返す
 *
 * @param point - 理由の先頭の箇条
 * @returns 集計の頭 (集計の箇条でなければ null)
 */
export function totalHead(point: string | undefined): string | null {
  return TOTAL_HEADS.find((head) => point?.startsWith(head)) ?? null
}

/**
 * 前提を変えて試している間の理由の箇条. 推論した全体の集計の箇条を, 試した決め方で数え直した文に替える
 * (結論の頭は試した決め方での最新の答えになるので, 集計だけ前の決め方のままだと食い違うため)
 *
 * @param points - 理由の箇条 (reasonPoints)
 * @param total - 試した決め方で数え直した集計の文 (試していなければ null)
 * @returns 集計の箇条を替えた箇条
 */
export function triedPoints(points: string[], total: string | null): string[] {
  const head = totalHead(points[0])
  if (total === null || head === null) return points
  return [`${head}${total}`, ...points.slice(1)]
}

/**
 * 前提を変えて試している間に, 理由の箇条の上に添える文. 結論のカードの判定の印 (「この結果: 注意」
 * など) と箇条はバックエンドが動かす前の前提で数えたもので, 試した前提では数え直さない (判定に使う
 * 損は前提ごとに物差しが替わり, 前提どうしで比べられないため). 結論と「前提を変えて試す」の数と
 * 食い違って見えないよう, どの前提の数かを言う. 画面に「判定」という見出しは無いので, 印は画面に
 * 出ている文字で指す
 *
 * @param tried - 前提を変えて試しているか
 * @param replacedFirst - 先頭の箇条 (推論した全体の集計) を試した決め方で数え直したか
 * @param sheet - 書き出す 1 枚に添える文か (1 枚には「前提を変えて試す」のカードが無い)
 * @param badge - 結論のカードの判定の印の文字 (例: この結果: 注意. 印が無ければ null)
 * @param first - 先頭の箇条 (集計の頭が「推論した全体では」か「答えが出た」かを見る)
 * @returns 添える文 (試していなければ null)
 */
export function triedReasonsNote(
  tried: boolean,
  replacedFirst: boolean,
  sheet = false,
  badge: string | null = null,
  first?: string,
): string | null {
  if (!tried) return null
  const head = (totalHead(first) ?? TOTAL_HEADS[0]).replace(/[、 ]$/, '')
  if (sheet)
    return `${replacedFirst ? `根拠のうち「${head}」以外の箇条` : '根拠'}は、動かす前の前提で数えたもの。`
  // 印が無ければ箇条だけを言う
  const mark = badge ? `結論の「${badge}」の印` : null
  const which = replacedFirst
    ? `${mark ? `${mark}と、` : ''}「${head}」以外の箇条`
    : mark
      ? `${mark}と下の箇条`
      : '下の箇条'
  return `${which}は、動かす前の前提で数えたもの。試した前提で数え直した数は、結論と「前提を変えて試す」に出ている。`
}

/**
 * 理由の箇条 (バックエンドの points. 無い前の API では理由の文の続きを 1 つの箇条にする)
 *
 * @param brief - この結果の要約
 * @returns 箇条 (バックエンドが数の上限と必ず残す箇条を決めるので, ここでは切らない)
 */
export function reasonPoints(brief: Brief): string[] {
  if (brief.points && brief.points.length > 0) return [...brief.points]
  const rest = splitReason(brief)[1]
    .replace(/^[.。]/, '')
    .trim()
  return rest ? [rest] : []
}

/** まとめの数を取り出す (数でなければ null) */
function numberOf(summary: Record<string, unknown>, key: string): number | null {
  const value = summary[key]
  return typeof value === 'number' && Number.isFinite(value) ? value : null
}

/** 意思決定の行の数と行動する行の数 (どちらかが数でなければ null) */
function countsOf(decided: DecisionResult | null | undefined): [number, number] | null {
  if (!decided) return null
  const rows = numberOf(decided.summary, 'rows')
  const acting = numberOf(decided.summary, 'acting')
  return rows === null || acting === null ? null : [rows, acting]
}

/**
 * 結論の大きな 1 文
 *
 * 意思決定があれば「n 件のうち m 件を選ぶ。」(量を決める意思決定は「n 件のうち m 件に量を足す。」,
 * 振り分ける意思決定は ML-Inference の文と同じく「n 件のうち m 件を回す。」.
 * 数える単位は問題の言葉の数え方で, 無ければ件 (バックエンドの briefs.rows_unit と同じ).
 * 行動の言い方が無くても, 数え方があればそれで数える (「19 日のうち 1 日を回す。」).
 * 問題の言葉があれば「n 人のうち m 人に連絡する。」. 行動の言い方が助詞 (に, を, へ, で, と) から
 * 始まらなければ「に」を補う).
 * 無ければ要約の常体の 1 文 (無い前の API では決めたことの文の本文). どちらも無ければ null
 *
 * @param decided - 意思決定の結果
 * @param brief - この結果の要約
 * @param terms - 問題の設定の言葉
 * @returns 結論の 1 文
 */
export function conclusionSentence(
  decided: DecisionResult | null | undefined,
  brief: Brief | null,
  terms?: ConclusionTerms | null,
): string | null {
  const counts = countsOf(decided)
  if (counts) {
    const rows = counts[0].toLocaleString()
    const acting = counts[1].toLocaleString()
    // 助詞だけの答えは、答えが無いのと同じ
    const action = writtenAction(terms)
    const unit = terms?.unit?.trim()
    if (action && unit) {
      const phrase = PARTICLE.test(action) ? action : `に${action}`
      return `${rows} ${unit}のうち ${acting} ${unit}${phrase}。`
    }
    const counted = unit || '件'
    // 量を決める意思決定は, 量を足す行の数
    if (decided?.decision.type === 'quantity')
      return `${rows} ${counted}のうち ${acting} ${counted}に量を足す。`
    // 振り分ける意思決定は, 意思決定の欄の文と同じ動詞
    if (decided?.decision.type === 'triage')
      return `${rows} ${counted}のうち ${acting} ${counted}を回す。`
    return `${rows} ${counted}のうち ${acting} ${counted}を選ぶ。`
  }
  if (brief?.headline) return brief.headline
  if (brief?.decided) return splitDecided(brief.decided)[0]
  return null
}

/**
 * 結論の近くに出す, 問題の言葉に答えると結論がどう変わるかの案内. 問題の設定で答えていない
 * 任意の問いだけを挙げる. 行動の言い方と数え方は, 対象を選ぶ, 振り分ける, 量を決める意思決定で
 * 結論の 1 文に使う. 損得の値の単位は, 合わせた費用か見込みの損を書く意思決定 (対象を選ぶ,
 * 振り分ける) だけで使う
 *
 * @param decided - 意思決定の結果 (試しているときは試した決め方)
 * @param terms - 問題の設定の言葉
 * @param tried - 前提を変えて試した結論か (振り分ける意思決定は, 試すと見込みの損を書かない)
 * @returns 案内の文 (答えが全てあるか, 言葉を使わない結論なら null)
 */
export function termsHint(
  decided: DecisionResult | null | undefined,
  terms: ConclusionTerms | null | undefined,
  tried = false,
): string | null {
  const type = decided?.decision.type
  if (!decided || !countsOf(decided)) return null
  if (type !== 'select' && type !== 'triage' && type !== 'quantity') return null
  const missing: string[] = []
  if (!writtenAction(terms)) missing.push('行動の言い方')
  if (!terms?.unit?.trim()) missing.push('数え方')
  const lossKey =
    type === 'select' ? 'amount' : type === 'triage' && !tried ? 'expected_cost' : null
  const loss =
    lossKey !== null && numberOf(decided.summary, lossKey) !== null && !terms?.loss_unit?.trim()
  if (loss) missing.push('損得の値の単位')
  if (missing.length === 0) return null
  const what =
    missing.length === 1
      ? missing[0]
      : `${missing.slice(0, -1).join('、')}と${missing[missing.length - 1]}`
  // 行動の言い方と数え方は, 両方そろって初めて結論の 1 文に使う
  const words = missing.some((name) => name !== '損得の値の単位')
  const shows = words
    ? `結論に何をするか${loss ? 'と単位' : ''}が出ます`
    : '結論の数に単位が付きます'
  return `問題の設定で${what}に答えると、${shows}。`
}

/** 問題の言葉の行動の言い方 (助詞だけの答えは無いのと同じ) */
export function writtenAction(terms?: ConclusionTerms | null): string | undefined {
  const written = terms?.action?.trim()
  return written && !PARTICLE_ONLY.test(written) ? written : undefined
}

/**
 * 正解の列と比べた行動の数の文に使う, 行動の言い方と数え方
 * (結論の大きな 1 文と同じ条件で問題の言葉を使う. 無ければ「選ぶ」か「回す」と「件」)
 *
 * @param type - 意思決定の型
 * @param terms - 問題の設定の言葉
 * @returns 助詞を除いた行動の言い方と数え方
 */
export function countWords(
  type: string | undefined,
  terms?: ConclusionTerms | null,
): [string, string] {
  const action = writtenAction(terms)
  const unit = terms?.unit?.trim()
  if (action && unit) {
    const verb = terms?.verb?.trim() || (PARTICLE.test(action) ? action.slice(1) : action)
    return [verb, unit]
  }
  return [type === 'triage' ? '回す' : '選ぶ', '件']
}

/**
 * 正解のクラスの文字 (backend の checks.py の label_text と同じく, 1 と 1.0 と "1.0" を「1」にそろえる.
 * 真偽の値は backend の str(True) と同じく「True」「False」にする)
 *
 * @param value - 陽性のクラス
 * @returns 文字
 */
export function labelText(value: unknown): string {
  if (typeof value === 'boolean') return value ? 'True' : 'False'
  if (typeof value === 'number' && Number.isInteger(value)) return String(Math.trunc(value))
  if (typeof value === 'string' && /^-?[0-9]+\.0+$/.test(value.trim()))
    return String(Number.parseInt(value.trim(), 10))
  return String(value)
}

/** 効果を確率の差で渡した選ぶ型か (正解が陽性かだけでは行動すべきかが決まらないので数えない) */
function upliftSelect(decided: DecisionResult | null | undefined): boolean {
  return decided?.decision.type === 'select' && decided.decision.effect_kind === 'uplift'
}

/**
 * 正解の列と比べた行動の数 (当たり, 見逃し, 空振り) の文
 *
 * 「正解と比べた 150 件のうち、「関係する」が正解なのは 38 件。そのうち 28 件は回す。残りの 10 件は
 * 見逃す。回す 30 件の内訳は、当たりが 28 件、空振りが 2 件。」. 数は正解と比べた行だけで言い切る.
 * 推論した全体の行数と違えば, 先頭を「全 160 件のうち、正解と比べたのは 150 件。その 150 件のうち、」
 * にする. 要約の answer_check (backend の briefs.py の action_count_text) と同じ文にする
 *
 * @param decided - 意思決定の結果 (型, 陽性のクラス, 全体の行数)
 * @param actions - 正解の列と比べた行動の数
 * @param terms - 問題の設定の言葉
 * @returns 文 (対象を選ぶか振り分ける意思決定でないか, 効果を確率の差で渡した選ぶ型か, 数が無ければ null)
 */
export function actionCountText(
  decided: DecisionResult | null | undefined,
  actions: ActionCounts | null | undefined,
  terms?: ConclusionTerms | null,
): string | null {
  const type = decided?.decision.type
  const positive = decided?.decision.positive
  if (!actions || (type !== 'select' && type !== 'triage') || upliftSelect(decided)) return null
  if (positive === null || positive === undefined || positive === '') return null
  const values = [
    actions.rows,
    actions.positives,
    actions.caught,
    actions.missed,
    actions.false_alarms,
  ]
  if (!values.every((value) => typeof value === 'number' && Number.isFinite(value))) return null
  const [verb, unit] = countWords(type, terms)
  // 問題の言葉の数え方があれば「正解が「1」の本は無い」(無ければ「行」)
  const [baseVerb, baseUnit] = countWords(type, null)
  const things = verb !== baseVerb || unit !== baseUnit ? unit : '行'
  const label = labelText(positive)
  const total = decided ? numberOf(decided.summary, 'rows') : null
  const compared = `正解と比べた ${actions.rows.toLocaleString()} ${unit}`
  const rows = `${actions.rows.toLocaleString()} ${unit}`
  // 全体の行数と違えば「全 160 件のうち、正解と比べたのは 150 件。その 150 件のうち、」
  const head =
    total !== null && total !== actions.rows
      ? `全 ${total.toLocaleString()} ${unit}のうち、正解と比べたのは ${rows}。その ${rows}のうち、`
      : `${compared}のうち、`
  const first =
    actions.positives > 0
      ? `${head}「${label}」が正解なのは ${actions.positives.toLocaleString()} ${unit}。${splitText(actions, verb, unit)}`
      : `${head}「${label}」が正解の${things}は無い。`
  const acting = actions.caught + actions.false_alarms
  const second =
    acting === 0
      ? ''
      : actions.false_alarms === 0
        ? `${verb} ${acting.toLocaleString()} ${unit}に空振りは無い。`
        : `${verb} ${acting.toLocaleString()} ${unit}の内訳は、当たりが ${actions.caught.toLocaleString()} ${unit}、空振りが ${actions.false_alarms.toLocaleString()} ${unit}。`
  return first + second
}

/**
 * 正解が陽性の行を, 行動する数と見逃す数に分ける文. どちらかが 0 なら「40 人とも連絡する。」
 * (1 つなら「その 1 件は回す。」) と言い, 「残りの 0 件は見逃す。」のような文を作らない
 */
function splitText(actions: ActionCounts, verb: string, unit: string): string {
  const all =
    actions.positives === 1
      ? `その 1 ${unit}は`
      : `${actions.positives.toLocaleString()} ${unit}とも`
  if (actions.missed === 0) return `${all}${verb}。`
  if (actions.caught === 0) return `${all}見逃す。`
  return `そのうち ${actions.caught.toLocaleString()} ${unit}は${verb}。残りの ${actions.missed.toLocaleString()} ${unit}は見逃す。`
}

/** 文を「。」で閉じる (閉じていればそのまま) */
function closed(text: string): string {
  return /[。.！？!?]$/.test(text) ? text : `${text}。`
}

/** 理由のカードの先頭に並べる, 問題の設定の基準と比べる相手 */
export interface CriteriaInput {
  /** 成功の基準 (問題の設定の `verification.success`) */
  success?: string | null
  /** 比べる相手 (問題の設定の `ml.parts.0.baseline`) */
  baseline?: string | null
  /** 意思決定の結果 (試している間は試した決め方) */
  decided?: DecisionResult | null
  /** 正解の列と比べた行動の数 (試している間は試した決め方で数え直したもの) */
  actions?: ActionCounts | null
  /** 正解の列と比べた確認 (この画面が比べる相手) */
  check?: {
    metric: string
    baseline_label: string | null
    acting?: boolean | null
    baseline_name?: string | null
  } | null
  /** 答え合わせの損 (損が数の振り分けだけ. 判定は損で決めるので, 比べる相手も損で言う) */
  loss?: { always: number; never: number } | null
  /** 問題の設定の言葉 */
  terms?: ConclusionTerms | null
}

/**
 * 理由のカードの先頭の文. 問題の設定で書いた成功の基準と比べる相手をそのまま出し,
 * この画面で確認できることと, できないことを並べる. 基準を満たすかは判定しない
 * (書いた文をアプリは読めず, 使うかはユーザーが決めるため)
 *
 * @param input - 基準, 比べる相手, 意思決定, 行動の数, 確認, 問題の言葉
 * @returns 文の並び (基準も比べる相手も無ければ空)
 */
export function criteriaLines(input: CriteriaInput): string[] {
  const success = input.success?.trim()
  const baseline = input.baseline?.trim()
  if (!success && !baseline) return []
  const lines: string[] = []
  if (success) lines.push(closed(`成功の基準 (問題の設定): ${success}`))
  if (baseline) lines.push(closed(`比べる相手 (問題の設定): ${baseline}`))
  const counts = countsOf(input.decided)
  const type = input.decided?.decision.type
  if (counts && (type === 'select' || type === 'triage')) {
    const [verb, unit] = countWords(type, input.terms)
    // 正解と比べた数があれば, その行だけで数えた数にそろえる (全体の件数と混ぜない)
    const actions = upliftSelect(input.decided) ? null : input.actions
    if (actions) {
      const acting = actions.caught + actions.false_alarms
      // 行動する数は当たりと空振りの和なので, 内訳を添えて結論の数の文の数と並べられるようにする
      const acted =
        acting === 0
          ? `${verb}のは 0 ${unit}。`
          : `${verb} ${acting.toLocaleString()} ${unit}の内訳は、当たりが ${actions.caught.toLocaleString()} ${unit}、空振りが ${actions.false_alarms.toLocaleString()} ${unit}。`
      // 見逃しは何の中の数かを括弧で言う (行動の言い方は問題の言葉のまま使い, 活用させない)
      const positive = input.decided?.decision.positive
      const missName = evaluationColumnName('outcomes', 'miss')
      const missed =
        positive === null || positive === undefined || positive === ''
          ? missName
          : `${missName} (「${labelText(positive)}」が正解なのに、${verb}方に入らなかった${unit}) `
      lines.push(
        `この画面で確認できること (正解と比べた ${actions.rows.toLocaleString()} ${unit}): ${acted}${missed}は ${actions.missed.toLocaleString()} ${unit}。`,
      )
    } else
      lines.push(`この画面で確認できること: ${verb}のは ${counts[1].toLocaleString()} ${unit}。`)
  }
  // 学習・評価と同じ相手の名前を持つ確認は, 何と比べたかと 5 の節の相手と比べていないことを
  // 理由の箇条 (brief.points) が言うので, ここでは重ねない (スマホも同じ箇条を出すため)
  if (baseline && !input.check?.baseline_name) {
    const check = input.check
    // 答え合わせを行動で数えた結果は, いつも行動するかしないかと比べる (言葉はバックエンドの
    // briefs.action_words と同じく, 行動と否定の両方があるときだけ問題の言葉). 損が数なら判定は
    // 損で決めるので, 損の小さい方 (同じなら行動する方. briefs.ahead_brief と同じ) と比べる
    const acting = typeof check?.acting === 'boolean' ? check.acting : null
    const verb = input.terms?.verb?.trim()
    const negative = input.terms?.negative?.trim()
    const [doing, notDoing] = verb && negative ? [verb, negative] : ['回す', '回さない']
    const loss = input.loss
    const compared = loss
      ? `比べているのは、常に${loss.always <= loss.never ? doing : notDoing}場合との損の差。`
      : acting !== null
        ? `比べているのは、常に${acting ? doing : notDoing}場合との差。`
        : check?.metric === 'accuracy' && check.baseline_label !== null
          ? `比べているのは、常に「${check.baseline_label}」と答える決め方との差。`
          : check?.metric === 'mae'
            ? '比べているのは、常に平均を答える決め方との差。'
            : ''
    lines.push(`この画面は、上の比べる相手とは比べていない。${compared}`)
  }
  return lines
}

/** 段をつないだ結果で, 理由のカードの先頭に並べる成功の基準と比べる数 */
export interface ChainCriteriaInput {
  /** 成功の基準 (問題の設定の `verification.success`) */
  success?: string | null
  /** 先の日の答え合わせの数 (答え合わせできた行の数と, 見逃しと空振りの損) */
  tally?: {
    rows: number
    loss: { actual: number; always: number; never: number } | null
  } | null
  /** 答え合わせのカードと同じ, 行動の言い方, しない言い方, 数え方 (`lib/ahead.ts` の `aheadWords`) */
  words: { verb: string; negative: string; unit: string }
  /** 損得の値の単位 (問題の設定の `action.terms.loss_unit`) */
  lossUnit?: string | null
}

/** 理由の箇条のうち, 比べる数と同じ損を言う箇条の頭 (backend の briefs.py の答え合わせの箇条) */
export const LOSS_POINT_HEAD = '見逃しと空振りの損は '

/** 比べる数の損の文の頭 */
export const LOSS_LINE_HEAD = '損 '

/**
 * 段をつないだ結果で, 理由のカードの先頭に出す文. 成功の基準を書いたまま出し, すぐ下に答え合わせの損を
 * いつも同じ答えを選ぶ場合と並べる. 基準を満たすかは判定しない (書いた文をアプリは読めず,
 * 使うかはユーザーが決めるため). 比べる相手 (`problem_info.baseline`) は 1 つ目の段のものなので出さない
 *
 * @param input - 基準, 答え合わせの数, 答え合わせのカードと同じ言葉, 損の単位
 * @returns 文の並び (基準が無ければ空)
 */
export function chainCriteriaLines(input: ChainCriteriaInput): string[] {
  const success = input.success?.trim()
  if (!success) return []
  const lines = [closed(`成功の基準 (問題の設定): ${success}`)]
  const loss = input.tally?.loss
  if (loss && input.tally) {
    const { verb, negative, unit } = input.words
    const lossUnit = input.lossUnit?.trim()
    const value = (amount: number) => `${amountText(amount)}${lossUnit ? ` ${lossUnit}` : ''}`
    lines.push(
      `${LOSS_LINE_HEAD}(答え合わせできた ${input.tally.rows.toLocaleString()} ${unit}): ` +
        `この結論どおりにした場合 ${value(loss.actual)}、常に${verb}場合 ${value(loss.always)}、` +
        `常に${negative}場合 ${value(loss.never)}。`,
    )
  }
  return lines
}

/**
 * 行ごとの答えの表で, 行動の列の値を問題の言葉で書く
 *
 * 行動の言い方とその否定があり, 選ぶか回すかを決める意思決定なら, 行動する行は行動の言い方,
 * しない行はその否定にする. 量を決める意思決定や, 言葉か否定が無いときは null (値をそのまま出す)
 *
 * @param value - 行動の列の値 (真偽か, 文字の True と False)
 * @param type - 意思決定の型
 * @param terms - 問題の設定の言葉
 * @returns 表に出す文字 (言葉を使わなければ null)
 */
export function actionCellText(
  value: unknown,
  type: string | undefined,
  terms?: ConclusionTerms | null,
): string | null {
  const action = terms?.verb?.trim()
  const negative = terms?.negative?.trim()
  // 否定が無ければ、表の中で言葉がそろうよう全て値のまま
  if (!action || !negative || (type !== 'select' && type !== 'triage')) return null
  const acting = value === true || value === 'True'
  const resting = value === false || value === 'False'
  if (!acting && !resting) return null
  return acting ? action : negative
}

/**
 * 決めたことの文を, 本文と末尾の括弧の中身 (保留の行の数など) に分ける (文末の句点は外す)
 *
 * @param decided - 決めたことの文
 * @returns 本文と括弧の中身 (括弧が無ければ null)
 */
function splitDecided(decided: string): [string, string | null] {
  const text = decided.replace(/[.。]\s*$/, '')
  const found = /^(.*\S)\s*\(([^()]+)\)$/.exec(text)
  return found?.[1] && found[2] ? [found[1], found[2]] : [text, null]
}

/** 合計の金額や量を書く (1,000 以上は整数, 他は有効数字 3 桁. ML-Inference の amount_text と同じ桁) */
function amountText(value: number): string {
  if (Math.abs(value) >= 1000) return Math.round(value).toLocaleString()
  // 小さな値は有効数字 3 桁
  return formatNumber(Number(value.toPrecision(3)))
}

/** 損得の値に問題の言葉の単位を添える (「86.5 分」. 単位が無ければ数だけ) */
function lossText(text: string, terms?: ConclusionTerms | null): string {
  const unit = terms?.loss_unit?.trim()
  return unit ? `${text} ${unit}` : text
}

/**
 * 値の後ろに語を続ける. 英字か数で終われば空白を挟み (「1 USD として」「1 として」), 日本語の単位なら
 * 続けて書く (「1 分として」)
 */
function followed(text: string, word: string): string {
  return /[A-Za-z0-9]$/.test(text) ? `${text} ${word}` : `${text}${word}`
}

/**
 * 結論の下の 1 文の補足 (意思決定の型ごとの合計. 意思決定が無ければ要約の補足)
 *
 * @param decided - 意思決定の結果
 * @param brief - この結果の要約
 * @param tried - 前提を変えて試した結論か (振り分けの見込みの損を出さない. 損の重さを替えると
 *   物差しも替わり, 前提どうしで並べると小さい方が良く見えるため)
 * @param terms - 問題の設定の言葉 (振り分けの損の内訳の数え方と, 損得の値の単位に使う)
 * @param added - 推論のときに足した先の行の数 (意思決定の補足の後ろに添える. 要約の補足は
 *   バックエンドが添えている)
 * @param given - 渡したもののうち, 答えを信じてよいかに関わることの文 (音の一部だけから答えたことなど.
 *   意思決定の補足の前に添える. 要約の補足はバックエンドが添えている)
 * @returns 補足の文
 */
export function conclusionNote(
  decided: DecisionResult | null | undefined,
  brief: Brief | null = null,
  tried = false,
  terms?: ConclusionTerms | null,
  added = 0,
  given = '',
): string | null {
  if (!decided || !countsOf(decided)) {
    // 要約の補足 (無い前の API では決めたことの括弧の中身)
    if (brief?.headline) return brief.headline_note ?? null
    const aside = brief?.decided ? splitDecided(brief.decided)[1] : null
    return aside ? `${aside}。` : null
  }
  const note = decisionNote(decided, tried, terms)
  return `${given}${note ?? ''}${addedNote(added)}` || null
}

/**
 * 推論のときに足した先の行が, 件数に入ることを添える文
 *
 * @param added - 足した先の行の数
 * @returns 文 (足していなければ空)
 */
export function addedNote(added: number): string {
  return added > 0 ? `このうち ${added.toLocaleString()} 件は、先の日の答えのために足した行。` : ''
}

/** 意思決定の型ごとの合計の補足 */
function decisionNote(
  decided: DecisionResult,
  tried: boolean,
  terms?: ConclusionTerms | null,
): string | null {
  const summary = decided.summary
  const type = decided.decision.type
  if (type === 'select') {
    const amount = numberOf(summary, 'amount')
    const gain = numberOf(summary, 'expected_gain')
    if (amount === null) return null
    return gain === null
      ? `費用は合わせて ${lossText(amountText(amount), terms)}。`
      : `費用は合わせて ${lossText(amountText(amount), terms)}、見込みの得は ${lossText(amountText(gain), terms)}。`
  }
  if (type === 'triage') {
    if (tried) return null
    const cost = numberOf(summary, 'expected_cost')
    if (cost === null) return null
    // 損の重さが 2 つとも数なら, 何の和かを内訳で書く (列の名前なら行ごとに違うので書かない)
    const miss = decided.decision.miss_cost
    const alarm = decided.decision.false_alarm_cost
    if (typeof miss !== 'number' || typeof alarm !== 'number')
      return `見込みの損は合わせて ${lossText(amountText(cost), terms)}。`
    const unit = countWords(type, terms)[1]
    const missText = lossText(formatNumber(miss), terms)
    const alarmText = lossText(formatNumber(alarm), terms)
    // 単位の有無で文の形を変えない (「見逃し 1 本の損を 10 分」「見逃し 1 件の損を 10」)
    return `見込みの損は ${lossText(amountText(cost), terms)}。見逃し 1 ${unit}の損を ${missText}、空振り 1 ${unit}の損を ${followed(alarmText, 'として')}、予測の確率から見積もった。`
  }
  const amount = numberOf(summary, 'amount')
  return amount === null ? null : `足す量は合わせて ${amountText(amount)}。`
}

/**
 * 問題の言葉 (行動の言い方と数え方) があるときの前提の名前. タイルとスライダーで同じ名前にする
 * (「空振り 1 本の損」「読む本数の上限」). 言葉が無いか, 言い換えない欄は元の名前のまま
 *
 * @param type - 意思決定の型
 * @param key - 決め方の欄の名前
 * @param label - 元の名前
 * @param terms - 問題の設定の言葉
 * @returns 前提の名前
 */
export function premiseLabel(
  type: string,
  key: string,
  label: string,
  terms?: ConclusionTerms | null,
): string {
  const [verb, unit] = countWords(type, terms)
  const [baseVerb, baseUnit] = countWords(type, null)
  if (verb === baseVerb && unit === baseUnit) return label
  const named: Record<string, string> =
    type === 'triage'
      ? {
          miss_cost: `見逃し 1 ${unit}の損`,
          false_alarm_cost: `空振り 1 ${unit}の損`,
          capacity: `${verb}${unit}数の上限`,
        }
      : type === 'select'
        ? {
            value: `当たり 1 ${unit}の価値`,
            cost: `1 ${unit}あたりの費用`,
            budget: `${verb}${unit}数の上限`,
          }
        : {}
  return named[key] ?? label
}

/**
 * 前提の件数の上限に添える数え方. 結論の 1 文と同じく, 行動の言い方と数え方がそろうときだけ
 * (無ければ null)
 */
export function premiseUnit(type: string, terms?: ConclusionTerms | null): string | null {
  const [verb, unit] = countWords(type, terms)
  const [baseVerb, baseUnit] = countWords(type, null)
  return verb !== baseVerb || unit !== baseUnit ? unit : null
}

/** 前提のタイル 1 つ (名前と値) */
export interface PremiseTile {
  key: string
  label: string
  value: string
}

/**
 * 意思決定の型ごとの, タイルに出す欄 (省ける欄は値が無ければ「上限なし」など). 欄の名前は
 * ML-Quest の表を /api/names から読み, decisionFieldName で引く
 */
const PREMISE_FIELDS: Record<
  Decision['type'],
  {
    key: string
    empty?: string
    optional?: boolean
    /** 値の単位 (loss は損得の値の単位, count は数え方. 問題の言葉にあるときだけ添える) */
    measure?: 'loss' | 'count'
  }[]
> = {
  select: [
    { key: 'value', measure: 'loss' },
    { key: 'cost', measure: 'loss' },
    { key: 'effect' },
    { key: 'budget', empty: '上限なし', measure: 'count' },
    { key: 'budget_cost', optional: true, measure: 'loss' },
  ],
  triage: [
    { key: 'miss_cost', measure: 'loss' },
    { key: 'false_alarm_cost', measure: 'loss' },
    { key: 'capacity', empty: '上限なし', measure: 'count' },
  ],
  quantity: [
    { key: 'under_cost', measure: 'loss' },
    { key: 'over_cost', measure: 'loss' },
    { key: 'stock', optional: true },
    { key: 'step', optional: true },
  ],
}

/**
 * 意思決定の前提を, タイルに並べる名前と値にする (値が列の名前なら「行ごと (列「x」)」).
 * 問題の言葉に損の単位か数え方があれば, 損得の値と件数に添える (「10 分」「30 本」)
 *
 * @param decision - 意思決定の決め方
 * @param terms - 問題の設定の言葉
 * @returns タイルの並び
 */
export function premiseTiles(decision: Decision, terms?: ConclusionTerms | null): PremiseTile[] {
  const fields = PREMISE_FIELDS[decision.type] ?? []
  // 数え方は, 結論の 1 文と同じく行動の言い方もあるときだけ使う
  const counted = premiseUnit(decision.type, terms)
  const tiles: PremiseTile[] = []
  for (const field of fields) {
    const raw = decision[field.key]
    const missing = raw === null || raw === undefined || raw === ''
    if (missing && field.optional) continue
    let value: string
    if (missing) value = field.empty ?? '-'
    else if (typeof raw === 'string') value = `行ごと (列「${raw}」)`
    else if (field.key === 'effect' && decision.effect_kind !== 'uplift' && typeof raw === 'number')
      value = `${formatNumber(Math.round(raw * 1000) / 10)}%`
    else if (field.measure === 'loss') value = lossText(formatNumber(raw), terms)
    else if (field.measure === 'count' && counted) value = `${formatNumber(raw)} ${counted}`
    else value = formatNumber(raw)
    const name = decisionFieldName(decision.type, field.key, decision.effect_kind)
    const label =
      field.key === 'effect' ? name : premiseLabel(decision.type, field.key, name, terms)
    tiles.push({ key: field.key, label, value })
  }
  return tiles
}

/** 割合の「10 %」を, 結論のカードと同じ「10%」の形にする */
function screenPercent(text: string): string {
  return text.replace(/ %/g, '%')
}

/** 数なら 3 桁ごとに区切って書く (数でなければ null) */
function numberText(value: unknown, unit = ''): string | null {
  return typeof value === 'number' && Number.isFinite(value)
    ? `${formatNumber(value)}${unit}`
    : null
}

/**
 * 推論のときに決める意思決定 (効果の上位から配る, 値段を選ぶ, 発注の数を決める, 異常スコアの
 * 上位を人の確認に回す) の前提を,
 * タイルに並べる名前と値にする (値の無い欄は出さない)
 *
 * @param decided - 意思決定の結果
 * @returns タイルの並び (この 4 つの型でなければ null)
 */
export function kindPremiseTiles(decided: DecisionResult | null | undefined): PremiseTile[] | null {
  if (!decided) return null
  const decision = decided.decision as Record<string, unknown>
  const type = String(decision.type)
  const fields: [string, string, string | null][] =
    type === 'treat'
      ? [['budget', decisionFieldName(type, 'budget'), numberText(decision.budget, ' 件')]]
      : // 異常スコアの振り分けは, 回せる件数の上限だけ
        type === 'triage' && !('miss_cost' in decision)
        ? [['capacity', decisionFieldName(type, 'capacity'), numberText(decision.capacity, ' 件')]]
        : type === 'price'
          ? [
              [
                'candidates',
                decisionFieldName(type, 'candidates'),
                Array.isArray(decision.candidates)
                  ? screenPercent(candidatesText(decision.candidates as number[])).replace(
                      /, /g,
                      '、',
                    )
                  : null,
              ],
              [
                'max_change',
                decisionFieldName(type, 'max_change'),
                typeof decision.max_change === 'number'
                  ? screenPercent(limitText(decision.max_change))
                  : null,
              ],
            ]
          : type === 'order'
            ? [
                [
                  'shortage_cost',
                  decisionFieldName(type, 'shortage_cost'),
                  numberText(decision.shortage_cost),
                ],
                [
                  'holding_cost',
                  decisionFieldName(type, 'holding_cost'),
                  numberText(decision.holding_cost),
                ],
                [
                  'max_order',
                  decisionFieldName(type, 'max_order'),
                  numberText(decision.max_order, ' 個'),
                ],
              ]
            : []
  if (fields.length === 0) return null
  return fields
    .filter((field): field is [string, string, string] => field[2] !== null)
    .map(([key, label, value]) => ({ key, label, value }))
}

/** 元の学習の判定で, 緑だが比べる相手との差が小さい列の名前 (列の順) */
export function smallColumns(verdict: RunVerdict): string[] {
  return (verdict.columns ?? [])
    .filter((column) => column.level === 'good' && column.small)
    .map((column) => column.column)
}

/**
 * 元の学習の判定で, 差が小さい列を言う 1 文 (結果の画面の補足の欄と, 狭い幅で結論のカードの次に出す).
 * 平均を答えるのとほぼ同じ弱い列に, 結論を読む前に気付けるようにする
 *
 * @param verdict - 元の実験の判定 (無ければ null)
 * @returns 「pressure は比べる相手をわずかに上回るだけです。」の形 (差が小さい列が無ければ null)
 */
export function smallColumnsText(verdict: RunVerdict | null): string | null {
  const names = verdict ? smallColumns(verdict) : []
  return names.length > 0 ? `${names.join(' と ')} は比べる相手をわずかに上回るだけです。` : null
}

/**
 * 元の学習の判定の列ごとの結果を, 1 列 1 つの文にする (列が 2 つ以上のときだけ. バックエンドの
 * measures の列の文と同じ形). 要約の無い結果の「詳しく」で, 判定の文が「列ごとの結果は次の
 * とおりです。」で終わったまま残らないようにするため
 */
export function columnTexts(verdict: RunVerdict): string[] {
  const columns = verdict.columns ?? []
  if (columns.length < 2) return []
  return columns.map((column) => {
    const shown = (value: number) =>
      column.metric === 'accuracy' ? `${(value * 100).toFixed(1)}%` : formatMetric(value)
    // 列の語はバックエンドが ML-Quest の column_label で決めて返す (学習・評価の段階と同じ語にするため)
    const label = column.label
    return `${column.column} の ${column.metric_name} は ${shown(column.value)} です。比べる相手の「${column.trivial_name}」の ${column.metric_name} は ${shown(column.trivial_value)} です。判定: ${label}。`
  })
}
