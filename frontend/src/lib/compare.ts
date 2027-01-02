import type { AheadTally, ClusterRow, Result } from '../api/types'
import { aheadWords, checkText, outcomeCounts } from './ahead'
import { ALL_ROWS, clusterName, clusterRows, clusterUnit, featureHeading } from './clusters'
import { DECISION_TYPES } from './decision'
import { formatCount, formatPercent, formatTime, formatValue } from './format'
import { evaluationColumnName, taskName } from './labels'
import { partTitleOf } from './chain'
import { readingNames, readingText, resultTime } from './names'
import { formatCell, isYearColumn } from './years'

/** 比べの表の 1 行 (結果ごとの値と, 結果の間で違うか) */
export interface CompareRow {
  label: string
  /** 結果ごとの値 (値が無ければ null. 画面では「-」と出す) */
  values: (string | null)[]
  /** 結果の間で値が違うか (時刻のように違って当然の行は偽) */
  differs: boolean
}

/** 比べの表のまとまり (見出しと行) */
export interface CompareSection {
  title: string
  rows: CompareRow[]
}

// 値の無いこと (データの値の文字と混ざらないように null で表す)
const NONE = null

/** 画面で値の無いことを表す文字 */
export const NONE_TEXT = '-'

/** 行を作る (全ての値が同じでなければ違う行) */
function row(label: string, values: (string | null)[], plain = false): CompareRow {
  return { label, values, differs: !plain && new Set(values).size > 1 }
}

/** 決め方や意思決定の値を文字にする */
function show(value: unknown): string | null {
  if (value === null || value === undefined || value === '') return NONE
  if (typeof value === 'number') return formatValue(value)
  if (typeof value === 'boolean') return value ? 'はい' : 'いいえ'
  if (typeof value === 'string') return value
  return JSON.stringify(value)
}

/** 欄の説明の頭 (括弧の前) */
function short(label: string): string {
  return label.split(' (')[0] ?? label
}

/** 何を比べたか (推論パッケージ, 入力, 時刻) */
function heads(results: Result[]): CompareSection {
  return {
    title: '何を比べたか',
    rows: [
      row(
        '推論パッケージ',
        results.map((r) => r.bundle?.name ?? r.bundle?.path ?? NONE),
      ),
      row(
        'タスク',
        results.map((r) => (r.task ? taskName(r.task) : show(r.task))),
      ),
      row(
        '入力',
        results.map((r) => show(r.source)),
      ),
      row(
        '何期も先の予測',
        results.map((r) => (r.forecast ? 'はい' : 'いいえ')),
      ),
      row(
        '時刻',
        results.map((r) => (r.created_at ? formatTime(r.created_at) : NONE)),
        true,
      ),
    ],
  }
}

/** 結論の決め方 */
function rules(results: Result[]): CompareSection {
  const bands = (r: Result) =>
    (r.rules?.bands ?? [])
      .map((band) => (band.upper != null ? `${band.label} (${band.upper} まで)` : band.label))
      .join('、')
  return {
    title: '結論の決め方',
    rows: [
      row(
        '保留にする信頼度の下限',
        results.map((r) => show(r.rules?.min_confidence)),
      ),
      row(
        '陽性のクラス',
        results.map((r) => show(r.rules?.positive)),
      ),
      row(
        '陽性とする確率',
        results.map((r) => show(r.rules?.threshold)),
      ),
      row(
        '値の区分',
        results.map((r) => show(bands(r))),
      ),
      row(
        'まとめる列',
        results.map((r) => show(r.rules?.group_by)),
      ),
    ],
  }
}

/**
 * 結論の全体の文. 元の実験の判定が赤の結果は結果の画面と同じく文の代わりにまだ出していないことを
 * 出す (判定を見ずに結論を使わないため)
 */
function conclusionText(r: Result): string {
  if (r.experiment_verdict?.level === 'bad') {
    return `結論はまだ出していない (学習の評価で${r.experiment_verdict.title})`
  }
  return r.sentences.slice(0, r.overall_count ?? r.sentences.length).join(' ')
}

/** 結論 (全体の文と件数) と判断の内訳 */
function conclusions(results: Result[]): CompareSection[] {
  const regression = results.some((r) => r.task !== 'classification')
  const counts: CompareRow[] = [
    row('結論の文', results.map(conclusionText)),
    row(
      '行',
      results.map((r) => show(r.summary?.rows)),
    ),
    row(
      '予測した行',
      results.map((r) => show(r.summary?.predicted)),
    ),
    row(
      '予測しなかった行',
      results.map((r) => show(r.summary?.skipped)),
    ),
  ]
  if (regression) {
    counts.push(
      row(
        '予測の合計',
        results.map((r) => show(r.summary?.values?.sum)),
      ),
      row(
        '予測の平均',
        results.map((r) => show(r.summary?.values?.mean)),
      ),
    )
  }
  // 判断の名前は全ての結果の和 (無い結果は 0 件)
  const names = [
    ...new Set(results.flatMap((r) => (r.summary?.decisions ?? []).map((d) => d.decision))),
  ]
  const breakdown = names.map((name) =>
    row(
      name,
      results.map((r) => {
        const found = r.summary?.decisions?.find((d) => d.decision === name)
        return found ? `${found.count.toLocaleString()} (${formatPercent(found.share)})` : '0'
      }),
    ),
  )
  return [
    { title: '結論', rows: counts },
    { title: '判断の内訳', rows: breakdown },
  ]
}

/** 意思決定 (型, 決め方の値, 行動の件数, 見込みの得と損, たどり直し) */
function decisions(results: Result[]): CompareSection | null {
  if (!results.some((r) => r.decision)) return null
  const types = [...new Set(results.flatMap((r) => (r.decision ? [r.decision.decision.type] : [])))]
  const fields = [
    ...new Map(
      types.flatMap((type) =>
        (DECISION_TYPES[type]?.fields ?? []).map((field) => [field.key, field] as const),
      ),
    ).values(),
  ]
  // 意思決定の決め方の値は型の欄に無いもの (陽性のクラスなど) も出す
  const known = new Set(['type', ...fields.map((field) => field.key)])
  const extra = [
    ...new Set(
      results.flatMap((r) => Object.keys(r.decision?.decision ?? {}).filter((k) => !known.has(k))),
    ),
  ]
  const summary = (r: Result, key: string) => show(r.decision?.summary[key])
  const baselines = [
    ...new Set(results.flatMap((r) => Object.keys(r.decision?.summary.baselines ?? {}))),
  ]
  const policies = [...new Set(results.flatMap((r) => Object.keys(r.backtest?.policies ?? {})))]
  const money = (value: number | undefined) =>
    value === undefined
      ? NONE
      : value < 0
        ? `損 ${formatValue(-value)}`
        : `得 ${formatValue(value)}`
  return {
    title: '意思決定',
    rows: [
      row(
        '型',
        results.map((r) =>
          r.decision ? short(DECISION_TYPES[r.decision.decision.type]?.label ?? '') : 'しない',
        ),
      ),
      ...fields.map((field) =>
        row(
          short(field.label),
          results.map((r) => show(r.decision?.decision[field.key])),
        ),
      ),
      ...extra.map((key) =>
        row(
          key,
          results.map((r) => show(r.decision?.decision[key])),
        ),
      ),
      row(
        '行動する件数',
        results.map((r) => summary(r, 'acting')),
      ),
      row(
        '量か費用の合計',
        results.map((r) => summary(r, 'amount')),
      ),
      row(
        '見込みの得',
        results.map((r) => summary(r, 'expected_gain')),
      ),
      row(
        '見込みの損',
        results.map((r) => summary(r, 'expected_cost')),
      ),
      row(
        '予測の値どおりに置いた損',
        results.map((r) => summary(r, 'baseline_cost')),
      ),
      // 基準のやり方の見込みは選ぶ型は得, 他の型は損 (上の見込みの得と損の行と同じ向き)
      ...baselines.flatMap((name) =>
        (['得', '損'] as const).map((side) =>
          row(
            `基準 (${name}) の見込みの${side}`,
            results.map((r) =>
              (r.decision?.decision.type === 'select') === (side === '得')
                ? show(r.decision?.summary.baselines?.[name])
                : NONE,
            ),
          ),
        ),
      ),
      ...policies.map((name) =>
        row(
          `バックテスト: ${name}`,
          results.map((r) => money(r.backtest?.policies[name])),
        ),
      ),
    ],
  }
}

/** 予測の表の列のうち, 全ての結果には無い列 (推論パッケージで違う列) */
function columns(results: Result[]): CompareSection | null {
  const all = results.map((r) => new Set(r.columns ?? []))
  const own = (r: Result, index: number) =>
    (r.columns ?? []).filter((name) => all.some((set, i) => i !== index && !set.has(name)))
  const values = results.map((r, index) => own(r, index).join(', ') || NONE)
  if (values.every((value) => value === NONE)) return null
  return { title: '予測の表の列', rows: [row('他の結果に無い列', values)] }
}

/** 割合の差をポイントで (+5.0 ポイント (増えた). 表示の桁で 0 なら ±0.0 ポイント) */
export function shareDiffText(share: number, base: number): string {
  const points = (share - base) * 100
  const text = Math.abs(points).toFixed(1)
  if (Number(text) === 0) return '±0.0 ポイント'
  return points > 0 ? `+${text} ポイント (増えた)` : `-${text} ポイント (減った)`
}

/** 群分けの結果が全てか (群分けの結果どうしの比べの表にする) */
export function isClusterComparison(results: Result[]): boolean {
  return results.length > 0 && results.every((r) => r.output_form === 'cluster')
}

/** 群分けの結論 (全体の文, 行, 割り当てた行, 割り当てられなかった行, 群の数) */
function clusterConclusion(results: Result[]): CompareSection {
  const unit = clusterUnit(results[0]?.grouping?.kind)
  return {
    title: '結論',
    rows: [
      row('結論の文', results.map(conclusionText)),
      row(
        unit,
        results.map((r) => show(r.summary?.rows)),
      ),
      row(
        `割り当てた${unit}`,
        results.map((r) => show(r.summary?.predicted)),
      ),
      row(
        `割り当て不可の${unit}`,
        results.map((r) => show(r.summary?.skipped)),
      ),
      row(
        evaluationColumnName('group_stability', 'k'),
        results.map((r) => show(r.summary?.k ?? r.grouping?.k)),
      ),
    ],
  }
}

/**
 * 群分けの結果どうしの比べ. 群の大きさ (件数, 割合, 学習のときの割合との差), 結果 1 からの
 * 割合の差, 群ごとと全体の列の特徴. 値は結論の群の要約 (summary.groups) と, 結果に残した
 * 学習のときの群の要約 (grouping.learned) から取る. 同じ推論パッケージの結果だけなので, 群の数,
 * 群を作る列, 学習のときの群の要約は結果 1 のものを使う
 */
function clusterSections(results: Result[]): CompareSection[] {
  const first = results[0]
  const learned = first?.grouping?.learned ?? []
  const columns = first?.grouping?.columns ?? []
  const own = results.map((r) => clusterRows(r))
  // 群の番号は群の数と, 結果と学習の群の要約にある番号の和 (行の無い群も 0 件で並べる)
  const k = first?.summary?.k ?? first?.grouping?.k ?? 0
  const numbers = [
    ...new Set([
      ...Array.from({ length: k }, (_, index) => index),
      ...[...learned, ...own.flat()]
        .map((item) => item.group)
        .filter((group): group is number => typeof group === 'number'),
    ]),
  ].sort((a, b) => a - b)
  const pick = (items: ClusterRow[], group: number | string) =>
    items.find((item) => item.group === group)
  const share = (index: number, group: number) => pick(own[index] ?? [], group)?.share ?? 0
  const sizes = numbers.map((group) => {
    const base = pick(learned, group)?.share
    const label =
      base === undefined
        ? clusterName(group)
        : `${clusterName(group)} (学習のとき ${formatPercent(base)})`
    return row(
      label,
      results.map((_, index) => {
        const found = pick(own[index] ?? [], group)
        const rows = found?.rows ?? 0
        const part = share(index, group)
        const note = base === undefined ? '' : `、学習から ${shareDiffText(part, base)}`
        return `${rows.toLocaleString()} 件 (${formatPercent(part)}${note})`
      }),
    )
  })
  // 結果 1 からの差 (結果 1 は空. 全ての差が表示の桁で 0 なら違う目印を付けない)
  const changes = numbers.map((group): CompareRow => {
    const values = results.map((_, index) =>
      index === 0 ? NONE : shareDiffText(share(index, group), share(0, group)),
    )
    return {
      label: clusterName(group),
      values,
      differs: values.some((value) => value !== NONE && !value.startsWith('±')),
    }
  })
  // 列の特徴 (数の列の見出しに「(平均)」, 種類の列の見出しに「(最も多い値)」を付け, 学習のときの値も添える)
  const every = [...learned, ...own.flat()]
  const years = new Set(
    columns.filter((name) =>
      isYearColumn(
        name,
        every.map((item) => item[name]),
        true,
      ),
    ),
  )
  const cell = (item: ClusterRow | undefined, name: string) => {
    const value = item?.[name]
    return value === null || value === undefined ? NONE : formatCell(value, years.has(name))
  }
  const features = [...numbers, ALL_ROWS].map((group): CompareSection => ({
    title: group === ALL_ROWS ? '全体の列の特徴' : `${clusterName(group)} の列の特徴`,
    rows: columns.map((name) => {
      const base = pick(learned, group)
      const heading = featureHeading(name, every)
      const label = base ? `${heading} (学習のとき ${cell(base, name)})` : heading
      return row(
        label,
        own.map((items) => cell(pick(items, group), name)),
      )
    }),
  }))
  return [
    clusterConclusion(results),
    { title: 'グループの大きさ (件数、割合、学習のときの割合との差)', rows: sizes },
    { title: '結果 1 からの割合の差', rows: changes },
    ...features,
  ]
}

/** 段をつないだ結果が全てか (答え合わせの数を並べる表にする) */
export function isChainComparison(results: Result[]): boolean {
  return results.length > 0 && results.every((r) => !!r.chain)
}

/** 数と数え方の単位 (無ければ値なし) */
function countText(value: number | null | undefined, unit: string): string | null {
  return value === null || value === undefined ? NONE : `${formatCount(value)} ${unit}`
}

/** 値の分からない段の記録の文 (前の結果は残していないため) */
const UNKNOWN_TEXT = '分かりません'

/** 答え合わせの損の, 比べる相手 (いつも同じ答えのうち損の小さい方) と損の差 */
interface BaselineGap {
  /** 比べる相手の名前 */
  name: string
  /** 比べる相手との損の差の文 (例: 比べる相手より 3 小さい) */
  gap: string
}

/**
 * 比べる相手と, 比べる相手との損の差 (損を数えていなければ null)
 *
 * 目的変数の作り方が違う結果どうしは損の物差しが違うので, 損の数でなくこの差で比べる
 */
export function baselineGap(
  loss: AheadTally['loss'] | undefined,
  words: { verb: string; negative: string },
): BaselineGap | null {
  if (!loss) return null
  const base = Math.min(loss.always, loss.never)
  const name =
    loss.always === loss.never
      ? `いつも「${words.verb}」と、いつも「${words.negative}」 (同じ損)`
      : loss.always < loss.never
        ? `いつも「${words.verb}」`
        : `いつも「${words.negative}」`
  const diff = base - loss.actual
  const gap =
    diff === 0
      ? '比べる相手と同じ'
      : diff > 0
        ? `比べる相手より ${formatValue(diff)} 小さい`
        : `比べる相手より ${formatValue(-diff)} 大きい`
  return { name, gap }
}

/**
 * 段をつないだ結果どうしの比べ. 答え合わせ, 最終の答え, 最終の答えの決め方, 何で推論したかの
 * 順 (使う人が知りたい数を先に, 細部を後に). 同じ問題の結果だけなので, 行動の言葉は結果 1 のもの
 */
function chainSections(results: Result[]): CompareSection[] {
  const words = aheadWords(results[0] ?? {})
  const { verb, negative, unit } = words
  const tallies = results.map((r) => r.ahead_tally ?? null)
  // 5 つの数の見出しは結果の画面の答え合わせと同じ (数の無い結果は値なし)
  const labels = outcomeCounts(
    {
      rows: 0,
      pending: 0,
      missing: 0,
      outcomes: { hit: 0, miss: 0, false_alarm: 0, pass: 0 },
      loss: null,
    },
    words,
  )
  const counts = labels.map((item) =>
    row(
      item.label,
      tallies.map((tally) => {
        if (!tally?.outcomes) return NONE
        const found = outcomeCounts(tally, words).find((count) => count.key === item.key)
        return countText(found?.count, unit)
      }),
    ),
  )
  const checks: CompareSection = {
    title: '答え合わせ',
    rows: [
      row(
        `答え合わせできた${unit}`,
        tallies.map((tally) => countText(tally?.rows, unit)),
      ),
      ...counts,
      row(
        '実際の値が無い',
        tallies.map((tally) => countText(tally?.missing, unit)),
      ),
      // 4 つに分けられない結果は結果の画面と同じ 1 文
      row(
        '答え合わせ',
        results.map((r, index) => {
          const tally = tallies[index]
          if (tally?.outcomes) return NONE
          return tally ? checkText(r, tally) : '答え合わせできない結果'
        }),
      ),
      row(
        '見逃しと空振りの損',
        tallies.map((tally) => show(tally?.loss?.actual)),
      ),
      row(
        `いつも「${verb}」と答えたときの損`,
        tallies.map((tally) => show(tally?.loss?.always)),
      ),
      row(
        `いつも「${negative}」と答えたときの損`,
        tallies.map((tally) => show(tally?.loss?.never)),
      ),
      // 目的変数の作り方が違う結果どうしは, 損の数でなくこの差で比べる
      row(
        evaluationColumnName('trivial', 'trivial_name'),
        tallies.map((tally) => baselineGap(tally?.loss, words)?.name ?? NONE),
      ),
      row(
        '比べる相手との損の差',
        tallies.map((tally) => baselineGap(tally?.loss, words)?.gap ?? NONE),
      ),
    ],
  }
  const decided = (r: Result) => r.decision?.summary
  const answers: CompareSection = {
    title: '最終の答え',
    rows: [
      row(
        `答えを出した${unit}`,
        results.map((r) => countText(decided(r)?.rows ?? r.summary?.predicted, unit)),
      ),
      row(
        `「${verb}」と答えた${unit}`,
        results.map((r) => countText(decided(r)?.acting, unit)),
      ),
      row(
        `「${negative}」と答えた${unit}`,
        results.map((r) => {
          const summary = decided(r)
          return summary ? countText(summary.rows - summary.acting, unit) : NONE
        }),
      ),
      row(
        `予測しなかった${unit}`,
        results.map((r) => countText(r.summary?.skipped, unit)),
      ),
    ],
  }
  const value = (r: Result, key: string) => show(r.decision?.decision[key])
  const rule: CompareSection = {
    title: '最終の答えの決め方',
    rows: [
      row(
        '見逃しの損',
        results.map((r) => value(r, 'miss_cost')),
      ),
      row(
        '空振りの損',
        results.map((r) => value(r, 'false_alarm_cost')),
      ),
      row(
        `「${verb}」と答えられる${unit}数の上限`,
        results.map((r) => value(r, 'capacity')),
      ),
    ],
  }
  // 段は一番新しい結果 (結果は推論した順に並べてある) の段の順にし, その結果に無い段 (外した段) を
  // 新しい結果から順に後ろに足す. 段を途中に足した結果でも, 違いの文と同じ段の順で読めるようにするため
  const names = [
    ...new Set(
      [...results].reverse().flatMap((r) => (r.chain?.parts ?? []).map((part) => part.id)),
    ),
  ]
  const part = (r: Result, name: string) => r.chain?.parts?.find((item) => item.id === name)
  // 段の呼び方 (「2 段目「傘」」) はその段がある一番新しい結果の段の順で決める
  const order = [...results].reverse().flatMap((r) => r.chain?.parts ?? [])
  const sources = results.map((r) => r.source ?? null)
  const inputs: CompareSection = {
    title: '何で推論したか',
    rows: [
      // ファイルの名前で出し, 違うかは場所で見る (同じ名前の別のファイルを見分けるため)
      {
        label: '推論するデータ',
        values: sources.map((source) => (source ? (source.split(/[\\/]/).pop() ?? source) : NONE)),
        differs: new Set(sources).size > 1,
      },
      // 名前は 5 列までしか出さないので, 違うかは全ての名前で見る
      {
        label: '読み方',
        values: results.map((r) => readingText(r.options)),
        differs:
          new Set(results.map((r) => `${readingText(r.options)}|${readingNames(r.options) ?? ''}`))
            .size > 1,
      },
      ...names.flatMap((name) => [
        row(
          `${partTitleOf(order, name)}の推論パッケージ`,
          results.map((r) => part(r, name)?.bundle ?? NONE),
        ),
        row(
          `${partTitleOf(order, name)}の元の実験`,
          results.map((r) => {
            const found = part(r, name)
            return found ? (found.experiment ?? UNKNOWN_TEXT) : NONE
          }),
        ),
        row(
          `${partTitleOf(order, name)}の目的変数`,
          results.map((r) => {
            const found = part(r, name)
            return found ? (found.target_text ?? UNKNOWN_TEXT) : NONE
          }),
        ),
        row(
          `${partTitleOf(order, name)}の学習のデータ`,
          results.map((r) => {
            const found = part(r, name)
            return found ? (found.data_text ?? UNKNOWN_TEXT) : NONE
          }),
        ),
        row(
          `${partTitleOf(order, name)}で使った列`,
          results.map((r) => {
            const found = part(r, name)
            if (!found) return NONE
            return found.columns ? found.columns.join('、') || NONE : UNKNOWN_TEXT
          }),
        ),
      ]),
      row(
        '推論した時刻',
        results.map((r) => (r.created_at ? resultTime(r) : NONE)),
        true,
      ),
    ],
  }
  return [checks, answers, rule, inputs]
}

/** 比べの表のまとまりを作る (どの結果にも値の無い行と, 行の無いまとまりは除く) */
export function compareSections(results: Result[]): CompareSection[] {
  // 段をつないだ結果どうしは答え合わせの数と何で推論したかを並べる
  if (isChainComparison(results)) return tidy(chainSections(results))
  // 群分けの結果どうしは結論の決め方, 判断の内訳, 意思決定の代わりに群の要約を並べる
  const body = isClusterComparison(results)
    ? clusterSections(results)
    : [rules(results), ...conclusions(results), decisions(results)]
  return tidy([heads(results), ...body, columns(results)])
}

/** 空のまとまりと, どの結果にも値の無い行を除く */
function tidy(sections: (CompareSection | null)[]): CompareSection[] {
  return sections
    .filter((section): section is CompareSection => !!section)
    .map((section) => ({
      ...section,
      rows: section.rows.filter((item) => item.values.some((value) => value !== NONE)),
    }))
    .filter((section) => section.rows.length > 0)
}
