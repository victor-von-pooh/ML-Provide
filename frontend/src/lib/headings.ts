import type { Result } from '../api/types'
import { laterText } from './ahead'
import { partHeading } from './chain'
import { actionCellText, labelText } from './conclusion'
import { getNames, metricName, paramName, splitName, taskName } from './labels'
import { CUT_COLUMN, writtenName } from './writtenTexts'

// 画面に出す日本語の名前. 変えるのは画面の表示だけで, 列のキー, CSV の列名,
// API の値は変えない

/**
 * 予測と判断の表で, アプリが足した列の見出し. 何期先の列 (step) の見出しは ML-EDA の前処理の
 * 引数 horizon の名前を predictionHeadings で `/api/names` から引く
 */
const PREDICTION_HEADINGS: Record<string, string> = {
  index: '#',
  status: '状態',
  reason: '理由',
  prediction: '予測',
  confidence: '信頼度',
  decision: '判断',
  action: '行動',
  level: '足した後の量',
  expected_cost: '見込みの損',
  point_expected_cost: '予測の値で決めたときの見込みの損',
  gain_if_acted: '行動したときの見込みの得',
  expected_gain: '見込みの得',
  current_method: '今のやり方',
  learned: '学習に使った分け方',
}

/** 効果の結果の列の見出し */
const UPLIFT_HEADINGS: Record<string, string> = {
  effect: '効果',
  treated: '処置したときの予測',
  control: '処置しないときの予測',
  rank: '効果の順位',
}

/** 画像の結果で, 画像を読むときにアプリが足す列の見出し */
const IMAGE_HEADINGS: Record<string, string> = {
  path: 'ファイル',
  width: '幅',
  height: '高さ',
  channels: 'チャンネルの数',
  mode: '色の形式',
  format: '画像の形式',
  bytes: 'ファイルの大きさ (バイト)',
  digest: 'ハッシュ値',
  label: '正解',
}

/** 文の結果で, 文を読むときにアプリが足す列の見出し (文の列の長さと語の数) */
const TEXT_HEADINGS: Record<string, string> = {
  length: '文字数',
  words: '語の数',
}

/** 予測の表の状態の値 */
export const PREDICTION_STATUS_LABELS: Record<string, string> = {
  ok: '予測済み',
  skipped: '予測なし',
}

/**
 * 予測と判断の表の見出しの名前 (種類ごとの確率の列とユーザーのデータの列は元の名前のまま)
 *
 * @param options - 効果の結果か, 画像の結果か, 文の結果か, 意思決定の型
 * @returns 列のキーから見出しへの対応
 */
export function predictionHeadings(options: {
  uplift?: boolean
  image?: boolean
  text?: boolean
  decisionType?: string | null
}): Record<string, string> {
  return {
    ...(options.image ? IMAGE_HEADINGS : {}),
    ...(options.text ? TEXT_HEADINGS : {}),
    ...PREDICTION_HEADINGS,
    step: paramName('horizon'),
    ...(options.uplift ? UPLIFT_HEADINGS : {}),
    // 量を決める意思決定の行動の列は足す量の数
    ...(options.decisionType === 'quantity' ? { action: '足す量' } : {}),
  }
}

/** 意思決定で, 行ごとの行動を真偽で決める型 (振り分けと選ぶ型. 量を決める型は足す量) */
const ACTING_TYPES = new Set(['triage', 'select'])

/**
 * 振り分けの 2 つの種類を, 問題の行動の言葉で言う (例: 1 は「傘を持っていく必要がある」,
 * 0 は「傘を持っていく必要が無い」). 結論のカードの「傘を持っていく必要がある確率」と同じ言葉
 *
 * @param result - 結果 (種類, 意思決定, 問題の言葉)
 * @returns 種類から言い方への対応 (振り分けでないか, 言葉や陽性の種類が無ければ null)
 */
export function classPhrases(
  result: Pick<Result, 'classes' | 'decision' | 'problem_terms'>,
): Record<string, string> | null {
  const rules = result.decision?.decision
  const verb = result.problem_terms?.verb?.trim()
  const negative = result.problem_terms?.negative?.trim()
  const classes = result.classes ?? []
  const positive = rules?.positive
  if (
    rules?.type !== 'triage' ||
    !verb ||
    !negative ||
    classes.length !== 2 ||
    positive === null ||
    positive === undefined ||
    !classes.includes(String(positive))
  ) {
    return null
  }
  return Object.fromEntries(
    classes.map((name) => [
      name,
      name === String(positive) ? `${verb}必要がある` : `${verb}必要が無い`,
    ]),
  )
}

/**
 * 予測と判断の表の「予測」「判断」「実際」の値に, クラスの言い方を括弧で添える.
 * 例えば「1 (傘を持っていく必要がある)」. 0 と 1 だけでは, どちらがどの意味かを問題の設定に
 * 戻って思い出すことになるため. 値を前に残すのは CSV と見比べられるようにするため.
 * 実際の値は型が決まっていないので, 答え合わせ (backend の label_text) と同じく labelText で
 * 1 と 1.0 と "1.0" を「1」に, 真偽の値を「True」「False」にそろえてから引く
 *
 * @param value - セルの値
 * @param phrases - classPhrases の対応 (null なら添えない)
 * @returns 添えた文 (言い方の無い値と「予測なし」は null)
 */
export function classCellText(
  value: unknown,
  phrases: Record<string, string> | null,
): string | null {
  if (!phrases || value === null || value === undefined) return null
  const label = labelText(typeof value === 'string' ? value.trim() : value)
  const phrase = phrases[label]
  return phrase ? `${label} (${phrase})` : null
}

/**
 * 予測と判断の表に, 予測しなかった理由の列を出すか. 理由は予測しなかった行にしか入らないので,
 * そういう行が無い結果では出さない. ページごとに決めるとページを送るたびに列が出たり消えたりする
 * ので, 結果の全体の件数で決める. ただし, 今のページに中身のある行があれば出す (中身を隠さないため)
 *
 * @param skipped - 結果の全体で予測しなかった行の数 (分からなければ null か undefined)
 * @param rows - 今のページの行
 * @returns 理由の列を出すか
 */
export function reasonShown(
  skipped: number | null | undefined,
  rows: Record<string, unknown>[],
): boolean {
  if (rows.some((row) => String(row.reason ?? '').trim() !== '')) return true
  return typeof skipped !== 'number' || skipped > 0
}

/**
 * 予測と判断の表で, 結果ごとに変わる列の見出し. 種類ごとの確率 (p:種類), 予測の対象日
 * (target_time), 答え合わせの実際の値 (actual). 判断と行動の列の見出しは変えず, 違いは
 * actionColumnsNote の文で言う (ML-Studio の通しのテストが見出しで列を探すため)
 *
 * @param result - 結果
 * @param columns - 表の列
 * @returns 列のキーから見出しへの対応 (ユーザーのデータの列は呼ぶ側で除く)
 */
export function resultHeadings(result: Result, columns: string[]): Record<string, string> {
  const phrases = classPhrases(result)
  const ahead = result.ahead
  const headings: Record<string, string> = {}
  for (const name of columns) {
    if (name.startsWith('p:')) {
      const label = name.slice('p:'.length)
      const phrase = phrases?.[label]
      // 数の種類は「クラス 1 の確率」, それ以外は名前の切れ目が分かるようにカギ括弧で囲む
      headings[name] = phrase
        ? `${phrase}確率`
        : /^-?[0-9.]+$/.test(label)
          ? `クラス ${label} の確率`
          : `クラス「${label}」の確率`
    } else if (name === 'target_time') {
      headings[name] = partHeading(name, ahead ? laterText(ahead.horizon, ahead.freq) : null)
    } else if (name === 'actual') {
      headings[name] = '実際'
    } else if (name === 'prediction' && result.written) {
      headings[name] = writtenName(result.written)
    } else if (name === CUT_COLUMN && result.written?.way) {
      headings[name] = '途中で切れたか'
    }
  }
  return headings
}

/**
 * 意思決定の「行動」が何を比べて決めたか (振り分けは見逃しと空振りの損, 選ぶ型は当たりの価値と費用).
 * 効果を確率の差で渡した選ぶ型 (uplift) は, 行動が確率の高いクラスと結び付かないので null
 *
 * @param result - 結果 (意思決定)
 * @returns 比べたものの言い方 (振り分けと選ぶ型でなければ null)
 */
export function actionBasis(result: Pick<Result, 'decision'>): string | null {
  const rules = result.decision?.decision
  if (!rules || !ACTING_TYPES.has(rules.type)) return null
  if (rules.type === 'triage') return '見逃しと空振りの損'
  return rules.effect_kind === 'uplift' ? null : '当たりの価値と費用'
}

/**
 * 意思決定のある結果の, 予測と判断の表の上に出す文. 行ごとに「予測」「判断」「行動」が食い違って見え,
 * どれを信じればよいか迷うので, 見る列 (結論と同じ決め方の「行動」) を言い切り, 確率が低くても
 * 行動する理由を言う. 振り分けと選ぶ型だけで, 他 (効果を確率の差で渡した選ぶ型も) は null.
 * 前提を変えて試している間は, 表の「行動」は動かす前の前提で決めた答えのままで, 結論とは食い違う.
 * 「上の結論と同じ決め方」と言うと結論と表のどちらを信じればよいか迷うので, 初めの文を, 表は動かす前の
 * 前提のままで, 試した前提での答えは結論と「前提を変えて試す」に出ていると言う文に替える
 * (triedReasonsNote と同じ言い方)
 *
 * @param result - 結果 (意思決定と問題の言葉)
 * @param tried - 前提を変えて試しているか
 * @returns 表の上に出す文
 */
export function actionColumnsNote(
  result: Pick<Result, 'decision' | 'problem_terms'>,
  tried = false,
): string | null {
  const compared = actionBasis(result)
  const type = result.decision?.decision.type
  if (!compared) return null
  // 行動する行の「行動」の列の文字 (問題の言葉が無ければ表と同じく値のまま)
  const acting = actionCellText(true, type, result.problem_terms) ?? 'True'
  const large = type === 'triage' ? '見逃しの損' : '当たりの価値'
  return [
    tried
      ? '前提を変えて試している間も、表の「行動」は動かす前の前提で決めた答えのまま。試した前提での答えは上の結論と「前提を変えて試す」に出ている。'
      : '迷ったら、上の結論と同じ決め方の「行動」の列を見る。',
    `「行動」は${compared}を比べて決めるので、確率が低くても${large}が大きければ「${acting}」になる。`,
    '「予測」は確率が最も高いクラスで、「判断」は「結論の決め方」の欄で決めた答え。',
    `「予測」と「判断」は${compared}を比べないので、「行動」と違う行がある。`,
  ].join('')
}

/** ML-Inference が, アプリが足す列と同じ名前の入力の列に付ける印 */
const INPUT_MARK = ' (入力)'

/**
 * 予測の表の列のうち, ユーザーが入れたデータの列. 見出しと状態の値を日本語にするのはアプリが足した
 * 列だけで, 入力の列は元の名前と値のまま出す
 *
 * @param result - 結果 (input_columns の無い前の結果では, 推論に使わなかった列, ID の列と「(入力)」付きの列を入力の列にする)
 * @returns 入力の列の名前
 */
export function inputColumns(
  result: Pick<Result, 'input_columns' | 'unused_columns' | 'ids' | 'columns'>,
): Set<string> {
  if (Array.isArray(result.input_columns)) return new Set(result.input_columns)
  return new Set([
    ...(result.unused_columns ?? []),
    ...(result.ids?.columns ?? []),
    ...(result.columns ?? []).filter((name) => name.endsWith(INPUT_MARK)),
  ])
}

/**
 * ML-Quest が既定の名前 (目的の列_タスク) を付けるタスク. 名前は持たず, ML-Quest のタスクの名前
 * (`/api/names` の tasks) を taskName で引く
 */
const DEFAULT_NAME_TASKS = new Set(['classification', 'regression', 'forecasting'])

/** 既定の名前かを決めるための, 推論パッケージか結果が持つ手がかり */
export interface NameContext {
  /** つないだ問題の名前 (分からなければ null か無し) */
  problem?: string | null
  /** 目的の列 (推論パッケージの説明か, 結果の bundle の target. 分からなければ null か無し) */
  target?: string | null
  /** タスク (推論パッケージの説明か結果の task) */
  task?: string | null
}

/**
 * ML-Quest が付ける既定の名前 (目的の列_タスク. 例 label_classification) なら型の日本語の名前を返す
 *
 * ユーザーが指定した名前も同じ形になりうるので, 名前の形だけでは決めない. 名前の後ろがタスクと一致し,
 * さらに前が目的の列と一致するときだけ既定の名前と見なす (目的の列が分からなければ見なさない)
 *
 * @param name - 名前
 * @param context - タスクと目的の列
 * @returns 型の名前 (既定の名前と見なさなければ null)
 */
export function defaultKind(name: string, context: NameContext): string | null {
  const found = /^(.+)_([a-z]+)$/u.exec(name)
  const kind = found?.[2] && DEFAULT_NAME_TASKS.has(found[2]) ? taskName(found[2]) : undefined
  if (!found || !kind || found[2] !== context.task || !context.target) return null
  // ML-Quest は名前に使えない文字を _ にする
  const target = context.target.replace(/[^\p{L}\p{N}_-]+/gu, '_')
  return found[1] === target ? kind : null
}

/** 学習の実験の場所 (既定の名前/日付/時刻) */
const RUN = /^([\p{L}\p{N}_-]+)\/(\d{4}-\d{2}-\d{2})\/(\d{2})-(\d{2})-\d{2}$/u

/** 推論パッケージの画面に出す名前と, どう言い換えたか */
export interface BundleNaming {
  /** 画面に出す名前 */
  text: string
  /**
   * 言い換えの形. problem は「問題の名前 (分類)」, plain は「分類の推論パッケージ」(問題が分からない),
   * run は学習の日時を入れた名前, null は言い換えていない (元の名前のまま)
   */
  form: 'problem' | 'plain' | 'run' | null
}

/**
 * 推論パッケージの画面に出す名前. 既定の名前なら「問題の名前 (分類)」(問題が分からなければ
 * 「分類の推論パッケージ」) にし, 登録の名前の括弧の中の既定の名前と学習の日時は
 * 「2026/12/10 22:51 に学習した分類」にする. 既定の名前と見なさなければ (ユーザーが付けた名前など)
 * そのまま. 言い換えた所では, 元の名前を title に残す
 *
 * @param name - 推論パッケージの名前
 * @param context - 問題の名前, 目的の列, タスク
 * @returns 画面に出す名前と言い換えの形
 */
export function bundleNaming(
  name: string | null | undefined,
  context: NameContext = {},
): BundleNaming {
  if (!name) return { text: '', form: null }
  const kind = defaultKind(name, context)
  if (kind)
    return context.problem
      ? { text: `${context.problem} (${kind})`, form: 'problem' }
      : { text: `${kind}の推論パッケージ`, form: 'plain' }
  const run = RUN.exec(name)
  const runKind = run?.[1] ? defaultKind(run[1], context) : null
  // 日付は画面の他の日時 (formatTime) と同じく「/」でつなぐ
  if (run?.[2] && runKind)
    return {
      text: `${run[2].replaceAll('-', '/')} ${run[3]}:${run[4]} に学習した${runKind}`,
      form: 'run',
    }
  // 「問題の名前 (既定の名前/日付/時刻)」の括弧の中 (見なす条件は括弧の外が無いときと同じ)
  const wrapped = /^(.*\S)\s*\(([^()]+)\)$/.exec(name)
  if (wrapped?.[1] && wrapped[2] && RUN.test(wrapped[2])) {
    const inner = bundleNaming(wrapped[2], context)
    if (inner.form) return { text: `${wrapped[1]} (${inner.text})`, form: 'run' }
  }
  return { text: name, form: null }
}

/**
 * 推論パッケージの画面に出す名前 (bundleNaming の文だけ)
 *
 * @param name - 推論パッケージの名前
 * @param context - 問題の名前, 目的の列, タスク
 * @returns 画面に出す名前
 */
export function bundleLabel(name: string | null | undefined, context: NameContext = {}): string {
  return bundleNaming(name, context).text
}

/** 学習で見張る指標の分割 (指標の名前の / の前) のうち, 他の分割の名前で出すもの */
const MONITOR_SPLITS: Record<string, string> = {
  train_eval: 'train',
}

/**
 * 学習で見張った指標 (例 valid/loss) の画面に出す名前. 分かる名前なら「検証用の loss」にし,
 * 知らない名前はそのまま出す
 *
 * @param monitor - 指標の名前
 * @returns 画面に出す名前
 */
export function monitorLabel(monitor: string): string {
  const slash = monitor.lastIndexOf('/')
  const key = slash >= 0 ? monitor.slice(0, slash) : ''
  const splitKey = Object.hasOwn(MONITOR_SPLITS, key) ? MONITOR_SPLITS[key]! : key
  const splitLabel = splitName(splitKey)
  // 分割の名前の表に無いもの (読む前も) は名前を付けない
  const split = slash >= 0 && splitLabel !== splitKey ? splitLabel : undefined
  // 指標の名前は ML-Quest の表から引く (表に無いもの, 読む前も名前を付けない)
  const metricKey = monitor.slice(slash + 1)
  const metric = Object.hasOwn(getNames().metrics, metricKey) ? metricName(metricKey) : undefined
  if (!metric || (slash >= 0 && !split)) return monitor
  // 英字の名前 (loss など) は「の」との間に空白を置く (「検証用の loss」)
  return split ? `${split}の${/^[A-Za-z]/.test(metric) ? ' ' : ''}${metric}` : metric
}

/**
 * 種類の名前を画面の文で並べる (画面の文なので「、」でつなぐ. 全て数なら数の並びとして「, 」)
 *
 * @param classes - 種類の名前
 * @returns 並べた文
 */
export function classList(classes: string[]): string {
  const numeric = classes.every((value) => /^-?[0-9]+(\.[0-9]+)?$/.test(value.trim()))
  return classes.join(numeric ? ', ' : '、')
}

/** 予測と判断の表で, 結果の側に出す列の並び. 結論に関わる列を先に置き, 他の結果の列はこの後に置く */
const RESULT_ORDER = [
  'step',
  'target_time',
  'action',
  'prediction',
  'decision',
  'confidence',
  'actual',
  'label',
  'current_method',
  'level',
  'expected_cost',
  'point_expected_cost',
  'gain_if_acted',
  'expected_gain',
  'effect',
  'treated',
  'control',
  'rank',
  'learned',
]

/** 予測と判断の表の列の, 見出しのまとまり */
export interface RowColumnGroups {
  /** 行を特定する列 (行の位置, ID の列, 状態) */
  lead: string[]
  /** 結果の列 (行動, 予測, 判断, 信頼度, 実際, 種類ごとの確率など). 予測しなかった理由は最後 */
  result: string[]
  /**
   * 結果の列の後ろの列 (元の並び). inputsKnown なら入力の列だけ. input_columns を持たない古い結果では,
   * 予測と判断の列でない列を全て置き, 入力の列とは言い切れない
   */
  input: string[]
}

/**
 * 予測と判断の表の列を, 行を特定する列, 結果の列, 入力の列の順に分ける. 結論に関わる
 * 「行動」「予測」「判断」を横に送らずに見られるように, 識別の列のすぐ後に置く. 答え合わせの
 * 「実際」も結果の側に置き, 入力の列 (例えば当日の雨) と並べない. アプリが足した他の列 (異常の
 * 点数, 値段, 需要の発注の量など) も結果の側に置く
 *
 * @param columns - 行の列 (API の並び)
 * @param options - 入力の列とその一覧が結果にあるか, ID の列, 予測と判断の列, 判断と確率と理由の列を出すか
 * @returns まとまりごとの列
 */
export function rowColumnGroups(
  columns: string[],
  options: {
    /** ユーザーが入れたデータの列 (アプリが足す列と同じ名前でも入力の側に置く) */
    inputs: Set<string>
    /** 入力の列の一覧 (input_columns) が結果にあるか (無ければアプリが足した列を見分けられない) */
    inputsKnown: boolean
    /** 前処理で落ちて戻した ID の列 */
    ids: string[]
    /** アプリが足す予測と判断の列 */
    own: Set<string>
    /** 判断の列を出すか (列を出力しない結果は出さない) */
    decision: boolean
    /** 種類ごとの確率の列を出すか (種類が多ければ CSV だけ) */
    probabilities: boolean
    /** 予測しなかった理由の列を出すか (reasonShown. 省けば出す) */
    reason?: boolean
  },
): RowColumnGroups {
  const { inputs, ids } = options
  // アプリが足した列 (同じ名前の入力の列と ID の列は除く)
  const app = (name: string) => !inputs.has(name) && !ids.includes(name)
  const hidden = (name: string) =>
    app(name) &&
    ((name === 'decision' && !options.decision) ||
      (name === 'reason' && options.reason === false) ||
      (name.startsWith('p:') && !options.probabilities))
  // 行の位置の列は API がいつも足す (同じ名前の入力の列は「index (入力)」に変わる) ので先頭
  const lead = [
    ...columns.filter((name) => name === 'index'),
    ...columns.filter((name) => ids.includes(name) && name !== 'index'),
    ...columns.filter((name) => name === 'status' && app(name)),
  ]
  const free = (name: string) =>
    app(name) && !lead.includes(name) && !hidden(name) && !name.startsWith('p:')
  // 並びの決まった列, 種類ごとの確率, 他の予測と判断の列 (入力の列の一覧があれば, 他のアプリの
  // 列も), 理由の順
  const known = RESULT_ORDER.filter((name) => columns.includes(name) && free(name))
  const result = [
    ...known,
    ...columns.filter((name) => name.startsWith('p:') && app(name) && !hidden(name)),
    ...columns.filter(
      (name) =>
        free(name) &&
        !known.includes(name) &&
        name !== 'reason' &&
        (options.own.has(name) || options.inputsKnown),
    ),
    ...columns.filter((name) => name === 'reason' && free(name)),
  ]
  const input = columns.filter(
    (name) =>
      !lead.includes(name) && !result.includes(name) && !hidden(name) && !name.startsWith('p:'),
  )
  return { lead, result, input }
}
