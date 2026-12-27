/**
 * 画面に出す名前 (バックエンドの `/api/names` が返す表)
 *
 * 名前は値を決めているライブラリが持つ. タスク, 指標 (名前と意味の文), 役割, 学習の評価の判定, 意思決定の欄と型,
 * 効果の見積もりと群の安定性の設定, 学習の評価の名前と列の名前は ML-Quest, データの種類と
 * 項目の種類, 正解の出どころ, 安全上の制約の結果, 読み込みの設定, 前処理の引数は ML-EDA, 推論パッケージの出力の形と分割と種類, 異常の度合いの決め方,
 * 方策の外れたときの動き, 群の割り当ての表は ML-Inference, この結果の判定はこのアプリの
 * バックエンド (verdict_names.py) が持つ.
 * 画面は名前の表を持たず, 起動のときに 1 回読んだ表から引く.
 * 読み込む前と, 表に無いキーは, キーをそのまま出す. 読み込めなかったときは, 画面に 1 か所だけ通知を出す.
 * 選択肢の値 (役割と出力の形) は名前と別に下の ROLE_KEYS と FORM_KEYS で持ち, 表が空でもキーのまま選べる
 */
export interface Names {
  /** タスクの名前 (キーは推論パッケージの task と, タスクと同じ名前の種類) */
  tasks: Record<string, string>
  /** 指標の名前 (キーは評価の指標の名前) */
  metrics: Record<string, string>
  /** データの種類の名前 (キーは推論パッケージの kind) */
  kinds: Record<string, string>
  /** 項目の種類の名前 (キーはバージョン 2 のデータセットの entries の kind) */
  entries: Record<string, string>
  /** 役割の名前 (キーは推論パッケージの role. 並びは選択肢の並び) */
  roles: Record<string, string>
  /** 出力の形の名前 (キーは推論パッケージの output.form. 並びは選択肢の並び) */
  forms: Record<string, string>
  /** 分割の名前 (キーは評価と予測誤差の記録の split) */
  splits: Record<string, string>
  /** 推論パッケージの種類のうち, データの種類にもタスクにも無いものの名前 (キーは推論パッケージの kind) */
  bundle_kinds: Record<string, string>
  /** 安全上の制約の結果の名前 (キーは方策の推論の 1 回ごとの status) */
  guards: Record<string, string>
  /** 正解の出どころの名前 (キーは target.origin.type と task.yaml の出どころ) */
  origins: Record<string, string>
  /** 異常の度合いの決め方の名前 (キーは推論パッケージの anomaly.score) */
  scores: Record<string, string>
  /** この結果の判定のラベル (キーは要約の level) */
  verdicts: Record<string, string>
  /** 理由の文の頭の判定の言葉 (キーは要約の level. 灰の unknown は頭を持たない) */
  verdict_heads: Record<string, string>
  /** 理由の箇条書きの見出し (キーは要約の level) */
  reason_headings: Record<string, string>
  /** 学習の評価の判定のバッジの語 (「良い」など. キーは判定の level) */
  level_badges: Record<string, string>
  /** 意思決定の欄の名前 (キーは意思決定の項目) */
  decision_fields: Record<string, string>
  /** 意思決定の型ごとに名前の変わる欄 (型から, 欄と名前の表への表) */
  decision_type_fields: Record<string, Record<string, string>>
  /** 意思決定の欄の選んで書く値の名前 (キーは effect_kind と effect_goal の値) */
  decision_options: Record<string, string>
  /** 意思決定の型の名前 (キーは意思決定の type) */
  decision_types: Record<string, string>
  /** 効果の決め方の名前 (キーは推論パッケージの learner) */
  learners: Record<string, string>
  /** 効果の見積もりの結果の種類の名前 (キーは推論パッケージの outcome) */
  outcomes: Record<string, string>
  /** 効果の単位 (キーは効果の見積もりの結果の種類) */
  effect_units: Record<string, string>
  /** 群の安定性の数え方の名前 (キーは stability の method) */
  stabilities: Record<string, string>
  /** 方策の外れたときの動きの名前 (キーは guards.fallback.kind) */
  fallbacks: Record<string, string>
  /** 群の割り当ての表の, 元の列でない列の名前 (キーは列の名前) */
  cluster_columns: Record<string, string>
  /** 群の割り当ての表の状態の名前 (キーは status の列の値) */
  cluster_statuses: Record<string, string>
  /** 学習の評価の種類の名前 (キーは分割を除いた評価の名前) */
  evaluation_titles: Record<string, string>
  /** 学習の評価の種類ごとの列の名前 (種類から, 列と名前の表への表) */
  evaluation_columns: Record<string, Record<string, string>>
  /**
   * 名前がデータで決まる列 (数値の配列の 1 件ごとの誤差の rmse:<チャンネル> など) の, 評価の種類ごとの
   * 名前の始まりと画面の名前 (ML-Quest の COLUMN_PREFIX_NAMES. {name} に始まりの後ろの名前を入れる)
   */
  column_prefixes: Record<string, Record<string, string>>
  /** 読み込みの設定の名前 (キーは読み方の項目. sep, encoding など) */
  options: Record<string, string>
  /** 前処理の引数の名前 (キーは ML-EDA の前処理の引数. horizon など) */
  params: Record<string, string>
  /** 指標の向き (ML-Quest の metric_better. キーは METRICS の値, 別名, METRIC_EXTRA_BETTER の指標. 値は higher か lower) */
  metric_better: Record<string, string>
  /** 指標の意味の文 (ML-Quest の metric_note. キーは指標の名前) */
  metric_notes: Record<string, string>
}

/** 読み込む前の空の表 */
const EMPTY: Names = {
  tasks: {},
  metrics: {},
  kinds: {},
  entries: {},
  roles: {},
  forms: {},
  splits: {},
  bundle_kinds: {},
  guards: {},
  origins: {},
  scores: {},
  verdicts: {},
  verdict_heads: {},
  reason_headings: {},
  level_badges: {},
  decision_fields: {},
  decision_type_fields: {},
  decision_options: {},
  decision_types: {},
  learners: {},
  outcomes: {},
  effect_units: {},
  stabilities: {},
  fallbacks: {},
  cluster_columns: {},
  cluster_statuses: {},
  evaluation_titles: {},
  evaluation_columns: {},
  column_prefixes: {},
  options: {},
  params: {},
  metric_better: {},
  metric_notes: {},
}

let current: Names = EMPTY
let failed = false
const listeners = new Set<() => void>()

/**
 * 役割の選択肢の値 (選択肢の並び. ML-Quest の ROLES と同じ値)
 *
 * 名前の表を読めなくても選べるように, 値だけをここに持つ. 名前は roleName で引く.
 * テストが names.json の roles の並び (推論パッケージの役割に無いものを除く) と同じかを確かめる
 */
export const ROLE_KEYS: readonly string[] = ['predict', 'generate', 'rank', 'group', 'effect']

/**
 * 出力の形の選択肢の値 (選択肢の並び. ML-Inference の FORMS と同じ値)
 *
 * 名前の表を読めなくても選べるように, 値だけをここに持つ. 名前は formName で引く.
 * テストが names.json の forms の並び (推論パッケージを作れない, 名前だけを決めた形を除く) と
 * 同じかを確かめる
 */
export const FORM_KEYS: readonly string[] = [
  'class',
  'value',
  'distribution',
  'mask',
  'point_cloud',
  'vector',
  'text',
  'image',
  'table',
  'ranking',
  'cluster',
  'effect',
  'position',
  'segments',
  'audio',
  'array',
]

/** 普通のオブジェクトか (null, 配列, 文字などは表として使わない) */
function isTable(value: unknown): value is Record<string, string> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** 読んだ名前の表を置き, 描き直しを通知する (欠けた表と, 普通のオブジェクトでない表は空のまま) */
export function setNames(next: Partial<Record<keyof Names, unknown>>): void {
  current = {
    tasks: isTable(next.tasks) ? next.tasks : {},
    metrics: isTable(next.metrics) ? next.metrics : {},
    kinds: isTable(next.kinds) ? next.kinds : {},
    entries: isTable(next.entries) ? next.entries : {},
    roles: isTable(next.roles) ? next.roles : {},
    forms: isTable(next.forms) ? next.forms : {},
    splits: isTable(next.splits) ? next.splits : {},
    bundle_kinds: isTable(next.bundle_kinds) ? next.bundle_kinds : {},
    guards: isTable(next.guards) ? next.guards : {},
    origins: isTable(next.origins) ? next.origins : {},
    scores: isTable(next.scores) ? next.scores : {},
    verdicts: isTable(next.verdicts) ? next.verdicts : {},
    verdict_heads: isTable(next.verdict_heads) ? next.verdict_heads : {},
    reason_headings: isTable(next.reason_headings) ? next.reason_headings : {},
    level_badges: isTable(next.level_badges) ? next.level_badges : {},
    decision_fields: isTable(next.decision_fields) ? next.decision_fields : {},
    decision_type_fields: isTable(next.decision_type_fields)
      ? (next.decision_type_fields as unknown as Record<string, Record<string, string>>)
      : {},
    decision_options: isTable(next.decision_options) ? next.decision_options : {},
    decision_types: isTable(next.decision_types) ? next.decision_types : {},
    learners: isTable(next.learners) ? next.learners : {},
    outcomes: isTable(next.outcomes) ? next.outcomes : {},
    effect_units: isTable(next.effect_units) ? next.effect_units : {},
    stabilities: isTable(next.stabilities) ? next.stabilities : {},
    fallbacks: isTable(next.fallbacks) ? next.fallbacks : {},
    cluster_columns: isTable(next.cluster_columns) ? next.cluster_columns : {},
    cluster_statuses: isTable(next.cluster_statuses) ? next.cluster_statuses : {},
    evaluation_titles: isTable(next.evaluation_titles) ? next.evaluation_titles : {},
    evaluation_columns: isTable(next.evaluation_columns)
      ? (next.evaluation_columns as unknown as Record<string, Record<string, string>>)
      : {},
    column_prefixes: isTable(next.column_prefixes)
      ? (next.column_prefixes as unknown as Record<string, Record<string, string>>)
      : {},
    options: isTable(next.options) ? next.options : {},
    params: isTable(next.params) ? next.params : {},
    metric_better: isTable(next.metric_better) ? next.metric_better : {},
    metric_notes: isTable(next.metric_notes) ? next.metric_notes : {},
  }
  failed = false
  for (const listener of listeners) listener()
}

/** 名前の表を読み込めなかったことを置き, 描き直しを通知する (表は前のまま) */
export function setNamesFailed(): void {
  failed = true
  for (const listener of listeners) listener()
}

/** 名前の表を読み込めなかったか */
export function namesFailed(): boolean {
  return failed
}

/** 今の名前の表 (useSyncExternalStore が変化を判定できるように, 置き直すまで同じオブジェクトを返す) */
export function getNames(): Names {
  return current
}

/** 名前の表が置き直されたときに呼ぶ関数を登録する (戻り値の関数を呼ぶと登録を解除する) */
export function subscribeNames(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

/** 表からキーに対応する名前を引く (表に無いキーと, toString など Object が持つプロパティ名は, キーのまま返す) */
function lookup(table: Record<string, string>, key: string): string {
  return Object.hasOwn(table, key) ? table[key]! : key
}

/** タスクの名前 */
export function taskName(task: string): string {
  return lookup(current.tasks, task)
}

/** 指標の名前 */
export function metricName(metric: string): string {
  return lookup(current.metrics, metric)
}

/**
 * 指標の意味の文 (ML-Quest の表の文. 名前と一緒に出す). 表を読み込む前と, 表に文の無い指標は
 * null (キーを意味の文として出さないため)
 */
export function metricNote(metric: string): string | null {
  return Object.hasOwn(current.metric_notes, metric) ? current.metric_notes[metric]! : null
}

/**
 * 指標の向きの語 (「大きいほど良い」か「小さいほど良い」. 表の better から決める). 表の意味の文は
 * 向きを書かないので, 画面が名前の横に添える. 表を読み込む前と, 表に向きの無い指標は null
 */
export function metricBetterText(metric: string): string | null {
  const better = Object.hasOwn(current.metric_better, metric)
    ? current.metric_better[metric]
    : undefined
  if (better === 'higher') return '大きいほど良い'
  if (better === 'lower') return '小さいほど良い'
  return null
}

/** 役割の名前 (推論パッケージの role) */
export function roleName(role: string): string {
  return lookup(current.roles, role)
}

/** 出力の形の名前 (推論パッケージの output.form) */
export function formName(form: string): string {
  return lookup(current.forms, form)
}

/** 正解の出どころの名前 */
export function originName(value: string): string {
  return lookup(current.origins, value)
}

/** 安全上の制約の結果の名前 */
export function guardName(value: string): string {
  return lookup(current.guards, value)
}

/** 分割の名前 */
export function splitName(value: string): string {
  return lookup(current.splits, value)
}

/** 異常の度合いの決め方の名前 (推論パッケージの anomaly.score) */
export function scoreName(value: string): string {
  return lookup(current.scores, value)
}

/** この結果の判定のラベル (「この結果: 良い」など. キーは要約の level) */
export function verdictName(level: string): string {
  return lookup(current.verdicts, level)
}

/**
 * 理由の文の頭の判定の言葉 (「当てになる」など. キーは要約の level).
 * 灰 (unknown) の理由の文は頭の言葉を持たないので null
 */
export function verdictHead(level: string): string | null {
  if (level === 'unknown') return null
  return lookup(current.verdict_heads, level)
}

/** 理由の箇条書きの見出し (「当てにできる理由」など. キーは要約の level) */
export function reasonsHeading(level: string): string {
  return lookup(current.reason_headings, level)
}

/** 学習の評価の判定のバッジの語 (「良い」など. キーは判定の level) */
export function levelBadge(level: string): string {
  return lookup(current.level_badges, level)
}

/**
 * 意思決定の欄の名前 (ML-Quest の decision_field_name と同じ引き方).
 * 型で名前の変わる欄は型の名前, 効果は渡し方の名前 (既定は防げる割合), 他は欄の名前
 *
 * @param type - 意思決定の型
 * @param field - 欄 (意思決定の項目)
 * @param effectKind - 効果の渡し方 (effect_kind. 無ければ防げる割合)
 * @returns 欄の名前 (表に無い欄はキーのまま)
 */
export function decisionFieldName(type: string, field: string, effectKind?: unknown): string {
  const typed = Object.hasOwn(current.decision_type_fields, type)
    ? current.decision_type_fields[type]
    : undefined
  if (isTable(typed) && Object.hasOwn(typed, field)) return String(typed[field])
  if (field === 'effect') {
    const kind = typeof effectKind === 'string' && effectKind ? effectKind : 'share'
    if (Object.hasOwn(current.decision_options, kind)) return current.decision_options[kind]!
  }
  return plainDecisionFieldName(field)
}

/** 意思決定の欄の, 型と渡し方で変わる前の名前 (効果は「行動の効果」) */
export function plainDecisionFieldName(field: string): string {
  return lookup(current.decision_fields, field)
}

/** 意思決定の欄の選んで書く値の名前 (効果の渡し方と効果の向き) */
export function decisionOptionName(value: string): string {
  return lookup(current.decision_options, value)
}

/** 意思決定の型の名前 (「量を決める」など. キーは意思決定の type) */
export function decisionTypeName(type: string): string {
  return lookup(current.decision_types, type)
}

/** 効果の決め方の名前 (T-learner など. キーは推論パッケージの learner) */
export function learnerName(learner: string): string {
  return lookup(current.learners, learner)
}

/** 効果の見積もりの結果の種類の名前 (キーは推論パッケージの outcome) */
export function outcomeName(outcome: string): string {
  return lookup(current.outcomes, outcome)
}

/** 効果の単位 (確率の差など. 表に無い種類は null) */
export function effectUnit(outcome: string): string | null {
  return Object.hasOwn(current.effect_units, outcome) ? current.effect_units[outcome]! : null
}

/** 群の安定性の数え方の名前 (キーは stability の method) */
export function stabilityName(method: string): string {
  return lookup(current.stabilities, method)
}

/** 方策の外れたときの動きの名前 (キーは guards.fallback.kind) */
export function fallbackName(kind: string): string {
  return lookup(current.fallbacks, kind)
}

/** 群の割り当ての表の, 元の列でない列の名前の表 */
export function clusterColumnNames(): Record<string, string> {
  return current.cluster_columns
}

/** 群の割り当ての表の状態の名前の表 */
export function clusterStatusNames(): Record<string, string> {
  return current.cluster_statuses
}

/** 学習の評価の種類の名前 (「異常スコアの分布」など. キーは分割を除いた評価の名前) */
export function evaluationTitle(kind: string): string {
  return lookup(current.evaluation_titles, kind)
}

/**
 * 学習の評価の列の名前 (ML-Quest の EVALUATION_COLUMN_NAMES. 同じ列が評価で別の意味になるので
 * 種類ごとに引く)
 *
 * @param kind - 評価の種類 (分割を除いた評価の名前)
 * @param column - 列の名前
 * @returns 列の画面の名前 (表に無い列はキーのまま)
 */
export function evaluationColumnName(kind: string, column: string): string {
  const columns = Object.hasOwn(current.evaluation_columns, kind)
    ? current.evaluation_columns[kind]
    : undefined
  if (isTable(columns) && Object.hasOwn(columns, column)) return String(columns[column])
  // 名前がデータで決まる列 (rmse:<チャンネル> など) は, 名前の始まりから引く
  const heads = Object.hasOwn(current.column_prefixes, kind)
    ? current.column_prefixes[kind]
    : undefined
  for (const [head, text] of Object.entries(isTable(heads) ? heads : {})) {
    // 値をそのまま渡すと, 名前の中の $ が置き換えの記号に読まれるので関数で渡す
    if (column.startsWith(head) && column.length > head.length)
      return String(text).replace('{name}', () => column.slice(head.length))
  }
  return column
}

/** 読み込みの設定の名前 (「区切り文字」など. キーは読み方の項目) */
export function optionName(key: string): string {
  return lookup(current.options, key)
}

/** 前処理の引数の名前 (「何期先」など. キーは ML-EDA の前処理の引数) */
export function paramName(key: string): string {
  return lookup(current.params, key)
}

/** 推論パッケージの種類のうち, タスクと同じ名前のもの (タスクの名前で出す) */
const TASK_KINDS = new Set(['anomaly', 'uplift', 'price', 'demand', 'group', 'rank'])

/** 推論パッケージの種類がタスクの名前で出すものか */
export function isTaskKind(kind: string): boolean {
  return TASK_KINDS.has(kind)
}

/**
 * 推論パッケージの種類の名前. タスクと同じ名前の種類はタスクの名前, ML-Inference にしかない種類
 * (items, noise, ready) は ML-Inference の名前 (bundle_kinds), 他はデータの種類の名前
 */
export function kindName(kind: string): string {
  if (TASK_KINDS.has(kind)) return taskName(kind)
  if (Object.hasOwn(current.bundle_kinds, kind)) return current.bundle_kinds[kind]!
  return lookup(current.kinds, kind)
}

/** 項目の種類の名前 (バージョン 2 のデータセットの entries の kind) */
export function entryName(kind: string): string {
  return lookup(current.entries, kind)
}

/**
 * ML-Inference にしかない正解の種類 (項目の種類に無いもの) の名前
 *
 * 列を予測する推論パッケージの正解 `column` だけ. ML-Inference が名前を返すようになるまで,
 * このアプリが持つ
 */
const TARGET_ONLY_KINDS: Readonly<Record<string, string>> = {
  column: '表の列',
}

/** 推論パッケージの正解の種類の名前 (項目の種類の名前を先に引き, 無ければ ML-Inference だけの種類) */
export function targetKindName(kind: string): string {
  if (Object.hasOwn(current.entries, kind)) return current.entries[kind]!
  if (Object.hasOwn(TARGET_ONLY_KINDS, kind)) return TARGET_ONLY_KINDS[kind]!
  return kind
}
