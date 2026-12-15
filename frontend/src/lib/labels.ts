/**
 * 画面に出す名前 (バックエンドの `/api/names` が返す表)
 *
 * 名前は値を決めているライブラリが持つ. タスク, 指標, 役割は ML-Quest, データの種類と
 * 項目の種類, 正解の出どころ, 安全上の制約の結果は ML-EDA, 推論パッケージの出力の形と分割は ML-Inference が持つ.
 * 画面は名前の表を持たず, 起動のときに 1 回読んだ表から引く.
 * 読み込む前と, 表に無いキーは, キーをそのまま出す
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
  /** 安全上の制約の結果の名前 (キーは方策の推論の 1 回ごとの status) */
  guards: Record<string, string>
  /** 正解の出どころの名前 (キーは target.origin.type と task.yaml の出どころ) */
  origins: Record<string, string>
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
  guards: {},
  origins: {},
}

let current: Names = EMPTY
const listeners = new Set<() => void>()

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
    guards: isTable(next.guards) ? next.guards : {},
    origins: isTable(next.origins) ? next.origins : {},
  }
  for (const listener of listeners) listener()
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

/** 推論パッケージの種類のうち, タスクと同じ名前のもの (タスクの名前で出す) */
const TASK_KINDS = new Set(['anomaly', 'uplift', 'price', 'demand', 'group', 'rank'])

/** 推論パッケージの種類がタスクの名前で出すものか */
export function isTaskKind(kind: string): boolean {
  return TASK_KINDS.has(kind)
}

/**
 * ML-Inference にしかない推論パッケージの種類 (データの種類でもタスクでもない) の名前
 *
 * ML-Inference が名前を返すようになるまで, このアプリが持つ
 */
const BUNDLE_KINDS: Readonly<Record<string, string>> = {
  items: 'ファイルの組',
  noise: 'ノイズだけ',
  ready: '既製のモデル',
}

/** 推論パッケージの種類の名前 (タスクと同じ名前の種類はタスクの名前, 他はデータの種類の名前) */
export function kindName(kind: string): string {
  if (TASK_KINDS.has(kind)) return taskName(kind)
  if (Object.hasOwn(BUNDLE_KINDS, kind)) return BUNDLE_KINDS[kind]!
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
