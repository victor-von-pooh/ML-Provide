/**
 * 画面に出すタスク, 指標, データの種類の名前 (バックエンドの `/api/names` が返す表)
 *
 * 名前は値を決めているライブラリが持つ (タスクと指標は ML-Quest, データの種類は ML-EDA). 画面は
 * 名前の表を持たず, 起動のときに 1 回読んだ表から引く. 読み込む前と, 表に無いキーは, キーを
 * そのまま出す
 */
export interface Names {
  /** タスクの名前 (キーは推論パッケージの task と, タスクに当たる種類) */
  tasks: Record<string, string>
  /** 指標の名前 (キーは評価の指標の名前) */
  metrics: Record<string, string>
  /** データの種類の名前 (キーは推論パッケージの kind) */
  kinds: Record<string, string>
}

/** 読み込む前の空の表 */
const EMPTY: Names = { tasks: {}, metrics: {}, kinds: {} }

let current: Names = EMPTY
const listeners = new Set<() => void>()

/** 読んだ名前の表を置き, 描き直しを通知する (欠けた表は空のまま) */
export function setNames(next: Partial<Names>): void {
  current = { ...EMPTY, ...next }
  for (const listener of listeners) listener()
}

/** 今の名前の表 (useSyncExternalStore で描き直すため, 置き直すまで同じもの) */
export function getNames(): Names {
  return current
}

/** 名前の表が置き直されたときに呼ぶ関数を足す (戻り値で外す) */
export function subscribeNames(listener: () => void): () => void {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

/** 表からキーの名前を引く (表に無いキーと Object の持つ名前はキーのまま) */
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

/** 推論パッケージの種類のうち, タスクに当たるもの (タスクの名前で出す) */
const TASK_KINDS = new Set(['anomaly', 'uplift', 'price', 'demand', 'group', 'rank'])

/** 推論パッケージの種類がタスクに当たるか */
export function isTaskKind(kind: string): boolean {
  return TASK_KINDS.has(kind)
}

/**
 * 推論パッケージの種類のうち, ML-Inference に固有のもの (データの種類でもタスクでもない) の名前
 *
 * ML-Inference が名前を返すようになるまで, このアプリが持つ
 */
const BUNDLE_KINDS: Readonly<Record<string, string>> = {
  items: 'ファイルの組',
  noise: 'ノイズだけ',
  ready: '既製のモデル',
}

/** 推論パッケージの種類の名前 (タスクに当たる種類はタスクの名前, 他はデータの種類の名前) */
export function kindName(kind: string): string {
  if (TASK_KINDS.has(kind)) return taskName(kind)
  if (Object.hasOwn(BUNDLE_KINDS, kind)) return BUNDLE_KINDS[kind]!
  return lookup(current.kinds, kind)
}
