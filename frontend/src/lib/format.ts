/** 大きな数を 1.2K のように短くする */
export function formatCount(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return '-'
  const abs = Math.abs(value)
  if (abs >= 1e9) return `${(value / 1e9).toFixed(1)}B`
  if (abs >= 1e6) return `${(value / 1e6).toFixed(1)}M`
  if (abs >= 1e4) return `${(value / 1e3).toFixed(1)}K`
  return value.toLocaleString()
}

/** 数を見やすい桁で表す */
export function formatNumber(value: unknown): string {
  if (value === null || value === undefined) return '-'
  if (typeof value !== 'number') return String(value)
  if (Number.isInteger(value)) return value.toLocaleString()
  const abs = Math.abs(value)
  if (abs !== 0 && (abs < 1e-3 || abs >= 1e6)) return value.toExponential(3)
  return value.toLocaleString(undefined, { maximumFractionDigits: 4 })
}

// 日付と時刻の書式 (作るのが重いので 1 回だけ作る)
const TIME_FORMAT = new Intl.DateTimeFormat('ja-JP', { dateStyle: 'short', timeStyle: 'short' })

/** ISO 8601 の時刻を, 手元の日付と時刻で (読めなければそのまま) */
export function formatTime(value: string | null | undefined): string {
  if (!value) return ''
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return TIME_FORMAT.format(date)
}

// 秒まで出す日付と時刻の書式 (同じ分の時刻が並ぶときに見分けるため)
const SECOND_FORMAT = new Intl.DateTimeFormat('ja-JP', { dateStyle: 'short', timeStyle: 'medium' })

/** ISO 8601 の時刻を, 手元の日付と秒までの時刻で (読めなければそのまま) */
export function formatSeconds(value: string | null | undefined): string {
  if (!value) return ''
  const date = new Date(value)
  if (Number.isNaN(date.getTime())) return value
  return SECOND_FORMAT.format(date)
}

/** バイト数を KB, MB にする */
export function formatBytes(value: number | null | undefined): string {
  if (value === null || value === undefined) return '-'
  if (value >= 1 << 30) return `${(value / (1 << 30)).toFixed(1)} GB`
  if (value >= 1 << 20) return `${(value / (1 << 20)).toFixed(1)} MB`
  if (value >= 1 << 10) return `${(value / (1 << 10)).toFixed(1)} KB`
  return `${value} B`
}

/** 割合を % にする */
export function formatPercent(value: number | null | undefined, digits = 1): string {
  if (value === null || value === undefined) return '-'
  return `${(value * 100).toFixed(digits)}%`
}

/** 秒の間隔を, 日, 時間, 分, 秒の分かりやすい形にする */
export function formatInterval(seconds: number | null | undefined): string {
  if (!seconds) return '-'
  const units: [number, string][] = [
    [86400 * 365, '年'],
    [86400 * 30, 'か月'],
    [86400 * 7, '週'],
    [86400, '日'],
    [3600, '時間'],
    [60, '分'],
    [1, '秒'],
  ]
  for (const [size, name] of units) {
    if (seconds >= size && Math.abs(seconds / size - Math.round(seconds / size)) < 0.01) {
      return `${Math.round(seconds / size)} ${name}`
    }
  }
  return `${seconds} 秒`
}

/** 列の型の日本語の名前 */
export const TYPE_LABELS: Record<string, string> = {
  numeric: '数値',
  categorical: 'カテゴリ',
  boolean: '2 値',
  datetime: '日時',
  text: '文',
  id: 'ID',
  constant: '定数',
  empty: '空',
  other: 'その他',
}

/** データの種類の日本語の名前 */
export const KIND_LABELS: Record<string, string> = {
  table: '表',
  timeseries: '時系列',
  image: '画像',
  text: '文',
  pointcloud: '点群',
  audio: '音声',
  items: 'ファイルの組',
  noise: 'ノイズだけ',
  ready: '既製のモデル',
  rank: '並べる (ユーザーとアイテム)',
  group: 'グループ分け',
  anomaly: '異常スコア',
  uplift: '効果の見積もり',
  price: '価格の最適化',
  demand: '需要の予測と発注',
}

/** タスクの日本語の名前 */
export const TASK_LABELS: Record<string, string> = {
  classification: '分類',
  regression: '回帰',
  forecasting: '予測 (時系列)',
  none: '決めない',
}

/** 予測の値を見やすくする (大きな値は整数, 確率は小数 3 桁) */
export function formatValue(value: unknown, probability = false): string {
  if (typeof value !== 'number') return formatNumber(value)
  if (probability) return value.toFixed(3)
  if (Math.abs(value) >= 1000) return value.toLocaleString(undefined, { maximumFractionDigits: 0 })
  return formatNumber(value)
}

/**
 * ホームの下を ~ にした短いパス. 全体のパスは title などで見せる
 *
 * ホームはサーバー (backend) が動いているユーザーのホームで, `/api/info` の `home` から受け取る.
 * まだ受け取っていないか受け取れないとき (home が無い) は, 間違って縮めないよう全体のパスのまま
 */
export function shortPath(path: string | null | undefined, home?: string | null): string {
  if (!path) return ''
  if (!home || home === '/') return path
  const root = home.endsWith('/') ? home.slice(0, -1) : home
  if (path === root) return '~'
  if (path.startsWith(`${root}/`)) return `~${path.slice(root.length)}`
  return path
}

/**
 * 文の中のホームの下のパスを ~ にした文 (結果の出どころの文など, 値を分けられない文のため)
 *
 * 文の中の, 空白や括弧の直後から始まるホームのパスだけを縮める. home が無ければそのまま返す
 */
export function shortPathsIn(text: string | null | undefined, home?: string | null): string {
  if (!text) return ''
  if (!home || home === '/') return text
  const root = (home.endsWith('/') ? home.slice(0, -1) : home).replace(
    /[.*+?^${}()|[\]\\]/g,
    '\\$&',
  )
  const pattern = new RegExp(`(^|[\\s(「"'])${root}(?=/|$|[\\s)」"'])`, 'g')
  return text.replace(pattern, (_, head: string) => `${head}~`)
}

/**
 * 2 つの語をつなぐ (英数字との間だけ空白を入れる. バックエンドの result_names.join_words と同じ)
 *
 * @param left - 前の語
 * @param right - 後の語
 * @returns つないだ文 (「pressure を」「気温を」)
 */
export function joinWords(left: string, right: string): string {
  const ascii = /[\x21-\x7e]/
  const spaced = ascii.test(left.slice(-1)) || ascii.test(right.slice(0, 1))
  return spaced ? `${left} ${right}` : `${left}${right}`
}

/**
 * 指標の値を ML-Dashboard の formatMetric と同じ形にする (学習・評価の画面と結論の画面で, 同じ列の
 * 値を同じ文字で出すため. バックエンドの briefs.metric_text も同じ形)
 */
export function formatMetric(value: number | null | undefined): string {
  if (value == null || !Number.isFinite(value)) return '-'
  if (value === 0) return '0'
  const abs = Math.abs(value)
  if (abs >= 1e5 || abs < 1e-3) return value.toExponential(3)
  if (Number.isInteger(value)) return String(value)
  if (abs >= 100) return value.toFixed(1)
  return value.toPrecision(4).replace(/\.?0+$/, '')
}
