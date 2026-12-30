/** 3D の図の向きと拡大 */
export interface CloudView {
  /** 左右の回転 (ラジアン). 増やすと, 手前の点が右に動く */
  yaw: number
  /** 上下の回転 (ラジアン). 増やすと, 手前の点が下に動き, 上の面が見える */
  pitch: number
  zoom: number
}

/** 真ん中を原点に, 最も遠い点を 1 にそろえた座標 (x, y, z の繰り返し) と, 点ごとの色 */
export interface PlacedCloud {
  coords: Float32Array
  colors: string[]
}

/** 初めの向き (少し斜め上から見る) */
export const START_VIEW: CloudView = { yaw: 0.6, pitch: 0.4, zoom: 1 }

// 上下の回転の上限 (真上と真下で裏返らないように)
const PITCH_LIMIT = 1.5

// 拡大の範囲
const ZOOM_RANGE = [0.2, 8] as const

/** 向きを回す (上下は上限まで) */
export function turnView(view: CloudView, yaw: number, pitch: number): CloudView {
  return {
    ...view,
    yaw: view.yaw + yaw,
    pitch: Math.max(-PITCH_LIMIT, Math.min(PITCH_LIMIT, view.pitch + pitch)),
  }
}

/** 拡大する (範囲に収める) */
export function zoomView(view: CloudView, times: number): CloudView {
  const zoom = Math.max(ZOOM_RANGE[0], Math.min(ZOOM_RANGE[1], view.zoom * times))
  return { ...view, zoom }
}

/** 今の向きから見た, 画面の右, 上, 奥にあたる, 元の座標での向き (長さ 1) */
export function viewAxes({ yaw, pitch }: CloudView) {
  const [cy, sy] = [Math.cos(yaw), Math.sin(yaw)]
  const [cp, sp] = [Math.cos(pitch), Math.sin(pitch)]
  return {
    right: [cy, -sy, 0] as const,
    up: [sp * sy, sp * cy, cp] as const,
    away: [cp * sy, cp * cy, -sp] as const,
  }
}

/** 値の無い点の色 (ライトでもダークでも, 地と値の色の両方から見分けられる灰) */
export const MISSING_TONE = 'hsl(0 0% 60%)'

/** 0 から 1 の位置の色 (小さい方から青, 緑, 赤) */
export const toneAt = (t: number) => `hsl(${Math.round(220 - 200 * t)} 70% 50%)`

/** 範囲の中の値の色 (範囲の幅が 0 なら真ん中) */
export const toneOf = (value: number, low: number, high: number) =>
  toneAt(high > low ? (value - low) / (high - low) : 0.5)

// 種類の番号の色 (番号の小さい順). 値の無い点と紛れるので, 灰は使わない
const NUMBER_TONES = ['#2563eb', '#dc2626', '#16a34a', '#d97706', '#9333ea', '#0891b2', '#db2777']

/** 種類の番号の色. 用意した色より番号が多ければ, 色相を大きくずらしながら足す */
export function numberTone(label: number): string {
  const known = NUMBER_TONES[label]
  if (known) return known
  const hue = Math.round((((label * 137.5) % 360) + 360) % 360)
  return `hsl(${hue} 65% ${label % 2 ? 38 : 58}%)`
}

/**
 * 点を真ん中と大きさでそろえる (点は x, y, z を持つこと)
 *
 * @param points - 点の座標
 * @param tones - 点ごとの色 (省くと, 高さ (z) で青から赤の色を付ける)
 */
export function placeCloud(points: number[][], tones?: string[]): PlacedCloud {
  const count = points.length
  const center = [0, 0, 0]
  for (const point of points) {
    for (let axis = 0; axis < 3; axis += 1) center[axis]! += point[axis]! / count
  }
  const coords = new Float32Array(count * 3)
  let radius = 0
  let low = Infinity
  let high = -Infinity
  points.forEach((point, i) => {
    const [x, y, z] = [0, 1, 2].map((axis) => point[axis]! - center[axis]!) as [
      number,
      number,
      number,
    ]
    coords.set([x, y, z], i * 3)
    radius = Math.max(radius, Math.hypot(x, y, z))
    low = Math.min(low, z)
    high = Math.max(high, z)
  })
  const scale = radius || 1
  for (let i = 0; i < coords.length; i += 1) coords[i]! /= scale
  const colors = tones ?? points.map((point) => toneOf(point[2]! - center[2]!, low, high))
  return { coords, colors }
}

/** 回した後の, 図の中の場所と, 描く順 (奥の点から) */
export function turnedCloud(
  { coords }: PlacedCloud,
  view: CloudView,
  width: number,
  height: number,
): { xs: Float32Array; ys: Float32Array; order: Uint32Array } {
  const count = coords.length / 3
  const scale = (Math.min(width, height) / 2) * 0.9 * view.zoom
  const { right, up, away } = viewAxes(view)
  const xs = new Float32Array(count)
  const ys = new Float32Array(count)
  const depths = new Float32Array(count)
  const order = new Uint32Array(count)
  for (let i = 0; i < count; i += 1) {
    const x = coords[i * 3]!
    const y = coords[i * 3 + 1]!
    const z = coords[i * 3 + 2]!
    xs[i] = width / 2 + (right[0] * x + right[1] * y) * scale
    ys[i] = height / 2 - (up[0] * x + up[1] * y + up[2] * z) * scale
    depths[i] = away[0] * x + away[1] * y + away[2] * z
    order[i] = i
  }
  order.sort((a, b) => depths[b]! - depths[a]!)
  return { xs, ys, order }
}

/**
 * 点の 1 辺 (画素). 多いほど小さくして, 重なりを減らす
 *
 * @param count - 点の数
 * @param toned - 値で色分けするか (色を読めるように大きくする)
 */
export function dotSize(count: number, toned = false): number {
  if (toned) return count > 20000 ? 1.5 : count > 5000 ? 2 : count > 2000 ? 3 : 4
  return count > 20000 ? 1 : count > 5000 ? 1.5 : 2
}
