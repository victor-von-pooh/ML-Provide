import type { GraphPicture, PicturedGraph } from '../api/types'
import { rampColors } from '../components/array-view-utils'

/** 図の 1 点の場所 (図の左上からの %) */
export interface Spot {
  left: number
  top: number
}

/** 図の長さ (px) で表した位置や向き */
export interface Point {
  x: number
  y: number
}

/** 図の中の, 名前のある場所 */
export interface NamedSpot extends Spot {
  name: string
}

/** 図の中の 1 つの頂点 (side は, 名前を書く向き. 右を 0 とした時計回りのラジアン) */
export interface DrawnNode extends NamedSpot {
  side: number
}

/** 図の中の 1 本の辺 (shift は, 同じ 2 つの頂点を結ぶ辺が重ならないように線をずらす量 (px)) */
export interface DrawnEdge {
  start: NamedSpot
  end: NamedSpot
  shift: Point
}

/** 描く順に並べる前の図. 両端のどちらかが頂点の表に無い辺は null */
export interface Drawing {
  /** 図の横に対する縦の長さ */
  ratio: number
  nodes: DrawnNode[]
  edges: (DrawnEdge | null)[]
}

/** 図の中の頂点か辺 (index は頂点か辺の順) */
export interface Mark {
  part: 'nodes' | 'edges'
  index: number
}

/**
 * 値の見せ方.
 *
 * - chosen: 0 か 1 だけの値. 1 の所を太く濃くし, 0 の所を細い灰色にする
 * - steps: 何種類かの整数. 種類ごとに濃さを変え, 凡例に全ての値を並べる
 * - amount: ほかの数. low から high までを 1 色の濃淡にする
 */
export type Look =
  | { kind: 'chosen' }
  | { kind: 'steps'; steps: number[] }
  | { kind: 'amount'; low: number; high: number }

/** 濃淡の色 (値の小さい方から. ダークは, 値が大きいほど明るくなる) */
const COLORS = rampColors('values', false).map(
  (light, level) => `light-dark(${light}, ${rampColors('values', true)[level] ?? light})`,
)

/** 濃淡の段の数 */
export const LEVELS = COLORS.length

/** 図の横に対する縦の長さの下限と上限 */
const FLATTEST = 0.25
const TALLEST = 0.8

/** 同じ 2 つの頂点を結ぶ辺を離す幅 (px) */
const LANE = 7

/** 頂点と辺に合わせたとみなす近さ (px. 丸や線より広くして, 合わせやすくする) */
const NODE_REACH = 13
const EDGE_REACH = 9

/** 名前を書く向き (度). 線の無い側のうち, 先にあるものを選ぶ */
const SIDES = [90, 270, 0, 180, 45, 135, 315, 225]

/** 名前と線が重ならない角度の開き (度) */
const CLEAR = 50

/** 横に長い名前が図からはみ出す, 左右の端の幅 (%) */
const MARGIN = 12

/** 濃淡の段の色 */
export const levelColor = (level: number): string => COLORS[level] ?? 'var(--text-3)'

/** 1 つの列の値の見せ方 (全てのグラフで同じ. 値が 1 つも無ければ null) */
export function valueLook(graphs: PicturedGraph[], column: string): Look | null {
  const values = graphs
    .flatMap((graph) => graph.values[column] ?? [])
    .filter((value) => value !== null)
  if (values.length === 0) return null
  const kinds = [...new Set(values)].sort((one, other) => one - other)
  if (kinds.every((value) => value === 0 || value === 1)) return { kind: 'chosen' }
  if (kinds.length <= LEVELS && kinds.every(Number.isInteger)) {
    return { kind: 'steps', steps: kinds }
  }
  const [low, high] = [kinds[0] ?? 0, kinds[kinds.length - 1] ?? 0]
  // 計算の端数で 0 にならなかった値 (1e-25 など) は, 範囲の端を 0 と書く
  const tiny = (high - low) * 1e-6
  const rounded = (value: number) => (Math.abs(value) < tiny ? 0 : value)
  return { kind: 'amount', low: rounded(low), high: rounded(high) }
}

/** 値の濃さの段 (0 から LEVELS - 1) */
export function levelOf(look: Look, value: number): number {
  const last = LEVELS - 1
  if (look.kind === 'chosen') return value * last
  if (look.kind === 'steps') {
    const { steps } = look
    return steps.length > 1
      ? Math.round((steps.indexOf(value) * last) / (steps.length - 1))
      : Math.round(last / 2)
  }
  const { low, high } = look
  if (high === low) return last
  return Math.min(last, Math.max(0, Math.floor(((value - low) / (high - low)) * LEVELS)))
}

/** 頂点の置き場所を, 網の形をゆがめずに, 図の枠いっぱいに広げる */
function drawNodes({ names, x, y }: GraphPicture): { ratio: number; nodes: NamedSpot[] } {
  const width = Math.max(...x)
  const height = Math.max(...y)
  const ratio = width > 0 ? Math.min(TALLEST, Math.max(FLATTEST, height / width)) : TALLEST
  // 横と縦の, 先に枠いっぱいになる方で大きさを決める
  const scale = Math.min(100 / Math.max(width, 1e-9), (100 * ratio) / Math.max(height, 1e-9))
  const nodes = names.map((name, index) => ({
    name: name ?? '名前の無い頂点',
    left: 50 + ((x[index] ?? 0) - width / 2) * scale,
    top: 50 + (((y[index] ?? 0) - height / 2) * scale) / ratio,
  }))
  return { ratio, nodes }
}

/** 頂点の名前を書く向きを, つながる線の向き (度) から決める. 線の無い側が無ければ, 一番空いた側 */
function nameSide(left: number, lines: number[]): number {
  const open = SIDES.filter((side) => {
    const across = Math.cos((side * Math.PI) / 180)
    return !(left < MARGIN && across < -0.1) && !(left > 100 - MARGIN && across > 0.1)
  })
  const rooms = open.map((side) =>
    // 2 つの向きの開き (0 から 180)
    Math.min(180, ...lines.map((line) => Math.abs(((side - line + 540) % 360) - 180))),
  )
  const clear = rooms.findIndex((room) => room >= CLEAR)
  const best = clear >= 0 ? clear : rooms.indexOf(Math.max(...rooms))
  return ((open[best] ?? 90) * Math.PI) / 180
}

/** 図の頂点と辺の, 描く場所を決める */
export function drawPicture(picture: GraphPicture): Drawing {
  const { ratio, nodes: spots } = drawNodes(picture)
  const pairs = picture.from.map((start, index) => {
    const ends = [start, picture.to[index] ?? null].filter((end) => end !== null)
    return ends.length === 2 ? ends.sort((one, other) => one - other).join(' ') : null
  })
  const counts = new Map<string, number>()
  for (const pair of pairs) if (pair !== null) counts.set(pair, (counts.get(pair) ?? 0) + 1)
  const used = new Map<string, number>()
  const edges = pairs.map((pair, index) => {
    const start = spots[picture.from[index] ?? -1]
    const end = spots[picture.to[index] ?? -1]
    if (pair === null || !start || !end) return null
    const lane = used.get(pair) ?? 0
    used.set(pair, lane + 1)
    const apart = (lane - ((counts.get(pair) ?? 1) - 1) / 2) * LANE
    // 行きと帰りの辺を反対側へずらすために, 番号の小さい頂点から大きい頂点への向きで測る
    const turned = (picture.from[index] ?? 0) > (picture.to[index] ?? 0) ? -1 : 1
    const across = (end.left - start.left) * turned
    const down = (end.top - start.top) * ratio * turned
    const far = Math.hypot(across, down) || 1
    return { start, end, shift: { x: (-down / far) * apart, y: (across / far) * apart } }
  })
  const lines = new Map<NamedSpot, number[]>(spots.map((spot) => [spot, []]))
  for (const edge of edges) {
    if (!edge) continue
    const { start, end } = edge
    const angle = (Math.atan2((end.top - start.top) * ratio, end.left - start.left) * 180) / Math.PI
    // 自分に戻る辺の輪は, 頂点の上に描く
    lines.get(start)?.push(start === end ? 270 : angle)
    lines.get(end)?.push(start === end ? 270 : angle + 180)
  }
  const nodes = spots.map((spot) => ({ ...spot, side: nameSide(spot.left, lines.get(spot) ?? []) }))
  return { ratio, nodes, edges }
}

/** 点から線分までの近さ */
function lineDistance(point: Point, start: Point, end: Point): number {
  const across = end.x - start.x
  const down = end.y - start.y
  const long = across ** 2 + down ** 2
  const along = long > 0 ? ((point.x - start.x) * across + (point.y - start.y) * down) / long : 0
  const share = Math.min(1, Math.max(0, along))
  return Math.hypot(point.x - start.x - share * across, point.y - start.y - share * down)
}

/** 一番近いものの番号 (reach より遠ければ null) */
function nearestIndex(distances: number[], reach: number): number | null {
  const least = distances.reduce((best, each) => Math.min(best, each), Infinity)
  return least <= reach ? distances.indexOf(least) : null
}

/** 図の中の位置 (px) に一番近い頂点か辺 (近くに無ければ null. 頂点を先に選ぶ) */
export function nearestMark(
  { nodes, edges }: Drawing,
  size: { width: number; height: number },
  point: Point,
): Mark | null {
  const placed = ({ left, top }: Spot, shift: Point = { x: 0, y: 0 }): Point => ({
    x: (left / 100) * size.width + shift.x,
    y: (top / 100) * size.height + shift.y,
  })
  const node = nearestIndex(
    nodes.map((each) => {
      const at = placed(each)
      return Math.hypot(point.x - at.x, point.y - at.y)
    }),
    NODE_REACH,
  )
  if (node !== null) return { part: 'nodes', index: node }
  const edge = nearestIndex(
    edges.map((each) =>
      each
        ? lineDistance(point, placed(each.start, each.shift), placed(each.end, each.shift))
        : Infinity,
    ),
    EDGE_REACH,
  )
  return edge === null ? null : { part: 'edges', index: edge }
}

/** 合わせた頂点か辺の名前 (辺は「A から B」) と, 吹き出しを出す場所 */
export function markNote({ nodes, edges }: Drawing, { part, index }: Mark): NamedSpot | null {
  if (part === 'nodes') return nodes[index] ?? null
  const edge = edges[index]
  return edge
    ? {
        name: `${edge.start.name} から ${edge.end.name}`,
        left: (edge.start.left + edge.end.left) / 2,
        top: (edge.start.top + edge.end.top) / 2,
      }
    : null
}
