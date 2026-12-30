import type { SolidShape } from '../api/types'
import { viewAxes, type CloudView } from './pointCloud'

/** 真ん中を原点に, 最も遠い頂点を 1 にそろえた立体 */
export interface PlacedSolid {
  /** 頂点の座標 (x, y, z の繰り返し) */
  coords: Float32Array
  /** 三角形ごとの頂点の番号 (3 つの繰り返し) */
  faces: Uint32Array
  /** 三角形ごとの, 外を向いた面の向き (x, y, z の繰り返し. 長さ 1) */
  normals: Float32Array
  closed: boolean
}

// 一番暗い面と一番明るい面の色 (赤, 緑, 青). 背景が明るくても暗くても見分けられる範囲にする
const DARK = [44, 66, 94] as const
const BRIGHT = [196, 212, 230] as const

// 光の来る向き (画面の右, 上, 手前). 左上の手前から当て, 隣り合う面の明るさに差を付ける
const LIGHT = [-0.36, 0.56, 0.75] as const

// 境目の画素が, 計算の丸めでどちらの三角形からも外れないようにする幅 (重みの大きさ)
const EDGE = 1e-4

type Vector = [number, number, number]

/** 立体を, 範囲の真ん中と大きさでそろえる */
export function placeSolid({ points, faces, closed }: SolidShape): PlacedSolid {
  const low = [Infinity, Infinity, Infinity]
  const high = [-Infinity, -Infinity, -Infinity]
  for (const point of points) {
    for (let axis = 0; axis < 3; axis += 1) {
      low[axis] = Math.min(low[axis]!, point[axis]!)
      high[axis] = Math.max(high[axis]!, point[axis]!)
    }
  }
  const coords = new Float32Array(points.length * 3)
  let radius = 0
  points.forEach((point, i) => {
    const place = point.map((value, axis) => value - (low[axis]! + high[axis]!) / 2)
    coords.set(place, i * 3)
    radius = Math.max(radius, Math.hypot(...place))
  })
  for (let i = 0; i < coords.length; i += 1) coords[i]! /= radius || 1
  const corners = new Uint32Array(faces.length * 3)
  const normals = new Float32Array(faces.length * 3)
  faces.forEach((face, i) => {
    corners.set(face, i * 3)
    const [a, b, c] = face.map((corner) => corner * 3) as [number, number, number]
    const [ux, uy, uz] = [0, 1, 2].map((axis) => coords[b + axis]! - coords[a + axis]!) as Vector
    const [vx, vy, vz] = [0, 1, 2].map((axis) => coords[c + axis]! - coords[a + axis]!) as Vector
    const normal = [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx]
    const length = Math.hypot(...normal) || 1
    normals.set(
      normal.map((value) => value / length),
      i * 3,
    )
  })
  return { coords, faces: corners, normals, closed }
}

/**
 * 今の向きから見た立体を, 画素 (赤, 緑, 青, 不透明さの繰り返し) に塗る. 立体の無い所は透明のままに
 * する
 *
 * canvas の塗りつぶしで三角形を並べると, 境目に背景の色の線が出る. 画素ごとに一番手前の面を選ぶと,
 * 線が出ず, 三角形を奥から並べ直さなくてよい
 */
export function paintSolid(
  { coords, faces, normals, closed }: PlacedSolid,
  view: CloudView,
  pixels: Uint8ClampedArray,
  width: number,
  height: number,
) {
  const scale = (Math.min(width, height) / 2) * 0.9 * view.zoom
  const { right, up, away } = viewAxes(view)

  // 頂点の, 画面の中の場所と奥行き
  const count = coords.length / 3
  const xs = new Float32Array(count)
  const ys = new Float32Array(count)
  const zs = new Float32Array(count)
  for (let i = 0; i < count; i += 1) {
    const x = coords[i * 3]!
    const y = coords[i * 3 + 1]!
    const z = coords[i * 3 + 2]!
    // 画素の真ん中を整数にする
    xs[i] = width / 2 + (right[0] * x + right[1] * y) * scale - 0.5
    ys[i] = height / 2 - (up[0] * x + up[1] * y + up[2] * z) * scale - 0.5
    zs[i] = away[0] * x + away[1] * y + away[2] * z
  }

  const depths = new Float32Array(width * height).fill(Infinity)
  for (let i = 0; i < faces.length; i += 3) {
    const nx = normals[i]!
    const ny = normals[i + 1]!
    const nz = normals[i + 2]!
    const facing = -(away[0] * nx + away[1] * ny + away[2] * nz)
    if (closed && facing <= 0) continue
    const a = faces[i]!
    const b = faces[i + 1]!
    const c = faces[i + 2]!
    const ax = xs[a]!
    const ay = ys[a]!
    const bx = xs[b]! - ax
    const by = ys[b]! - ay
    const cx = xs[c]! - ax
    const cy = ys[c]! - ay
    const area = bx * cy - by * cx
    if (area === 0) continue

    // 開いた面では裏側も見えるので, 裏からは裏向きの面として照らす
    const lit =
      (facing < 0 ? -1 : 1) *
      (LIGHT[0] * (right[0] * nx + right[1] * ny) +
        LIGHT[1] * (up[0] * nx + up[1] * ny + up[2] * nz) +
        LIGHT[2] * facing)
    const shade = Math.max(0, Math.min(1, lit))
    const red = DARK[0] + (BRIGHT[0] - DARK[0]) * shade
    const green = DARK[1] + (BRIGHT[1] - DARK[1]) * shade
    const blue = DARK[2] + (BRIGHT[2] - DARK[2]) * shade

    // 三角形の中の画素では, 頂点 b と c の重みと, 残りの a の重みが全て 0 以上になる
    const zb = zs[b]! - zs[a]!
    const zc = zs[c]! - zs[a]!
    const left = Math.max(0, Math.ceil(ax + Math.min(0, bx, cx)))
    const end = Math.min(width - 1, Math.floor(ax + Math.max(0, bx, cx)))
    const top = Math.max(0, Math.ceil(ay + Math.min(0, by, cy)))
    const bottom = Math.min(height - 1, Math.floor(ay + Math.max(0, by, cy)))
    for (let y = top; y <= bottom; y += 1) {
      for (let x = left; x <= end; x += 1) {
        const px = x - ax
        const py = y - ay
        const wb = (px * cy - py * cx) / area
        const wc = (bx * py - by * px) / area
        if (wb < -EDGE || wc < -EDGE || wb + wc > 1 + EDGE) continue
        const depth = zs[a]! + wb * zb + wc * zc
        const at = y * width + x
        if (depth >= depths[at]!) continue
        depths[at] = depth
        pixels[at * 4] = red
        pixels[at * 4 + 1] = green
        pixels[at * 4 + 2] = blue
        pixels[at * 4 + 3] = 255
      }
    }
  }
}
