import type { SolidShape } from '../api/types'
import { START_VIEW, type CloudView } from './pointCloud'
import { paintSolid, placeSolid } from './solidShape'

const [WIDTH, HEIGHT] = [90, 70]

/** 1 つの面を小さな四角に分け, 三角形にする (corner から u と v の向きに広がる. 表は u x v の向き) */
function sheet(corner: number[], u: number[], v: number[], parts = 6) {
  const points: number[][] = []
  const faces: number[][] = []
  for (let i = 0; i <= parts; i += 1) {
    for (let j = 0; j <= parts; j += 1) {
      points.push(corner.map((value, axis) => value + (u[axis]! * i + v[axis]! * j) / parts))
    }
  }
  for (let i = 0; i < parts; i += 1) {
    for (let j = 0; j < parts; j += 1) {
      const a = i * (parts + 1) + j
      faces.push([a, a + parts + 1, a + parts + 2], [a, a + parts + 2, a + 1])
    }
  }
  return { points, faces }
}

/** 面を 1 つの立体にまとめる */
function joined(sheets: ReturnType<typeof sheet>[], closed: boolean): SolidShape {
  const points: number[][] = []
  const faces: number[][] = []
  for (const each of sheets) {
    faces.push(...each.faces.map((face) => face.map((corner) => corner + points.length)))
    points.push(...each.points)
  }
  return { points, faces, closed, coarse: false }
}

/** 横 x, 奥 y, 高さ z の直方体 */
function box(x: number, y: number, z: number) {
  const [i, j, k] = [
    [x, 0, 0],
    [0, y, 0],
    [0, 0, z],
  ] as [number[], number[], number[]]
  return joined(
    [
      sheet([0, 0, 0], j, i),
      sheet([0, 0, z], i, j),
      sheet([0, 0, 0], i, k),
      sheet([0, y, 0], k, i),
      sheet([0, 0, 0], k, j),
      sheet([x, 0, 0], j, k),
    ],
    true,
  )
}

/** 塗った画素の明るさ (塗っていなければ 0) を, 上の行から並べる */
function painted(solid: SolidShape, view: CloudView) {
  const pixels = new Uint8ClampedArray(WIDTH * HEIGHT * 4)
  paintSolid(placeSolid(solid), view, pixels, WIDTH, HEIGHT)
  return Array.from({ length: HEIGHT }, (_, y) =>
    Array.from({ length: WIDTH }, (_, x) => {
      const at = (y * WIDTH + x) * 4
      return pixels[at + 3] === 255 ? pixels[at]! : 0
    }),
  )
}

describe('立体の 3D の図の計算', () => {
  it('どの向きから見ても、面の間に塗り残しが無い', () => {
    for (let turn = 0; turn < 12; turn += 1) {
      const view = { yaw: turn * 0.53, pitch: -1.5 + turn * 0.27, zoom: 1 + (turn % 3) * 0.4 }
      for (const row of painted(box(3, 2, 1), view)) {
        // 出っ張りだけの形なので, どの行も 1 続きに塗られる
        const seen = row.flatMap((value, x) => (value > 0 ? [x] : []))
        if (seen.length > 0) expect(seen.length).toBe(seen.at(-1)! - seen[0]! + 1)
      }
    }
  })

  it('初めは斜め上から見て、上の面と 2 つの横の面を違う明るさで塗る', () => {
    const shades = new Set(painted(box(3, 2, 1), START_VIEW).flat())
    shades.delete(0)
    expect(shades.size).toBe(3)
    // 上の面が一番明るく, 図の上の方にある
    const rows = painted(box(3, 2, 1), START_VIEW)
    const first = rows.find((row) => row.some((value) => value > 0))!
    expect(Math.max(...first)).toBe(Math.max(...shades))
    // 下の面だけの立体は, 上からは見えない
    const floor = joined([sheet([0, 0, 0], [0, 1, 0], [1, 0, 0])], true)
    expect(Math.max(...painted(floor, START_VIEW).flat())).toBe(0)
    expect(Math.max(...painted(floor, { ...START_VIEW, pitch: -0.4 }).flat())).toBeGreaterThan(0)
  })

  it('貫通した穴の向こうは塗らず、手前の面が奥の面を隠す', () => {
    // 真ん中が空いた枠 (4 枚の板) を真上から見る
    const above = { yaw: 0, pitch: 1.5, zoom: 1 }
    const strips = [
      [0, 0, 3, 1],
      [0, 2, 3, 1],
      [0, 1, 1, 1],
      [2, 1, 1, 1],
    ] as [number, number, number, number][]
    const frame = joined(
      strips.map(([x, y, w, h]) => sheet([x, y, 0], [w, 0, 0], [0, h, 0])),
      false,
    )
    const rows = painted(frame, above)
    const middle = rows[HEIGHT / 2]!
    expect(middle[WIDTH / 2]).toBe(0)
    expect(middle[WIDTH / 2 - 16]).toBeGreaterThan(0)
    expect(middle[WIDTH / 2 + 16]).toBeGreaterThan(0)

    // 三角形を渡す順によらず, 手前の斜めの面だけが見える
    const near = sheet([0, 0, 1], [1, 0, 0.5], [0, 1, 0])
    const far = sheet([0, 0, 0], [1, 0, 0], [0, 1, 0])
    const views = [joined([near, far], false), joined([far, near], false)].map((solid) =>
      painted(solid, above),
    )
    expect(views[0]).toEqual(views[1])
    expect(views[0]![HEIGHT / 2]![WIDTH / 2]).not.toBe(middle[WIDTH / 2 - 16])
  })

  it('開いた面は裏からも見える', () => {
    const open = joined([sheet([0, 0, 0], [0, 1, 0], [1, 0, 0])], false)
    expect(Math.max(...painted(open, START_VIEW).flat())).toBeGreaterThan(0)
  })
})
