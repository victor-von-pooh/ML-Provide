import {
  dotSize,
  MISSING_TONE,
  numberTone,
  placeCloud,
  START_VIEW,
  turnedCloud,
  toneOf,
  turnView,
  viewAxes,
  zoomView,
  type CloudView,
} from './pointCloud'

// 縦に長い箱の 8 つの角 (中心は原点からずらす)
const BOX = [0, 2].flatMap((x) => [0, 2].flatMap((y) => [0, 6].map((z) => [10 + x, y, z])))

/** 図の中の点の場所の, 横と縦の広がり */
function spread(points: number[][], yaw: number, pitch: number) {
  const view = { yaw, pitch, zoom: 1 }
  const { xs, ys } = turnedCloud(placeCloud(points), view, 200, 200)
  return [xs, ys].map((values) => Math.max(...values) - Math.min(...values)) as [number, number]
}

describe('点群の 3D の図の計算', () => {
  it('真ん中を原点に、最も遠い点を 1 にそろえ、低い点を青、高い点を赤にする', () => {
    const { coords, colors } = placeCloud(BOX)
    for (const axis of [0, 1, 2]) {
      const values = Array.from(coords).filter((_, i) => i % 3 === axis)
      expect(values.reduce((sum, value) => sum + value, 0)).toBeCloseTo(0, 5)
    }
    expect(Math.hypot(coords[0]!, coords[1]!, coords[2]!)).toBeCloseTo(1, 5)
    expect(colors.slice(0, 2)).toEqual(['hsl(220 70% 50%)', 'hsl(20 70% 50%)'])
  })

  it('点が 1 つか、全て同じ場所でも、場所と色を数で返す', () => {
    const { coords, colors } = placeCloud([[3, 3, 3]])
    expect(Array.from(coords)).toEqual([0, 0, 0])
    expect(colors).toEqual(['hsl(120 70% 50%)'])
    expect(placeCloud([]).colors).toEqual([])
  })

  it('点ごとの色を渡すと、高さの色の代わりに使う', () => {
    const tones = BOX.map((_, i) => numberTone(i))
    expect(placeCloud(BOX, tones).colors).toBe(tones)
  })

  it('値の色は小さい方から青、緑、赤で、幅の無い範囲では真ん中の色にする', () => {
    expect([2, 3, 4].map((value) => toneOf(value, 2, 4))).toEqual([
      'hsl(220 70% 50%)',
      'hsl(120 70% 50%)',
      'hsl(20 70% 50%)',
    ])
    expect(toneOf(7, 7, 7)).toBe('hsl(120 70% 50%)')
  })

  it('種類の番号の色は、番号ごとに違い、値の無い点の灰色と重ならない', () => {
    const tones = Array.from({ length: 50 }, (_, i) => numberTone(i - 1))
    expect(new Set(tones).size).toBe(50)
    expect(tones).not.toContain(MISSING_TONE)
  })

  it('横から見ると縦に長く、真上に近い所から見ると縦と横が近くなる', () => {
    const [wide, tall] = spread(BOX, 0, 0)
    expect(tall / wide).toBeCloseTo(3, 4)
    const [, seen] = spread(BOX, 0, 1.5)
    expect(seen / wide).toBeLessThan(1.3)
    // 45 度回すと, 箱の幅は対角線の長さになる
    expect(spread(BOX, Math.PI / 4, 0)[0] / wide).toBeCloseTo(Math.SQRT2, 4)
  })

  it('奥の点から描き、上下は裏返らない所で止め、拡大は範囲に収める', () => {
    const cloud = placeCloud([
      [0, -1, 0],
      [0, 1, 0],
    ])
    const { order } = turnedCloud(cloud, { yaw: 0, pitch: 0, zoom: 1 }, 100, 100)
    expect(Array.from(order)).toEqual([1, 0])
    expect(turnView(START_VIEW, 0, 9).pitch).toBe(1.5)
    expect(turnView(START_VIEW, 0, -9).pitch).toBe(-1.5)
    expect(zoomView(START_VIEW, 1000).zoom).toBe(8)
    expect(zoomView(START_VIEW, 0.001).zoom).toBe(0.2)
  })

  it('初めは斜め上から見て、上の点が下の点より手前にある', () => {
    const cloud = placeCloud([
      [0, 0, 1],
      [0, 0, -1],
    ])
    const { ys, order } = turnedCloud(cloud, START_VIEW, 100, 100)
    expect(Array.from(order)).toEqual([1, 0])
    expect(ys[0]).toBeLessThan(ys[1]!)
  })

  it('手前の点は、ドラッグした指と同じ向きに動く', () => {
    // 初めの向きで一番手前になる点
    const { away } = viewAxes(START_VIEW)
    const cloud = placeCloud([away.map((value) => -value), [...away]])
    const place = (view: CloudView) => {
      const { xs, ys, order } = turnedCloud(cloud, view, 100, 100)
      expect(order[1]).toBe(0)
      return [xs[0]!, ys[0]!] as const
    }
    const [x, y] = place(START_VIEW)
    // 指を右へ動かすと右に, 下へ動かすと下に動く (画面の縦は下が正)
    expect(place(turnView(START_VIEW, 0.1, 0))[0]).toBeGreaterThan(x + 1)
    expect(place(turnView(START_VIEW, 0, 0.1))[1]).toBeGreaterThan(y + 1)
  })

  it('点が多いほど小さく描く', () => {
    const counts = [512, 2001, 5001, 20001]
    expect(counts.map((count) => dotSize(count))).toEqual([2, 2, 1.5, 1])
    // 値で色分けする図では, 色を読めるように大きくする
    expect(counts.map((count) => dotSize(count, true))).toEqual([4, 3, 2, 1.5])
  })
})
