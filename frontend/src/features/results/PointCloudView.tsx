import { useCallback, useMemo } from 'react'

import { dotSize, placeCloud, turnedCloud } from '../../lib/pointCloud'
import { TurnableCanvas, type DrawView } from './TurnableCanvas'

/**
 * 点群の回せる 3D の図 (点の色 tones が無ければ, 高さで色付け)
 *
 * 見た目は, データの分析 (ML-Fathom) の点群の図とそろえる. 学習に使った点群と, 作った点群を同じ見方で
 * 比べられるように
 */
export function PointCloudView({
  points,
  label,
  tones,
}: {
  points: number[][]
  label: string
  /** 点ごとの色 (中身が変わったときだけ作り直すこと) */
  tones?: string[]
}) {
  const cloud = useMemo(() => placeCloud(points, tones), [points, tones])
  const toned = tones !== undefined
  const draw = useCallback<DrawView>(
    (context, view, width, height) => {
      const { xs, ys, order } = turnedCloud(cloud, view, width, height)
      const size = dotSize(order.length, toned)
      let last = ''
      for (const i of order) {
        const color = cloud.colors[i]!
        if (color !== last) {
          context.fillStyle = color
          last = color
        }
        context.fillRect(xs[i]!, ys[i]!, size, size)
      }
    },
    [cloud, toned],
  )
  const note = tones ? undefined : '点は高さ (z) で色付け。'
  return <TurnableCanvas draw={draw} label={label} note={note} />
}
