import { useCallback, useMemo } from 'react'

import type { SolidShape } from '../../api/types'
import { paintSolid, placeSolid } from '../../lib/solidShape'
import { TurnableCanvas, type DrawView } from './TurnableCanvas'

/** 立体の回せる 3D の図. STL に書く面の三角形を, 面の向きで明るさを変えて塗る */
export function SolidView({ solid, label }: { solid: SolidShape; label: string }) {
  const placed = useMemo(() => placeSolid(solid), [solid])
  const draw = useCallback<DrawView>(
    (context, view) => {
      // 画素ごとに塗るので, 画面の画素の数に合わせる
      const { width, height } = context.canvas
      const image = context.createImageData(width, height)
      paintSolid(placed, view, image.data, width, height)
      context.putImageData(image, 0, 0)
    },
    [placed],
  )
  return <TurnableCanvas draw={draw} label={label} />
}
