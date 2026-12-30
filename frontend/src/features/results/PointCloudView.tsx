import { useEffect, useId, useMemo, useRef, useState } from 'react'

import {
  dotSize,
  placeCloud,
  START_VIEW,
  turnedCloud,
  turnView,
  zoomView,
  type CloudView,
} from '../../lib/pointCloud'

// 描く大きさ (CSS の画素)
const VIEW = { width: 640, height: 420 }

// 操作のキーと, 向きか拡大の変え方
const KEYS: Record<string, (view: CloudView) => CloudView> = {
  ArrowLeft: (view) => turnView(view, -0.1, 0),
  ArrowRight: (view) => turnView(view, 0.1, 0),
  ArrowUp: (view) => turnView(view, 0, -0.1),
  ArrowDown: (view) => turnView(view, 0, 0.1),
  '+': (view) => zoomView(view, 1.1),
  '=': (view) => zoomView(view, 1.1),
  '-': (view) => zoomView(view, 0.9),
  '0': () => START_VIEW,
}

/**
 * 点群の 3D の図 (ドラッグで回し, ホイールで拡大する. 点は高さで色付け)
 *
 * 操作のキーと見た目は, データの分析 (ML-Fathom) の点群の図とそろえる. 学習に使った点群と, 作った
 * 点群を同じ見方で比べられるように
 */
export function PointCloudView({ points, label }: { points: number[][]; label: string }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  const [view, setView] = useState(START_VIEW)
  const [width, setWidth] = useState(VIEW.width)
  const drag = useRef<{ x: number; y: number; id: number } | null>(null)
  const helpId = useId()
  const cloud = useMemo(() => placeCloud(points), [points])

  // 表示の幅に合わせて描く大きさを変える (狭い画面と高い画素密度)
  useEffect(() => {
    const element = canvas.current
    if (!element) return
    const observer = new ResizeObserver(([entry]) => {
      if (entry) setWidth(Math.max(1, Math.round(entry.contentRect.width)))
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  // ホイールの拡大で画面が動かないように, passive でない受け取りにする
  useEffect(() => {
    const element = canvas.current
    if (!element) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      setView((current) => zoomView(current, event.deltaY < 0 ? 1.1 : 0.9))
    }
    element.addEventListener('wheel', onWheel, { passive: false })
    return () => element.removeEventListener('wheel', onWheel)
  }, [])

  // 向き, 拡大, 大きさが変わったら, 次の描画の機会に描き直す. 背景は CSS の色なので, 表示の色を替え
  // ても描き直さなくてよい
  useEffect(() => {
    const element = canvas.current
    if (!element) return
    const frame = requestAnimationFrame(() => {
      const ratio = window.devicePixelRatio || 1
      const height = Math.round((width * VIEW.height) / VIEW.width)
      element.width = Math.round(width * ratio)
      element.height = Math.round(height * ratio)
      const context = element.getContext('2d')
      if (!context) return
      context.setTransform(ratio, 0, 0, ratio, 0, 0)
      const { xs, ys, order } = turnedCloud(cloud, view, width, height)
      const size = dotSize(order.length)
      let last = ''
      for (const i of order) {
        const color = cloud.colors[i]!
        if (color !== last) {
          context.fillStyle = color
          last = color
        }
        context.fillRect(xs[i]!, ys[i]!, size, size)
      }
    })
    return () => cancelAnimationFrame(frame)
  }, [cloud, view, width])

  const endDrag = () => {
    drag.current = null
  }
  return (
    <div>
      <canvas
        ref={canvas}
        role="img"
        aria-label={label}
        aria-describedby={helpId}
        tabIndex={0}
        style={{ aspectRatio: `${VIEW.width} / ${VIEW.height}` }}
        className="w-full max-w-[640px] cursor-grab touch-none rounded-lg border border-line bg-surface-2 focus-visible:ring-2 focus-visible:ring-accent focus-visible:outline-none"
        onPointerDown={(event) => {
          if (event.button !== 0) return
          drag.current = { x: event.clientX, y: event.clientY, id: event.pointerId }
          event.currentTarget.setPointerCapture(event.pointerId)
        }}
        onPointerMove={(event) => {
          const start = drag.current
          if (!start || start.id !== event.pointerId) return
          const dx = event.clientX - start.x
          const dy = event.clientY - start.y
          drag.current = { ...start, x: event.clientX, y: event.clientY }
          setView((current) => turnView(current, dx * 0.01, dy * 0.01))
        }}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onLostPointerCapture={endDrag}
        onKeyDown={(event) => {
          const change = KEYS[event.key]
          if (!change) return
          event.preventDefault()
          setView(change)
        }}
      />
      <p id={helpId} className="mt-1 text-xs text-ink-3">
        ドラッグか矢印キーで回し、ホイールか + と - で拡大、0 で元に戻す。点は高さ (z) で色付け。
      </p>
    </div>
  )
}
