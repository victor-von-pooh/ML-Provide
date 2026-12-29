import { useEffect, useRef } from 'react'

/** RGBA の画素をキャンバスに描く (間引いた絵を大きく見せる) */
export function PixelCanvas({
  pixels,
  label,
}: {
  pixels: { width: number; height: number; data: Uint8ClampedArray }
  label: string
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current
    // テストの環境など, 描けない場合は何もしない
    const context = canvas?.getContext?.('2d')
    if (!canvas || !context || pixels.width === 0) return
    canvas.width = pixels.width
    canvas.height = pixels.height
    const image = context.createImageData(pixels.width, pixels.height)
    image.data.set(pixels.data)
    context.putImageData(image, 0, 0)
  }, [pixels])
  const scale = Math.max(1, Math.floor(320 / Math.max(pixels.width, pixels.height, 1)))
  return (
    <canvas
      ref={ref}
      role="img"
      aria-label={label}
      className="border border-line [image-rendering:pixelated]"
      style={{ width: pixels.width * scale, height: pixels.height * scale }}
    />
  )
}
