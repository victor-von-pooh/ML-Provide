import { act, fireEvent, render, screen } from '@testing-library/react'

import { PointCloudView } from './PointCloudView'

const POINTS = [
  [0, 0, 0],
  [2, 0, 0],
  [0, 1, 0],
  [0, 0, 3],
]

// 描いた点の場所 (描き直すたびに空にする)
let drawn: number[][] = []

beforeEach(() => {
  drawn = []
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      disconnect() {}
    },
  )
  vi.stubGlobal('requestAnimationFrame', (draw: () => void) => {
    draw()
    return 1
  })
  vi.stubGlobal('cancelAnimationFrame', () => {})
  vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue({
    setTransform: () => {
      drawn = []
    },
    fillRect: (x: number, y: number) => drawn.push([x, y]),
  } as unknown as null)
})

afterEach(() => {
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
})

describe('点群の 3D の図', () => {
  it('矢印キーで回し、+ と - で拡大し、0 で元に戻す', () => {
    render(<PointCloudView points={POINTS} label="点群の散布図 (4 点)" />)
    const plot = screen.getByRole('img', { name: '点群の散布図 (4 点)' })
    expect(plot).toHaveAccessibleDescription(/ドラッグか矢印キーで回し/)
    const start = drawn
    expect(start).toHaveLength(4)
    for (const key of ['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', '+', '-']) {
      expect(fireEvent.keyDown(plot, { key })).toBe(false)
      expect(drawn).not.toEqual(start)
      fireEvent.keyDown(plot, { key: '0' })
      expect(drawn).toEqual(start)
    }
    // ほかのキーは, 画面の操作に残す
    expect(fireEvent.keyDown(plot, { key: 'Tab' })).toBe(true)
    expect(drawn).toEqual(start)
  })

  it('色を渡すと、高さで色付けした断りを出さない', () => {
    const tones = ['red', 'blue', 'green', 'gray']
    const { rerender } = render(<PointCloudView points={POINTS} label="点群" />)
    const plot = screen.getByRole('img', { name: '点群' })
    expect(plot).toHaveAccessibleDescription(/点は高さ \(z\) で色付け。/)
    rerender(<PointCloudView points={POINTS} label="点群" tones={tones} />)
    expect(plot).not.toHaveAccessibleDescription(/高さ/)
    expect(drawn).toHaveLength(4)
  })

  it('ドラッグしている間だけ回り、ホイールで拡大する', () => {
    HTMLElement.prototype.setPointerCapture ??= () => {}
    render(<PointCloudView points={POINTS} label="点群" />)
    const plot = screen.getByRole('img', { name: '点群' })
    const start = drawn
    fireEvent.pointerMove(plot, { pointerId: 1, clientX: 50, clientY: 20 })
    expect(drawn).toEqual(start)
    fireEvent.pointerDown(plot, { pointerId: 1, button: 0, clientX: 0, clientY: 0 })
    fireEvent.pointerMove(plot, { pointerId: 1, clientX: 50, clientY: 20 })
    const turned = drawn
    expect(turned).not.toEqual(start)
    fireEvent.pointerUp(plot, { pointerId: 1 })
    fireEvent.pointerMove(plot, { pointerId: 1, clientX: 90, clientY: 90 })
    expect(drawn).toEqual(turned)
    act(() => {
      expect(fireEvent.wheel(plot, { deltaY: -100 })).toBe(false)
    })
    expect(drawn).not.toEqual(turned)
  })
})
