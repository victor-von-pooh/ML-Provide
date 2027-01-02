/**
 * 数値の配列を描く部品. 空間が 1 次元の配列は線で, 2 次元は濃淡と目盛りで描き, 3 次元以上は
 * 切り口を選ぶスライダーを付ける. チャンネルが複数あれば切り替える.
 *
 * ML-Studio の parts/array-view.tsx が正で, 使うアプリ (データの分析と推論の段階) は
 * frontend/src/components/array-view.tsx にコピーして使う (コピーを直さない. 変えるときは
 * 正を直してからコピーし直す). 部品でない型と関数は array-view-utils.ts に置く.
 *
 * 部品は値を持たず, バックエンドが返す切り口 (ArrayViewData) を描くだけにする. チャンネルと
 * 切り口を変えたときは onSelect で知らせ, 呼ぶ側が新しい切り口を取り直して渡す.
 */
import clsx from 'clsx'
import { useEffect, useId, useRef, useState, type KeyboardEvent, type PointerEvent } from 'react'

import {
  ARRAY_SIDE_LIMIT,
  axisNames,
  axisTicks,
  cellIndex,
  clampSlice,
  colorize,
  crossesTurn,
  dataRange,
  formatArrayValue,
  gradientCss,
  gridRows,
  positionIn,
  rangeLabels,
  shapeText,
  sharedRanges,
  sliceSizes,
  symmetricRange,
  thinStride,
  viewTone,
  type ArrayCell,
  type ArrayTone,
  type ArrayViewData,
  type ValueRange,
} from './array-view-utils'

/** 選んだチャンネルと切り口 */
export interface ArraySelection {
  channel: number
  slice: number[]
}

/** チャンネルを切り替えるボタンで並べる数の上限 (これを超えたら選ぶ欄にする) */
const CHANNEL_BUTTONS = 6

/** ダークモードか (html の class を見て, 切り替えに合わせて描き直す) */
function useDark(): boolean {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains('dark'))
  useEffect(() => {
    const root = document.documentElement
    const observer = new MutationObserver(() => setDark(root.classList.contains('dark')))
    observer.observe(root, { attributes: true, attributeFilter: ['class'] })
    return () => observer.disconnect()
  }, [])
  return dark
}

/** 濃淡の読み方の案内 (ポインターとキーボードで位置を動かして値を読む) */
const HINT = 'ポインターか矢印キーで、位置の値を見られます。'

/** 見せる値が全て無いか */
function allMissing(rows: ArrayCell[][]): boolean {
  return rows.every((row) => row.every((value) => value === null))
}

/** 色の範囲の端の値の並び (濃淡の色の目盛りの横に出す文字) */
function BarLabels({ range, tone }: { range: ValueRange; tone: ArrayTone }) {
  const ends = rangeLabels(range, tone)
  return (
    <div className="relative w-14 text-[11px] leading-none tabular-nums text-ink-3">
      <span className="absolute top-0 left-0">{ends.max}</span>
      {tone !== 'values' && <span className="absolute top-1/2 left-0 -translate-y-1/2">0</span>}
      <span className="absolute bottom-0 left-0">{ends.min}</span>
    </div>
  )
}

/** 2 次元の濃淡 (キャンバスに 1 値 1 画素で描き, 拡大してもぼかさない) */
function GridPlot({
  rows,
  shape,
  range,
  tone,
  label,
}: {
  rows: ArrayCell[][]
  shape: number[]
  range: ValueRange
  tone: ArrayTone
  label: string
}) {
  const id = useId()
  const dark = useDark()
  const canvas = useRef<HTMLCanvasElement>(null)
  const [cursor, setCursor] = useState<{ row: number; col: number } | null>(null)
  const height = rows.length
  const width = rows[0]?.length ?? 0
  // 間引いた配列は表示の 1 マスが元の何個ぶんか (間引いていなければ 1)
  const stride = thinStride(
    [height, width],
    [shape[shape.length - 2] ?? height, shape[shape.length - 1] ?? width],
  )

  // 値か色の範囲が変わるたびに描き直す (キャンバスを使えない環境では描かない)
  const { min, max } = range
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    const image = context.createImageData(width, height)
    image.data.set(colorize(rows, { min, max }, tone, dark))
    context.putImageData(image, 0, 0)
  }, [rows, min, max, tone, dark, width, height])

  /** ポインターの位置を, 濃淡の何行何列かにする */
  const onPointer = (event: PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    if (box.width === 0 || box.height === 0) return
    setCursor({
      row: cellIndex((event.clientY - box.top) / box.height, height),
      col: cellIndex((event.clientX - box.left) / box.width, width),
    })
  }

  /** 矢印キーで 1 つずつ (Shift を押すと 5 つずつ) 動かす */
  const onKey = (event: KeyboardEvent<HTMLDivElement>) => {
    const moves: Record<string, [number, number]> = {
      ArrowUp: [-1, 0],
      ArrowDown: [1, 0],
      ArrowLeft: [0, -1],
      ArrowRight: [0, 1],
    }
    const move = moves[event.key]
    if (!move) return
    event.preventDefault()
    const step = event.shiftKey ? 5 : 1
    const from = cursor ?? { row: 0, col: 0 }
    setCursor({
      row: Math.min(height - 1, Math.max(0, from.row + move[0] * step)),
      col: Math.min(width - 1, Math.max(0, from.col + move[1] * step)),
    })
  }

  const readout = cursor
    ? `縦 ${cursor.row * stride}、横 ${cursor.col * stride}: ${formatArrayValue(rows[cursor.row]?.[cursor.col])}`
    : HINT
  const yTicks = axisTicks(height, stride)
  const xTicks = axisTicks(width, stride)
  return (
    <div className="max-w-[26rem]">
      <div className="grid grid-cols-[2.25rem_minmax(0,1fr)_auto] gap-x-1.5 gap-y-1">
        <div className="relative" aria-hidden="true">
          {yTicks.map((tick) => (
            <span
              key={tick.index}
              style={{ top: `${tick.at * 100}%` }}
              className="absolute right-0 -translate-y-1/2 text-[11px] leading-none tabular-nums text-ink-3"
            >
              {tick.label}
            </span>
          ))}
        </div>
        <div
          role="group"
          aria-label={label}
          aria-describedby={`${id}-readout`}
          tabIndex={0}
          style={{ aspectRatio: `${width} / ${height}` }}
          onPointerMove={onPointer}
          onPointerDown={onPointer}
          onPointerLeave={(event) => {
            // キーボードで選んだ位置はポインターが離れても残す
            if (document.activeElement !== event.currentTarget) setCursor(null)
          }}
          onFocus={(event) => {
            if (cursor === null && event.target === event.currentTarget) {
              setCursor({ row: 0, col: 0 })
            }
          }}
          onBlur={() => setCursor(null)}
          onKeyDown={onKey}
          className="relative rounded-sm border border-line focus-visible:outline-2 focus-visible:outline-accent"
        >
          <canvas
            ref={canvas}
            width={width}
            height={height}
            aria-hidden="true"
            className="absolute inset-0 h-full w-full [image-rendering:pixelated]"
          />
          {cursor && (
            <div
              aria-hidden="true"
              style={{
                left: `${(cursor.col / width) * 100}%`,
                top: `${(cursor.row / height) * 100}%`,
                width: `${100 / width}%`,
                height: `${100 / height}%`,
              }}
              className="pointer-events-none absolute min-h-1.5 min-w-1.5 border border-ink ring-1 ring-surface"
            />
          )}
        </div>
        <div className="flex gap-1.5" aria-hidden="true">
          <div
            style={{ background: gradientCss(tone, dark) }}
            className="w-2.5 rounded-sm border border-line"
          />
          <BarLabels range={range} tone={tone} />
        </div>
        <div />
        <div className="relative h-4" aria-hidden="true">
          {xTicks.map((tick) => (
            <span
              key={tick.index}
              style={{ left: `${tick.at * 100}%` }}
              className="absolute top-0 -translate-x-1/2 text-[11px] leading-none tabular-nums text-ink-3"
            >
              {tick.label}
            </span>
          ))}
        </div>
      </div>
      <p
        id={`${id}-readout`}
        role="status"
        className="mt-1 min-h-4 text-xs text-ink-2 tabular-nums"
      >
        {readout}
      </p>
    </div>
  )
}

// 線の図の大きさ (viewBox の単位) と, 軸に使う余白
const LINE = { width: 400, height: 170, left: 48, right: 10, top: 10, bottom: 24 }

/** 1 次元の値の並びの線 (位相は -π と π の境目をまたぐ所で線を切る) */
function LinePlot({
  values,
  shape,
  range,
  tone,
  label,
}: {
  values: ArrayCell[]
  shape: number[]
  range: ValueRange
  tone: ArrayTone
  label: string
}) {
  const id = useId()
  const [cursor, setCursor] = useState<number | null>(null)
  const count = values.length
  const stride = thinStride([count], [shape[shape.length - 1] ?? count])
  const plotWidth = LINE.width - LINE.left - LINE.right
  const plotHeight = LINE.height - LINE.top - LINE.bottom
  const xAt = (index: number) =>
    LINE.left + (count <= 1 ? plotWidth / 2 : (index / (count - 1)) * plotWidth)
  const yAt = (value: number) => LINE.top + (1 - positionIn(value, range)) * plotHeight

  // 値の無い所で線を切る
  const segments: string[] = []
  let last: number | null = null
  values.forEach((value, index) => {
    if (value === null || !Number.isFinite(value)) {
      last = null
      return
    }
    const joined = last !== null && !(tone === 'phase' && crossesTurn(last, value))
    // 前後のどちらともつながらない位相も, 点で見えるようにする
    const dot = tone === 'phase' && !joined ? ' h 0' : ''
    segments.push(`${joined ? 'L' : 'M'} ${xAt(index).toFixed(1)} ${yAt(value).toFixed(1)}${dot}`)
    last = value
  })

  /** ポインターの x 座標から, 一番近い値の位置にする */
  const onPointer = (event: PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    if (box.width === 0) return
    const x = ((event.clientX - box.left) / box.width) * LINE.width
    const fraction = (x - LINE.left) / plotWidth
    setCursor(Math.min(count - 1, Math.max(0, Math.round(fraction * (count - 1)))))
  }
  const onKey = (event: KeyboardEvent<SVGSVGElement>) => {
    const move = event.key === 'ArrowLeft' ? -1 : event.key === 'ArrowRight' ? 1 : 0
    if (move === 0) return
    event.preventDefault()
    const step = event.shiftKey ? 5 : 1
    setCursor(Math.min(count - 1, Math.max(0, (cursor ?? 0) + move * step)))
  }

  const readout =
    cursor === null ? HINT : `位置 ${cursor * stride}: ${formatArrayValue(values[cursor])}`
  const shown = cursor === null ? null : values[cursor]
  const ticks = axisTicks(count, stride)
  const zero = range.min < 0 && range.max > 0
  const ends = rangeLabels(range, tone)
  return (
    <div className="max-w-[28rem]">
      <svg
        role="group"
        aria-label={label}
        aria-describedby={`${id}-readout`}
        tabIndex={0}
        viewBox={`0 0 ${LINE.width} ${LINE.height}`}
        onPointerMove={onPointer}
        onPointerDown={onPointer}
        onPointerLeave={(event) => {
          if (document.activeElement !== event.currentTarget) setCursor(null)
        }}
        onFocus={() => setCursor((now) => now ?? 0)}
        onBlur={() => setCursor(null)}
        onKeyDown={onKey}
        className="block h-auto w-full touch-none rounded-sm focus-visible:outline-2 focus-visible:outline-accent"
      >
        <rect
          x={LINE.left}
          y={LINE.top}
          width={plotWidth}
          height={plotHeight}
          className="fill-surface stroke-line"
        />
        {zero && (
          <line
            x1={LINE.left}
            x2={LINE.left + plotWidth}
            y1={yAt(0)}
            y2={yAt(0)}
            strokeDasharray="3 3"
            className="stroke-line"
          />
        )}
        <path
          d={segments.join(' ')}
          fill="none"
          strokeWidth={2}
          strokeLinejoin="round"
          strokeLinecap={tone === 'phase' ? 'round' : undefined}
          style={{ stroke: 'var(--series-1)' }}
        />
        {[ends.max, ends.min].map((text, at) => (
          <text
            key={at}
            x={LINE.left - 5}
            y={at === 0 ? LINE.top + 8 : LINE.top + plotHeight}
            textAnchor="end"
            fontSize={11}
            className="fill-ink-3"
          >
            {text}
          </text>
        ))}
        {ticks.map((tick) => (
          <text
            key={tick.index}
            x={xAt(tick.index)}
            y={LINE.height - 6}
            textAnchor="middle"
            fontSize={11}
            className="fill-ink-3"
          >
            {tick.label}
          </text>
        ))}
        {cursor !== null && (
          <g aria-hidden="true">
            <line
              x1={xAt(cursor)}
              x2={xAt(cursor)}
              y1={LINE.top}
              y2={LINE.top + plotHeight}
              className="stroke-ink-3"
            />
            {shown !== null && shown !== undefined && Number.isFinite(shown) && (
              <circle
                cx={xAt(cursor)}
                cy={yAt(shown)}
                r={4}
                strokeWidth={2}
                className="fill-surface"
                style={{ stroke: 'var(--series-1)' }}
              />
            )}
          </g>
        )}
      </svg>
      <p
        id={`${id}-readout`}
        role="status"
        className="mt-1 min-h-4 text-xs text-ink-2 tabular-nums"
      >
        {readout}
      </p>
    </div>
  )
}

/** チャンネルを切り替えるボタンの並びか選ぶ欄 (チャンネルが 1 つなら名前だけ) */
function ChannelSwitch({
  names,
  channel,
  onChange,
}: {
  names: string[]
  channel: number
  onChange?: (channel: number) => void
}) {
  const current = names[channel] ?? String(channel)
  if (names.length <= 1 || !onChange) {
    return <span className="text-xs text-ink-3">チャンネル {current}</span>
  }
  if (names.length > CHANNEL_BUTTONS) {
    return (
      <label className="flex items-center gap-1.5 text-xs text-ink-2">
        チャンネル
        <select
          value={channel}
          onChange={(event) => onChange(Number(event.target.value))}
          className="h-7 rounded border border-line bg-surface px-1.5 text-xs"
        >
          {names.map((name, at) => (
            <option key={at} value={at}>
              {name}
            </option>
          ))}
        </select>
      </label>
    )
  }
  return (
    <div role="group" aria-label="チャンネル" className="flex flex-wrap items-center gap-1">
      {names.map((name, at) => (
        <button
          key={at}
          type="button"
          aria-pressed={at === channel}
          onClick={() => onChange(at)}
          className={clsx(
            'h-7 rounded border px-2 text-xs',
            at === channel
              ? 'border-accent bg-accent-soft font-semibold text-accent-text'
              : 'border-line bg-surface text-ink-2 hover:bg-surface-2',
          )}
        >
          {name}
        </button>
      ))}
    </div>
  )
}

/**
 * 配列の 1 つの切り口を, 見出し, チャンネルの切り替え, 切り口のスライダー, 図, 形と範囲の説明で
 * 描く. 色の範囲は range で渡すと, 並べた図と合わせられる (渡さなければこの切り口の範囲). 合わせた
 * 範囲は図の目盛りに出し, 説明には, 図ごとの違いが分かるようにこの切り口の範囲を書く.
 * tone が diff なら 0 を中心にした 2 色で描く. 複素数の配列の位相は tone に関わらず一周する色で
 * 描く. onSelect を渡さなければ切り替えを出さない
 */
export function ArrayPanel({
  title,
  data,
  channel,
  slice,
  onSelect,
  range,
  tone: asked,
  note,
}: {
  title: string
  data: ArrayViewData
  channel: number
  slice?: number[]
  onSelect?: (next: ArraySelection) => void
  range?: ValueRange
  tone?: ArrayTone
  note?: string
}) {
  const id = useId()
  const rows = gridRows(data)
  const sizes = sliceSizes(data.shape)
  const picked = clampSlice(slice ?? data.slice, sizes)
  const own = dataRange(data)
  const tone = viewTone(data, asked)
  const shownRange: ValueRange =
    range ?? (tone === 'diff' ? symmetricRange(own) : (own ?? { min: 0, max: 1 }))
  const names = axisNames(data.shape)
  const label = `${title}の${data.view === 'line' ? '線' : '濃淡'}`
  return (
    <figure aria-labelledby={`${id}-title`} className="min-w-0 space-y-2">
      <div className="flex min-h-7 flex-wrap items-center justify-between gap-x-3 gap-y-1">
        <h3 id={`${id}-title`} className="text-sm font-semibold">
          {title}
        </h3>
        <ChannelSwitch
          names={data.channels}
          channel={channel}
          onChange={onSelect ? (next) => onSelect({ channel: next, slice: picked }) : undefined}
        />
      </div>
      {onSelect &&
        sizes.map((size, at) => (
          <label key={at} className="flex items-center gap-2 text-xs text-ink-2">
            <span className="shrink-0">{names[at + 1]} の位置</span>
            <input
              type="range"
              min={0}
              max={size - 1}
              value={picked[at]}
              onChange={(event) => {
                const next = [...picked]
                next[at] = Number(event.target.value)
                onSelect({ channel, slice: next })
              }}
              className="min-w-0 flex-1"
            />
            <span className="w-14 shrink-0 text-right tabular-nums">
              {picked[at]} / {size - 1}
            </span>
          </label>
        ))}
      {allMissing(rows) ? (
        <p className="text-sm text-ink-3">表示できる値がありません。</p>
      ) : data.view === 'line' ? (
        <LinePlot
          values={rows[0] ?? []}
          shape={data.shape}
          range={shownRange}
          tone={tone}
          label={label}
        />
      ) : (
        <GridPlot rows={rows} shape={data.shape} range={shownRange} tone={tone} label={label} />
      )}
      <figcaption className="space-y-0.5 text-xs text-ink-3">
        <p>形 {shapeText(data.shape)}</p>
        {tone === 'phase' ? (
          <p>
            位相 (ラジアン)。-π と π は同じ向きです。大きさが 0 に近い所の位相には意味がありません。
          </p>
        ) : (
          own && (
            <p>
              {tone === 'diff' ? '差の範囲' : '値の範囲'} {formatArrayValue(own.min)} から{' '}
              {formatArrayValue(own.max)}
            </p>
          )
        )}
        {data.reduced && <p>長い辺が {ARRAY_SIDE_LIMIT} を超えるので、間引いて表示しています。</p>}
        {own && own.max <= own.min && tone === 'values' && <p>全ての値が同じです。</p>}
        {note && <p>{note}</p>}
      </figcaption>
    </figure>
  )
}

/** 並べる 1 つの図 (ArrayPanel の props に, 並べるための名前と範囲の組を足したもの) */
export interface ComparePanel {
  key: string
  title: string
  data: ArrayViewData
  channel: number
  slice?: number[]
  tone?: ArrayTone
  group?: string
  note?: string
  onSelect?: (next: ArraySelection) => void
}

/**
 * 配列の図を横に並べる (入力, 正解, 予測, 差など). 同じ group の図は色の範囲を合わせ (正解と予測を
 * 同じ色の範囲で比べられる), group の無い図は自分の範囲で塗る. tone が diff の図は 0 を中心にした
 * 2 色にする. 範囲を別々にすると, 外れていても同じに見えるため
 */
export function ArrayCompare({ panels, label }: { panels: ComparePanel[]; label: string }) {
  const ranges = sharedRanges(panels)
  return (
    <section
      aria-label={label}
      className="grid grid-cols-[repeat(auto-fit,minmax(16rem,1fr))] gap-x-6 gap-y-5"
    >
      {panels.map((panel, at) => (
        <ArrayPanel
          key={panel.key}
          title={panel.title}
          data={panel.data}
          channel={panel.channel}
          slice={panel.slice}
          tone={panel.tone}
          note={panel.note}
          onSelect={panel.onSelect}
          range={ranges[at]}
        />
      ))}
    </section>
  )
}
