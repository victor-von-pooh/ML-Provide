import { useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import {
  useMemo,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
} from 'react'

import { useApi } from '../../api/client'
import type { GraphPicture, GraphPictures, PicturedGraph, Result } from '../../api/types'
import { Card, ErrorBox } from '../../components/common'
import { formatValue } from '../../lib/format'
import {
  drawPicture,
  LEVELS,
  levelColor,
  levelOf,
  markNote,
  nearestMark,
  valueLook,
  type DrawnEdge,
  type Look,
  type Mark,
  type NamedSpot,
} from '../../lib/graphPictures'

/** 頂点の名前を図に書くグラフの頂点の数の上限 (多いと名前が重なる) と, 狭い画面での上限 */
const NAMED = 40
const NAMED_NARROW = 16

/** 図に書く名前の長さの上限 (長い名前は, 合わせると全て読める) */
const NAME_LIMIT = 8

/** 丸の中に書ける値の長さの上限 */
const INSIDE_LIMIT = 3

/** 濃淡の線の太さ (一番小さい値と, 一番大きい値) */
const THIN = 1.5
const THICK = 6

/** 凡例の濃淡の 1 段の幅 */
const STEP = 20

/** 数え方 */
const UNITS = { nodes: ['頂点', '個'], edges: ['辺', '本'], graphs: ['グラフ', '枚'] } as const

const counted = (part: keyof typeof UNITS, count: number) =>
  `${UNITS[part][0]} ${count.toLocaleString()} ${UNITS[part][1]}`

const SELECT = 'h-8 max-w-full rounded-lg border border-line bg-surface px-2 text-sm'

/** 濃淡の線の見た目 (一番薄い色は, 細い線では見えないので使わない) */
function levelLine(level: number): CSSProperties {
  return {
    stroke: levelColor(Math.max(1, level)),
    strokeWidth: THIN + ((THICK - THIN) * level) / (LEVELS - 1),
  }
}

/** 図の 1 本の線の見た目 (値の無い辺と, 値が辺のものでないグラフの辺は細い灰色) */
function lineStyle(look: Look | null, value: number | null): CSSProperties {
  if (look === null || value === null || (look.kind === 'chosen' && value === 0)) {
    return { stroke: 'var(--text-3)', strokeWidth: 1.25, strokeOpacity: 0.55 }
  }
  if (look.kind === 'chosen') return { stroke: 'var(--series-1)', strokeWidth: 4.5 }
  return levelLine(levelOf(look, value))
}

/** 推論しなかったグラフの線の見た目 */
const SKIPPED_LINE: CSSProperties = {
  stroke: 'var(--text-3)',
  strokeWidth: 1,
  strokeOpacity: 0.55,
  strokeDasharray: '4 3',
}

/** 頂点の名前を書く場所 (丸の外側の, 決めた向き) */
function namePlace(side: number, radius: number) {
  const [across, down] = [Math.cos(side), Math.sin(side)]
  return {
    dx: across * (radius + 4),
    // 文字の位置は下の端で決まるので, 丸の下と横に書くときは文字の高さだけ下げる
    dy: down * (radius + 4) + (down > 0.1 ? 8 : down < -0.1 ? 0 : 4),
    textAnchor: across > 0.1 ? 'start' : across < -0.1 ? 'end' : 'middle',
  } as const
}

/** 図の 1 つの丸の塗り (値の無い頂点と, 値が頂点のものでないグラフの頂点は地の色) */
function nodeFill(look: Look | null, value: number | null): string {
  if (look === null || value === null) return 'var(--surface)'
  if (look.kind === 'chosen') return value ? 'var(--series-1)' : 'var(--surface)'
  return levelColor(levelOf(look, value))
}

/** 丸の中の値の文字の色 (丸の濃さに合わせる) */
function insideColor(level: number): string {
  const middle = (LEVELS - 1) / 2
  return `light-dark(${level > middle ? '#ffffff' : '#1f2328'}, ${level >= middle ? '#1f2328' : '#ffffff'})`
}

/** 図の 1 本の線 (自分に戻る辺は, 頂点の上の小さな輪) */
function EdgeLine({
  edge: { start, end, shift },
  radius,
  style,
}: {
  edge: DrawnEdge
  /** 頂点の丸の大きさ */
  radius: number
  style: CSSProperties
}) {
  if (start === end) {
    return (
      <circle
        cx={`${start.left}%`}
        cy={`${start.top}%`}
        r={radius}
        transform={`translate(0 ${-1.5 * radius})`}
        style={{ ...style, fill: 'none' }}
      />
    )
  }
  return (
    <line
      x1={`${start.left}%`}
      y1={`${start.top}%`}
      x2={`${end.left}%`}
      y2={`${end.top}%`}
      transform={`translate(${shift.x} ${shift.y})`}
      strokeLinecap="round"
      style={style}
    />
  )
}

/** 1 枚のグラフの図. ポインターか矢印キーで合わせた頂点か辺の, 名前と値を出す */
function GraphPlot({
  picture,
  table,
  column,
  look,
  values,
  skipped,
  label,
}: {
  picture: GraphPicture
  table: GraphPictures['table']
  column: string
  look: Look | null
  /** 頂点か辺の順の値 (グラフ 1 枚に 1 つの値のときは使わない) */
  values: (number | null)[]
  /** 推論しなかったグラフか */
  skipped: boolean
  label: string
}) {
  const [mark, setMark] = useState<Mark | null>(null)
  const drawing = useMemo(() => drawPicture(picture), [picture])
  const { ratio, nodes, edges } = drawing
  const onEdges = table === 'edges' ? look : null
  const onNodes = table === 'nodes' ? look : null
  const valueAt = (index: number) => values[index] ?? null
  // 大きい値の辺を上に重ねる
  const order = edges
    .map((edge, index) => ({ edge, index, value: onEdges ? valueAt(index) : null }))
    .sort((one, other) => (one.value ?? -Infinity) - (other.value ?? -Infinity) || 0)
  const inside =
    onNodes?.kind === 'steps' &&
    nodes.length <= NAMED &&
    onNodes.steps.every((value) => String(value).length <= INSIDE_LIMIT)
  const few = onNodes ? 8 : 5
  const radius = inside ? 10 : nodes.length <= NAMED ? few : nodes.length <= 120 ? 5 : 3.5
  const pointed = mark?.part === 'edges' ? edges[mark.index] : null

  const point = (event: PointerEvent<SVGSVGElement>) => {
    const box = event.currentTarget.getBoundingClientRect()
    setMark(nearestMark(drawing, box, { x: event.clientX - box.left, y: event.clientY - box.top }))
  }
  const step = (event: KeyboardEvent<SVGSVGElement>) => {
    if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return
    event.preventDefault()
    const part = table === 'edges' ? 'edges' : 'nodes'
    const total = drawing[part].length
    if (total === 0) return
    const forward = event.key === 'ArrowRight'
    const now = mark?.part === part ? mark.index : forward ? -1 : total
    setMark({ part, index: Math.min(total - 1, Math.max(0, now + (forward ? 1 : -1))) })
  }

  return (
    <div className="w-full max-w-[640px] px-7 py-6">
      <div className="relative">
        <svg
          role="img"
          tabIndex={0}
          aria-label={label}
          className="block w-full touch-pan-y overflow-visible"
          // 選んだときの枠が, 端の頂点と名前に重ならないように外へ広げる
          style={{ aspectRatio: `1 / ${ratio}`, outlineOffset: '20px' }}
          onPointerMove={point}
          onPointerDown={point}
          onPointerLeave={(event) => {
            // 指で触れたときは, 指を離しても値を読めるように残す
            if (event.pointerType === 'mouse') setMark(null)
          }}
          onBlur={() => setMark(null)}
          onKeyDown={step}
        >
          {/* 丸と線の間の, 何も無い所でもポインターを受ける */}
          <rect x="-4%" y="-4%" width="108%" height="108%" fill="transparent" />
          {pointed && (
            <EdgeLine
              edge={pointed}
              radius={radius}
              style={{ stroke: 'var(--text)', strokeWidth: 9, strokeOpacity: 0.25 }}
            />
          )}
          {order.map(
            ({ edge, index, value }) =>
              edge && (
                <EdgeLine
                  key={index}
                  edge={edge}
                  radius={radius}
                  style={skipped ? SKIPPED_LINE : lineStyle(onEdges, value)}
                />
              ),
          )}
          {nodes.map(({ name, left, top, side }, index) => {
            const value = onNodes ? valueAt(index) : null
            const picked = mark?.part === 'nodes' && mark.index === index
            return (
              <g key={index}>
                <circle
                  cx={`${left}%`}
                  cy={`${top}%`}
                  r={radius}
                  strokeWidth={picked ? 3 : 1}
                  strokeOpacity={skipped && !picked ? 0.55 : 1}
                  style={{
                    fill: nodeFill(onNodes, value),
                    stroke: picked ? 'var(--text)' : 'var(--text-3)',
                  }}
                />
                {inside && value !== null && (
                  <text
                    x={`${left}%`}
                    y={`${top}%`}
                    dy="0.36em"
                    textAnchor="middle"
                    fontSize="11"
                    fontWeight="600"
                    style={{ fill: insideColor(levelOf(onNodes, value)) }}
                  >
                    {value}
                  </text>
                )}
                {nodes.length <= NAMED && (
                  <text
                    x={`${left}%`}
                    y={`${top}%`}
                    {...namePlace(side, radius)}
                    fontSize="11"
                    strokeWidth="3"
                    className={clsx(nodes.length > NAMED_NARROW && 'max-sm:hidden')}
                    style={{
                      fill: 'var(--text-2)',
                      stroke: 'var(--surface)',
                      paintOrder: 'stroke',
                    }}
                  >
                    {name.length > NAME_LIMIT ? `${name.slice(0, NAME_LIMIT)}…` : name}
                  </text>
                )}
              </g>
            )
          })}
        </svg>
        {mark && (
          <MarkNote
            note={markNote(drawing, mark)}
            text={mark.part === table ? `${column}: ${formatValue(valueAt(mark.index))}` : null}
          />
        )}
      </div>
    </div>
  )
}

/** 合わせた頂点か辺の, 名前と値の吹き出し (図の端では, 図からはみ出さない側に出す) */
function MarkNote({ note, text }: { note: NamedSpot | null; text: string | null }) {
  if (!note) return null
  const { name, left, top } = note
  const across = left < 25 ? '-12%' : left > 75 ? '-88%' : '-50%'
  const down = top < 30 ? '18px' : 'calc(-100% - 18px)'
  return (
    <p
      role="status"
      className="pointer-events-none absolute w-max max-w-[220px] rounded-lg border border-line bg-surface px-2.5 py-1.5 text-xs text-ink shadow-md"
      style={{ left: `${left}%`, top: `${top}%`, transform: `translate(${across}, ${down})` }}
    >
      <span className="block font-medium break-words">{name}</span>
      {text && <span className="block text-ink-2 tabular-nums">{text}</span>}
    </p>
  )
}

/** 凡例の 1 つの見本 (辺は線, 頂点は丸) と, その意味 */
function LegendItem({
  part,
  look,
  value,
  children,
}: {
  part: Mark['part']
  look: Look | null
  value: number | null
  children: ReactNode
}) {
  return (
    <li className="flex items-center gap-2">
      <svg width="24" height="16" aria-hidden="true">
        {part === 'edges' ? (
          <line x1="2" y1="8" x2="22" y2="8" strokeLinecap="round" style={lineStyle(look, value)} />
        ) : (
          <circle
            cx="12"
            cy="8"
            r="6"
            style={{ fill: nodeFill(look, value), stroke: 'var(--text-3)' }}
          />
        )}
      </svg>
      {children}
    </li>
  )
}

/** 図の色と太さの読み方 (数は, 見ているグラフの中の数) */
function Legend({
  part,
  look,
  column,
  values,
  shared,
}: {
  part: Mark['part']
  look: Look
  column: string
  values: (number | null)[]
  /** ほかのグラフの図もあるか */
  shared: boolean
}) {
  const lost = values.filter((value) => value === null).length
  const having = (kept: number) => counted(part, values.filter((value) => value === kept).length)
  const steps = look.kind === 'chosen' ? [1, 0] : look.kind === 'steps' ? look.steps : []
  return (
    <div className="flex flex-col gap-2 text-xs text-ink-2">
      <ul className="flex flex-wrap items-center gap-x-5 gap-y-1.5" aria-label="図の読み方">
        {look.kind === 'amount' && (
          <li className="flex items-center gap-2 tabular-nums">
            {column}
            <span>{formatValue(look.low)}</span>
            <svg width={LEVELS * STEP} height="14" aria-hidden="true">
              {Array.from({ length: LEVELS }, (_, level) =>
                part === 'edges' ? (
                  <line
                    key={level}
                    x1={level * STEP}
                    y1="7"
                    x2={(level + 1) * STEP}
                    y2="7"
                    style={levelLine(level)}
                  />
                ) : (
                  <rect
                    key={level}
                    x={level * STEP}
                    y="1"
                    width={STEP}
                    height="12"
                    style={{ fill: levelColor(level) }}
                  />
                ),
              )}
            </svg>
            <span className="sr-only">から</span>
            <span>{formatValue(look.high)}</span>
          </li>
        )}
        {steps.map((value, index) => (
          <LegendItem key={value} part={part} look={look} value={value}>
            {`${index === 0 ? `${column}が ` : ''}${formatValue(value)} の${having(value)}`}
          </LegendItem>
        ))}
        {lost > 0 && (
          <LegendItem part={part} look={null} value={null}>
            {`値の無い${counted(part, lost)}`}
          </LegendItem>
        )}
      </ul>
      {look.kind === 'amount' && shared && (
        <p>色の範囲は、図にした全てのグラフで同じにしている。</p>
      )}
    </div>
  )
}

/** 図にしていないグラフの理由 */
function hiddenNote({ nodes, edges }: PicturedGraph, data: GraphPictures): string {
  if (nodes === 0) return '頂点が 1 つも無いので、図は無い。'
  return (
    `${counted('nodes', nodes)}と${counted('edges', edges)}があるので、図にしていない。図にするのは、` +
    `${counted('nodes', data.most_nodes)}、${counted('edges', data.most_edges)}まで。`
  )
}

/** 選ぶ欄に出すグラフの名前 (グラフ 1 枚に 1 つの値なら, 値も並べて見比べられるようにする) */
function graphLabel(graph: PicturedGraph, table: GraphPictures['table'], column: string): string {
  if (graph.reason) return `${graph.name} (推論しなかった)`
  return table === 'graphs'
    ? `${graph.name}: ${formatValue(graph.values[column]?.[0] ?? null)}`
    : graph.name
}

/**
 * グラフの答えを, 頂点と辺の図で見せる欄 (求めた値の表のすぐ下). 選んだ辺が 1 本につながっているかや,
 * 値の大きい頂点がどこに集まっているかは, 表の行を順に読んでも分からないため
 */
export function GraphPicturesCard({ result }: { result: Result }) {
  const api = useApi()
  const query = useQuery({
    queryKey: ['graphs', result.id],
    queryFn: () => api.resultGraphs(result.id),
  })
  const [chosen, setChosen] = useState<number | null>(null)
  const [picked, setPicked] = useState<string | null>(null)
  if (query.error) return <ErrorBox error={query.error} />
  const data = query.data
  if (!data) return null

  const { table, columns, graphs, count } = data
  // 選ぶ前は, 図があって値もある最初のグラフ
  const first = graphs.findIndex((graph) => graph.picture !== null && !graph.reason)
  const shown = chosen ?? Math.max(0, first)
  const graph = graphs[shown]
  if (!graph) return null
  const column = picked ?? columns[0] ?? ''
  const look = valueLook(graphs, column)
  const values = graph.values[column] ?? []
  const skipped = graph.reason !== ''
  const lost = graph.picture
    ? graph.picture.from.filter(
        (start, index) => start === null || graph.picture?.to[index] === null,
      ).length
    : 0
  const parts = `${counted('nodes', graph.nodes)}、${counted('edges', graph.edges)}`
  return (
    <Card title="求めた値の図">
      <div className="flex min-w-0 flex-col gap-3">
        <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm">
          {graphs.length > 1 && (
            <label className="flex min-w-0 items-center gap-2">
              グラフ
              <select
                value={shown}
                onChange={(event) => setChosen(Number(event.target.value))}
                className={SELECT}
              >
                {graphs.map((each, index) => (
                  <option key={index} value={index}>
                    {graphLabel(each, table, column)}
                  </option>
                ))}
              </select>
            </label>
          )}
          {columns.length > 1 && (
            <label className="flex min-w-0 items-center gap-2">
              値
              <select
                value={column}
                onChange={(event) => setPicked(event.target.value)}
                className={SELECT}
              >
                {columns.map((name) => (
                  <option key={name}>{name}</option>
                ))}
              </select>
            </label>
          )}
          <span className="text-xs text-ink-3">{parts}</span>
        </div>
        {skipped ? (
          <p className="text-sm text-serious-text">{`推論しなかった。${graph.reason}`}</p>
        ) : (
          table === 'graphs' && (
            <p className="text-sm text-ink">
              {column}
              <strong className="ml-2 text-lg tabular-nums">
                {formatValue(values[0] ?? null)}
              </strong>
            </p>
          )
        )}
        {graph.picture ? (
          <GraphPlot
            key={shown}
            picture={graph.picture}
            table={table}
            column={column}
            look={look}
            values={values}
            skipped={skipped}
            label={`${graph.name} の図。${parts}`}
          />
        ) : (
          <p className="text-sm text-ink-2">{hiddenNote(graph, data)}</p>
        )}
        {graph.picture && table !== 'graphs' && look && !skipped && (
          <Legend
            part={table}
            look={look}
            column={column}
            values={values}
            shared={graphs.length > 1}
          />
        )}
        {lost > 0 && (
          <p className="text-xs text-ink-2">
            {`両端のどちらかが頂点の表に無い${counted('edges', lost)}は、描いていない。`}
          </p>
        )}
        {count > graphs.length && (
          <p className="text-xs text-ink-2">
            {`図があるのは、渡した ${count.toLocaleString()} 枚のうち先頭の ${graphs.length} 枚。`}
          </p>
        )}
      </div>
    </Card>
  )
}
