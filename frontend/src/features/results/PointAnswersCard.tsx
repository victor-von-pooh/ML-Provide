import { keepPreviousData, useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { Download } from 'lucide-react'
import { useMemo, useState } from 'react'

import { useApi } from '../../api/client'
import type { PointSide, Result, ResultPoints } from '../../api/types'
import { formatArrayValue } from '../../components/array-view-utils'
import { Button, Card, ErrorBox, Spinner } from '../../components/common'
import { evaluationColumnName } from '../../lib/labels'
import { MISSING_TONE, numberTone, toneAt, toneOf } from '../../lib/pointCloud'
import { NameNote } from './NameNote'
import { PointCloudView } from './PointCloudView'

// 選んでいるボタンの見た目
const PRESSED = 'border border-accent bg-accent-soft font-bold text-ink hover:bg-accent-soft'

/** 図の色にするものを選ぶボタンの名前 */
const SIDE_NAMES: Record<PointSide, string> = {
  prediction: '求めた値',
  target: '正解',
  diff: '差',
}

/** 1 点の値の, 選んだ番号の呼び方 (3 つの値なら「2 番目の値」, 行列なら「1 行 2 列の値」) */
function partName(shape: number[], part: number): string {
  if (shape.length !== 2) return `${part + 1} 番目の値`
  const columns = shape[1]!
  return `${Math.floor(part / columns) + 1} 行 ${(part % columns) + 1} 列の値`
}

/** 点ごとの色 (種類の番号は番号ごとの色, ほかは値の小さい方から青, 緑, 赤) */
function pointTones({ values, labels, low, high }: ResultPoints): string[] {
  return values.map((value) => {
    if (value === null) return MISSING_TONE
    return labels ? numberTone(value) : toneOf(value, low ?? 0, high ?? 0)
  })
}

/** 図の色の付け方の説明 (正解と比べられる件だけ. ほかは空) */
function toneText({ side, labels, low, high, errors }: ResultPoints): string {
  if (side === 'diff') {
    if (high === 0) return 'どの点にも、差がありません。'
    return low !== null && low < 0
      ? '緑は差の無い所です。赤は求めた値が正解より大きい所、青は小さい所です。'
      : '青は差の小さい所、赤は大きい所です。'
  }
  return labels || errors.rmse === null ? '' : '求めた値と正解の色は、同じ範囲にそろえています。'
}

/** この件の誤差 (正解を読めなければ空) */
function errorText({ errors }: ResultPoints): string {
  return (['rmse', 'mae', 'relative_l2'] as const)
    .flatMap((metric) => {
      const value = errors[metric]
      return value === null
        ? []
        : [`${evaluationColumnName('items', metric)} ${formatArrayValue(value)}`]
    })
    .join('、')
}

/** 図の色と, 値か種類の番号の対応 */
function ToneLegend({ view, name }: { view: ResultPoints; name: string }) {
  const { low, high, labels } = view
  if (low === null || high === null) {
    return <p className="text-xs text-ink-2">{`${name} に、数の値がありません。`}</p>
  }
  if (labels) {
    return (
      <ul aria-label={`${name} の番号ごとの点の数`} className="flex flex-wrap gap-3 text-xs">
        {labels.map(({ label, count }) => (
          <li key={label} className="flex items-center gap-1 tabular-nums">
            <span
              aria-hidden
              className="inline-block size-3 rounded-sm"
              style={{ backgroundColor: numberTone(label) }}
            />
            番号 {label}: {count.toLocaleString()} 点
          </li>
        ))}
      </ul>
    )
  }
  const [least, most] = [low, high].map((value) => formatArrayValue(value))
  const stops = [0, 0.25, 0.5, 0.75, 1].map(toneAt).join(', ')
  return (
    <div className="max-w-[640px] text-xs text-ink-2">
      <div
        role="img"
        aria-label={`${name} の色。青が ${least}、赤が ${most}`}
        className="h-2 rounded"
        style={{ background: `linear-gradient(to right, ${stops})` }}
      />
      <div className="mt-0.5 flex justify-between gap-2 tabular-nums">
        <span>{least}</span>
        <span className="min-w-0 truncate">{name}</span>
        <span>{most}</span>
      </div>
    </div>
  )
}

/** 1 件の点群の色分けの図と, 色の見方, 描いていない点の断り */
function ShadedPoints({ view, name }: { view: ResultPoints; name: string }) {
  const tones = useMemo(() => pointTones(view), [view])
  if (!view.points) return <p className="text-sm text-ink-2">{view.note}</p>
  const drawn = view.points.length
  const told = [
    drawn < view.total
      ? `${view.total.toLocaleString()} 点のうち ${drawn.toLocaleString()} 点を描いています。`
      : `${view.total.toLocaleString()} 点を全て描いています。`,
    view.lost > 0 && `位置が数でない ${view.lost.toLocaleString()} 点は、描いていません。`,
    view.values.includes(null) && '灰色の点は、値がありません。',
    toneText(view),
    view.note,
  ].filter(Boolean)
  return (
    <div className="flex min-w-0 flex-col gap-2">
      <PointCloudView
        points={view.points}
        tones={tones}
        label={`${name}で色分けした点群 (${drawn.toLocaleString()} 点)`}
      />
      <ToneLegend view={view} name={name} />
      <p className="text-xs text-ink-2">{told.join('')}</p>
    </div>
  )
}

/**
 * 点群の 1 点ずつの値を求めた結果の, 選んだ 1 件. 渡した点群を, 求めた値で色分けして見せる
 *
 * 値だけを並べても, 形のどこの値かが分からない. 1 点に 2 つ以上の値がある結果では, 大きさか, どれか 1
 * つの値を選んで見る. 渡したデータに正解がある結果では, 正解と差に切り替えて, 形のどこで外れるかを見る
 */
export function PointAnswersCard({
  result,
  row,
  onRow,
}: {
  result: Result
  row: number | null
  onRow: (row: number) => void
}) {
  const api = useApi()
  const [part, setPart] = useState<number | null>(null)
  const [side, setSide] = useState<PointSide>('prediction')
  // 行を選んでいなければ, 推論した最初の件
  const first = useQuery({
    queryKey: ['rows', result.id, 'first-ok'],
    queryFn: () => api.rows(result.id, { offset: 0, limit: 1, status: 'ok' }),
    enabled: row === null,
  })
  const firstRow = first.data?.rows[0]?.index
  const shown = row ?? (typeof firstRow === 'number' ? firstRow : null)
  const view = useQuery({
    queryKey: ['points', result.id, shown, part, side],
    queryFn: () => api.resultPoints(result.id, shown ?? 0, part, side),
    enabled: shown !== null,
    retry: false,
    // 見る値を選び直す間も, 図の向きを変えない
    placeholderData: keepPreviousData,
  })
  const shape = result.point_shape ?? []
  const parts = shape.reduce((product, size) => product * size, 1)
  const total = result.summary?.rows ?? 0
  // 読み直す間は前の図が出たままなので, 図の名前は, 図にしたものに合わせる
  const drawn = view.data?.side ?? 'prediction'
  const names: Record<PointSide, string> = {
    prediction: result.formula?.name ?? '求めた値',
    target: '正解',
    diff: view.data?.low === 0 ? '差の大きさ (|求めた値 − 正解|)' : '差 (求めた値 − 正解)',
  }
  const errors = view.data ? errorText(view.data) : ''
  const of = part === null ? '' : ` (${partName(shape, part)})`
  return (
    <Card
      title="1 件ごとの点群と求めた値"
      actions={
        shown !== null &&
        view.data && (
          <a
            href={api.artifactUrl(result.id, shown)}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2"
          >
            <Download className="size-4" aria-hidden />
            値の .npy
          </a>
        )
      }
    >
      <div className="mb-3 flex min-w-0 flex-wrap items-center gap-x-4 gap-y-2 text-sm">
        <label className="flex items-center gap-2">
          件 (#)
          <input
            type="number"
            min={0}
            max={Math.max(0, total - 1)}
            value={shown ?? ''}
            onChange={(event) => {
              // 空にした途中は 0 に飛ばさない
              if (event.target.value === '') return
              const value = Number(event.target.value)
              if (Number.isInteger(value) && value >= 0) onRow(value)
            }}
            className="h-8 w-24 rounded-lg border border-line bg-surface px-2"
          />
        </label>
        {view.data?.name && (
          <span className="min-w-0 font-mono text-xs break-all text-ink-2">{view.data.name}</span>
        )}
        {parts > 1 && (
          <label className="flex items-center gap-2">
            <span className="shrink-0">見る値</span>
            <select
              value={part ?? ''}
              onChange={(event) =>
                setPart(event.target.value === '' ? null : Number(event.target.value))
              }
              className="h-8 min-w-0 rounded-lg border border-line bg-surface px-2"
            >
              <option value="">大きさ (二乗の和の平方根)</option>
              {Array.from({ length: parts }, (_, at) => (
                <option key={at} value={at}>
                  {partName(shape, at)}
                </option>
              ))}
            </select>
          </label>
        )}
        {(view.data?.sides.length ?? 0) > 1 && (
          <div role="group" aria-label="図の色にするもの" className="flex gap-1">
            {view.data?.sides.map((each) => (
              <Button
                key={each}
                variant={each === side ? 'ghost' : 'secondary'}
                aria-pressed={each === side}
                className={clsx(each === side && PRESSED)}
                onClick={() => setSide(each)}
              >
                {SIDE_NAMES[each]}
              </Button>
            ))}
          </div>
        )}
        <NameNote result={result} />
      </div>
      {first.isPending && row === null && <Spinner />}
      {first.error && row === null && <ErrorBox error={first.error} live={false} />}
      {shown === null && first.isSuccess && (
        <p className="text-sm text-ink-2">推論できた件がありません。</p>
      )}
      {shown !== null && view.isPending && <Spinner label="点群を読み込んでいます" />}
      {view.error && <ErrorBox error={view.error} live={false} />}
      {view.data && !view.error && errors && (
        <p className="mb-2 text-sm tabular-nums">
          この件の誤差{of}: {view.isPlaceholderData ? '読み込み中' : errors}
        </p>
      )}
      {view.data && !view.error && <ShadedPoints view={view.data} name={names[drawn]} />}
    </Card>
  )
}
