import { useQuery } from '@tanstack/react-query'
import { Download } from 'lucide-react'
import { useId, useMemo, useState } from 'react'

import { useApi } from '../../api/client'
import type { ArtifactPreview, Result } from '../../api/types'
import { Card, ErrorBox, Spinner } from '../../components/common'
import { gridPixels, imagePixels, labelColor, projectPoints } from '../../lib/artifacts'
import { formatNumber } from '../../lib/format'
import { formName } from '../../lib/labels'
import { InputPictures } from './InputPictures'
import { NameNote } from './NameNote'
import { PictureFiles } from './PictureFiles'
import { PixelCanvas } from './PixelCanvas'
import { PointCloudView } from './PointCloudView'

// 点群の平面の散布図の 1 辺と, 描く点の数の上限
const PLOT = 320
const FLAT_LIMIT = 2000

// 1 件のファイルを受け取るリンクの見た目
const FILE_LINK =
  'inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2'

// 次元の名前
const AXES = ['x', 'y', 'z']

/** 点群の 2 つの次元の散布図 */
function FlatPoints({ points, label }: { points: number[][]; label: string }) {
  const dims = points[0]?.length ?? 0
  const [xChosen, setXAxis] = useState(0)
  const [yChosen, setYAxis] = useState(1)
  // 次元が少ない点群でも選べる範囲に収める
  const last = Math.max(0, dims - 1)
  const xAxis = Math.min(xChosen, last)
  const yAxis = Math.min(yChosen, last)
  const placed = projectPoints(points, xAxis, yAxis, PLOT)
  return (
    <>
      <div className={dims < 2 ? 'hidden' : 'flex gap-3 text-xs'}>
        {(
          [
            ['横', xAxis, setXAxis],
            ['縦', yAxis, setYAxis],
          ] as const
        ).map(([name, value, set]) => (
          <label key={name} className="flex items-center gap-1">
            {name}の次元
            <select
              value={value}
              onChange={(event) => set(Number(event.target.value))}
              className="h-7 rounded border border-line bg-surface px-1"
            >
              {AXES.slice(0, dims).map((axis, i) => (
                <option key={axis} value={i}>
                  {axis}
                </option>
              ))}
            </select>
          </label>
        ))}
      </div>
      <svg
        role="img"
        aria-label={label}
        width={PLOT}
        height={PLOT}
        className="rounded border border-line bg-surface"
      >
        {placed.map((point, i) => (
          <circle key={i} cx={point.x} cy={point.y} r={1.5} className="fill-accent" />
        ))}
      </svg>
    </>
  )
}

/** 点群の図. x, y, z のある点群は回せる 3D の図にし, 2 つの次元を選ぶ平面の散布図にも切り替えられる */
function PointsPlot({ preview }: { preview: ArtifactPreview }) {
  const name = useId()
  const [way, setWay] = useState<'solid' | 'flat'>('solid')
  const points = useMemo(() => preview.points ?? [], [preview.points])
  const total = preview.total ?? points.length
  const solid = (points[0]?.length ?? 0) >= 3
  const flat = !solid || way === 'flat'
  // 平面の散布図は 1 点ずつ部品にするので, 点が多いと重い. 3D の図より少ない点にする
  const drawn = useMemo(() => {
    const stride = flat ? Math.max(1, Math.ceil(points.length / FLAT_LIMIT)) : 1
    return stride > 1 ? points.filter((_, i) => i % stride === 0) : points
  }, [points, flat])
  const label = `点群の散布図 (${drawn.length.toLocaleString()} 点)`
  return (
    <div className="flex min-w-0 flex-col gap-2">
      {solid && (
        <div role="radiogroup" aria-label="点群の見せ方" className="flex gap-4 text-xs">
          {(
            [
              ['solid', '3D'],
              ['flat', '平面'],
            ] as const
          ).map(([value, text]) => (
            <label key={value} className="flex items-center gap-1">
              <input
                type="radio"
                name={name}
                checked={way === value}
                onChange={() => setWay(value)}
              />
              {text}
            </label>
          ))}
        </div>
      )}
      {flat ? (
        <FlatPoints points={drawn} label={label} />
      ) : (
        <PointCloudView points={drawn} label={label} />
      )}
      <p className="text-xs text-ink-3">
        {total > drawn.length
          ? `${total.toLocaleString()} 点のうち ${drawn.length.toLocaleString()} 点を描いています。`
          : `${total.toLocaleString()} 点を全て描いています。`}
      </p>
    </div>
  )
}

/** 1 件の配列の見せ方 (形ごと. names は領域の格子の値から名前) */
export function ArtifactBody({
  preview,
  names,
  note,
}: {
  preview: ArtifactPreview
  names: Record<number, string>
  note?: string | null
}) {
  // 描く画素は見本が変わったときだけ作り直す
  const gridImage = useMemo(() => (preview.grid ? gridPixels(preview.grid) : null), [preview.grid])
  const photo = useMemo(() => (preview.image ? imagePixels(preview.image) : null), [preview.image])
  const shape = preview.shape.join(' × ')
  return (
    <div className="flex flex-col gap-3 text-sm">
      <p className="text-ink-2">
        形 ({preview.shape.join(', ')})、型 {preview.dtype}
        {preview.view === 'values' && `、長さ (L2) ${formatNumber(preview.norm)}`}
      </p>
      {preview.view === 'grid' && gridImage && (
        <>
          <PixelCanvas pixels={gridImage} label={`領域 (${preview.row} 行目、${shape})`} />
          <ul aria-label="領域の番号ごとの画素" className="flex flex-wrap gap-3 text-xs">
            {(preview.labels ?? []).map((item) => (
              <li key={item.label} className="flex items-center gap-1">
                <span
                  aria-hidden
                  className="inline-block size-3 rounded-sm"
                  style={{ backgroundColor: `rgb(${labelColor(item.label).join(',')})` }}
                />
                {item.label}
                {names[item.label] ? ` (${names[item.label]})` : ''}: {item.count.toLocaleString()}{' '}
                画素
              </li>
            ))}
          </ul>
        </>
      )}
      {preview.view === 'image' && photo && (
        <PixelCanvas pixels={photo} label={`画像 (${preview.row} 行目、${shape})`} />
      )}
      {preview.shade && <p className="text-xs text-ink-2">{preview.shade}</p>}
      {preview.cut && <p className="text-xs text-ink-2">{preview.cut}</p>}
      {preview.view === 'points' && <PointsPlot preview={preview} />}
      {preview.view === 'points' && note && <p className="text-xs text-ink-2">{note}</p>}
      {preview.view === 'values' && (
        <div>
          <p className="mb-1 text-xs text-ink-3">
            最初の {Math.min(preview.values.length, preview.size)} 個の値 (全 {preview.size} 個)
          </p>
          <p aria-label="最初の値" className="font-mono text-xs break-words">
            {preview.values.map((value) => formatNumber(value)).join(', ')}
          </p>
        </div>
      )}
    </div>
  )
}

/** 配列の出力の結果の, 選んだ行の配列 */
export function ArtifactCard({
  result,
  row,
  onRow,
  names,
  note,
}: {
  result: Result
  row: number | null
  onRow: (row: number) => void
  names: Record<number, string>
  note?: string | null
}) {
  const api = useApi()
  // 行を選んでいなければ, 推論した最初の行
  const first = useQuery({
    queryKey: ['rows', result.id, 'first-ok'],
    queryFn: () => api.rows(result.id, { offset: 0, limit: 1, status: 'ok' }),
    enabled: row === null,
  })
  const firstRow = first.data?.rows[0]?.index
  const shown = row ?? (typeof firstRow === 'number' ? firstRow : null)
  const preview = useQuery({
    queryKey: ['artifact', result.id, shown],
    queryFn: () => api.artifact(result.id, shown ?? 0),
    enabled: shown !== null,
    retry: false,
  })
  const form = result.artifacts?.form ?? result.output_form ?? ''
  const total = result.summary?.rows ?? 0
  const predicted = result.summary?.predicted ?? 0
  return (
    <Card
      title={`1 件の出力 (${formName(form)})`}
      actions={
        shown !== null && (
          <div className="flex gap-2">
            {preview.data?.shade && (
              <a href={api.pictureUrl(result.id, shown)} className={FILE_LINK}>
                <Download className="size-4" aria-hidden />
                .png
              </a>
            )}
            <a href={api.artifactUrl(result.id, shown)} className={FILE_LINK}>
              <Download className="size-4" aria-hidden />
              .npy
            </a>
          </div>
        )
      }
    >
      <div className="mb-3 flex min-w-0 flex-wrap items-center gap-2 text-sm">
        <label htmlFor="artifact-row">行 (#)</label>
        <input
          id="artifact-row"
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
        {preview.data?.name && (
          <span className="min-w-0 font-mono text-xs break-all text-ink-2">
            {preview.data.name}
          </span>
        )}
        {total > 1 && (
          <span className="text-xs text-ink-3">
            0 から {(total - 1).toLocaleString()}{' '}
            の番号で件を選ぶ。「詳しく見る」にある表の「見る」でも選べる。
          </span>
        )}
        <NameNote result={result} />
      </div>
      {first.isPending && row === null && <Spinner />}
      {first.error && row === null && <ErrorBox error={first.error} live={false} />}
      {shown === null && first.isSuccess && (
        <p className="text-sm text-ink-2">推論した行がない。</p>
      )}
      {preview.isPending && shown !== null && <Spinner />}
      {preview.error && <ErrorBox error={preview.error} live={false} />}
      {preview.data && (
        <div className="flex flex-wrap items-start gap-6">
          <InputPictures result={result} row={preview.data.row} />
          {/* 文の長さで下に回らないように, 残りの幅に収める (点群の 3D の図は 640 画素まで,
              ほかの図は 320 画素まで) */}
          <div className="min-w-0 flex-1 basis-80">
            <ArtifactBody preview={preview.data} names={names} note={note} />
          </div>
        </div>
      )}
      {preview.data?.shade && predicted > 1 && (
        <div className="mt-4">
          <PictureFiles id={result.id} count={predicted} />
        </div>
      )}
    </Card>
  )
}
