import { keepPreviousData, useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { Download } from 'lucide-react'
import { useState } from 'react'

import { useApi } from '../../api/client'
import type { Result } from '../../api/types'
import { ArrayCompare, type ArraySelection, type ComparePanel } from '../../components/array-view'
import { clampSlice, formatArrayValue, sliceSizes } from '../../components/array-view-utils'
import { Card, ErrorBox, Spinner } from '../../components/common'
import {
  channelParts,
  errorHeading,
  gapText,
  isUnscaled,
  placeText,
  worstColumn,
} from '../../lib/arrays'
import { evaluationColumnName } from '../../lib/labels'
import { NameNote } from './NameNote'
import { RunFiles } from './RunFiles'
import { ShapeFile } from './ShapeFile'

/** 外れの大きい件として 1 度に並べる数 */
const WORST = 5

/** 初めに見せるチャンネルと切り口 */
const FIRST: ArraySelection = { channel: 0, slice: [] }

/**
 * 数値の配列の結果の, 選んだ 1 件の入力, 正解, 予測, 差. 正解と予測は同じ色の範囲で, 差は 0 を中心に
 * した 2 色で描く. 複素数の配列は大きさと位相を切り替えて見せ, 差は大きさと位相の両方のずれが入る
 * 差の大きさを見せる. 正解と比べられる結果では, 誤差の大きい件から順に開けるようにし, 初めに最も外れた件を
 * 出す (どの件のどこがどれだけ外れるかを見て, 使ってよいかを決めるため)
 */
export function ArrayCard({
  result,
  row,
  onRow,
  explained,
}: {
  result: Result
  row: number | null
  onRow: (row: number) => void
  /** 正解と比べていない理由を, 結論の理由の欄に出しているか (同じ文を 2 か所に出さないため) */
  explained: boolean
}) {
  const api = useApi()
  const [output, setOutput] = useState<ArraySelection>(FIRST)
  const [input, setInput] = useState<ArraySelection>(FIRST)
  // 外れの大きい件の, 今並べている 1 つ目の順位 (0 から)
  const [rank, setRank] = useState(0)
  const channels = result.output_array?.channels ?? []
  // 複素数の予測では, 元のチャンネル 1 つを大きさと位相の 2 つに分けて選ぶ. 差と誤差は元のチャンネルごと
  const parts = channelParts(result.output_array?.dtype)
  const own = Math.floor(output.channel / parts)
  const channel = channels[own]
  // 元の単位の値でない予測の誤差は, 元の単位の正解と比べた数なので使わない
  const unscaled = isUnscaled(result.value_unit)
  const compared = !unscaled && typeof result.truth_metric?.value === 'number'
  const ranked = result.truth_metric?.rows ?? 0
  const sort = worstColumn(result.columns ?? [], channel)
  // 外れの大きい件 (見ているチャンネルの RMSE の大きい順)
  const worst = useQuery({
    queryKey: ['rows', result.id, 'worst', sort, rank],
    queryFn: () =>
      api.rows(result.id, { offset: rank, limit: WORST, status: 'ok', sort, descending: true }),
    enabled: compared,
    placeholderData: keepPreviousData,
  })
  // 誤差が無ければ, 推論した最初の件
  const first = useQuery({
    queryKey: ['rows', result.id, 'first-ok'],
    queryFn: () => api.rows(result.id, { offset: 0, limit: 1, status: 'ok' }),
    enabled: row === null && !compared,
  })
  const opening = compared ? worst : first
  const openingRow = opening.data?.rows[0]?.index
  const shown = row ?? (typeof openingRow === 'number' ? openingRow : null)
  const views = useQuery({
    queryKey: ['arrays', result.id, shown, 'output', output.channel, output.slice.join(',')],
    queryFn: () => api.resultArrays(result.id, shown ?? 0, { side: 'output', ...output }),
    enabled: shown !== null,
    retry: false,
    // 同じ件のチャンネルと切り口を選び直す間だけ, 前の図を出したままにする
    placeholderData: (previous) => (previous?.row === shown ? previous : undefined),
  })
  const given = useQuery({
    queryKey: ['arrays', result.id, shown, 'input', input.channel, input.slice.join(',')],
    queryFn: () => api.resultArrays(result.id, shown ?? 0, { side: 'input', ...input }),
    enabled: shown !== null,
    retry: false,
    placeholderData: (previous) => (previous?.row === shown ? previous : undefined),
  })
  /** 件を選ぶ前に並びが替わっても, 見ている件を変えない */
  const keep = () => {
    if (row === null && shown !== null) onRow(shown)
  }
  const select = (next: ArraySelection) => {
    keep()
    // チャンネルを替えると外れの順も替わるので, 並べる件を初めに戻す
    const chosen = Math.floor(next.channel / parts)
    if (chosen !== own) setRank(0)
    setOutput(next)
    // 入力が出力と同じ形なら, 入力も同じチャンネルと切り口にする (違う所どうしを見比べないため).
    // 入力だけを替えることもできる. 複素数なのが片方だけなら, 元のチャンネルだけを合わせる
    const shapes = [given.data?.panels.input?.shape, views.data?.panels.prediction?.shape]
    if (shapes[0] && String(shapes[0]) === String(shapes[1])) {
      const inputs = channelParts(result.input_dtype)
      const part = inputs === parts ? next.channel : input.channel
      setInput({ ...next, channel: chosen * inputs + (part % inputs) })
    }
  }
  /** 差の図のチャンネルは分ける前のものなので, 見ている大きさか位相のまま替える */
  const selectOwn = (next: ArraySelection) =>
    select({ ...next, channel: next.channel * parts + (output.channel % parts) })
  const turn = (next: number) => {
    keep()
    setRank(next)
  }
  const total = result.summary?.rows ?? 0
  const found = views.data?.panels
  const panels: ComparePanel[] = []
  const add = (
    key: 'input' | 'target' | 'prediction' | 'diff',
    title: string,
    options: Partial<ComparePanel> = {},
  ) => {
    const data = key === 'input' ? given.data?.panels.input : found?.[key]
    if (!data) return
    const selection = key === 'input' ? input : output
    panels.push({
      key,
      title,
      data,
      channel: selection.channel,
      slice: clampSlice(selection.slice, sliceSizes(data.shape)),
      onSelect: key === 'input' ? setInput : select,
      ...options,
    })
  }
  // 元の単位の値でない予測は, 正解と同じ色の範囲にしない (単位が違い, 片方が 1 色に潰れるため)
  const group = unscaled ? undefined : 'output'
  // 件の名前のファイルを計算に使わない式では, 図にした側の名前と場所を添える
  const side = given.data?.given
  add('input', side ? `入力「${side.name}」` : '入力', { note: side?.place ?? undefined })
  add('target', '正解', { group })
  add('prediction', unscaled ? '予測 (元の単位でない値)' : '予測', { group })
  if (parts === 1) add('diff', '差 (予測 − 正解)', { tone: 'diff' })
  else {
    add('diff', '差の大きさ (|予測 − 正解|)', {
      channel: own,
      onSelect: selectOwn,
      note: '大きさのずれと位相のずれの両方が入ります。',
    })
  }
  // 見ているチャンネルの誤差と, 差が最も大きい所 (読み直す間は, 前のチャンネルの数を新しい名前で出さない)
  const now = views.isPlaceholderData ? undefined : views.data
  const errors = (['rmse', 'mae', 'relative_l2'] as const).flatMap((metric) => {
    const value = now?.errors?.[metric]
    return typeof value === 'number'
      ? [`${evaluationColumnName('items', metric)} ${formatArrayValue(value)}`]
      : []
  })
  const gap = now?.gap
  // 空間が 3 次元以上のとき, 差が最も大きい所が, 今の切り口に写っていないか
  const gapSlice = gap?.place.slice(0, -2) ?? []
  const hidden = gapSlice.some((at, axis) => at !== (found?.diff?.slice?.[axis] ?? 0))
  const of = channels.length > 1 && channel ? ` (${channel})` : ''
  // 正解と比べていない理由が全ての件に共通なら, 結論の理由の欄に任せて短く言う
  const note = views.data?.note ?? null
  const common = note !== null && note === result.truth_metric?.reason
  const notes = [
    common && explained ? '正解と比べられないので、入力と予測だけを並べています。' : note,
    given.data?.note ?? null,
  ].filter((text): text is string => !!text)
  const titles = worst.data?.titles ?? []
  const picks = (worst.data?.rows ?? []).filter((item) => typeof item[sort] === 'number')
  return (
    <Card
      title={compared || found?.target ? '1 件ごとの入力、正解、予測' : '1 件ごとの入力と予測'}
      actions={
        shown !== null &&
        views.data && (
          <a
            href={api.artifactUrl(result.id, shown)}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2"
          >
            <Download className="size-4" aria-hidden />
            予測の .npy
          </a>
        )
      }
    >
      <div className="mb-3 flex flex-col gap-2 text-sm">
        {compared && ranked > 1 && picks.length > 0 && (
          <div
            role="group"
            aria-label={`外れの大きい件 (${errorHeading(sort)} の大きい順)`}
            className="flex min-w-0 flex-wrap items-center gap-1.5"
          >
            <span className="text-xs text-ink-2">
              外れの大きい件 ({errorHeading(sort)} の大きい順)
            </span>
            {picks.map((item, at) => {
              const index = Number(item.index)
              return (
                <button
                  key={index}
                  type="button"
                  aria-pressed={index === shown}
                  title={titles[at] ?? undefined}
                  onClick={() => onRow(index)}
                  className={clsx(
                    'h-7 rounded-lg border px-2 text-xs tabular-nums',
                    index === shown
                      ? 'border-accent bg-surface-2 font-medium'
                      : 'border-line hover:bg-surface-2',
                  )}
                >
                  #{index}{' '}
                  <span className="text-ink-3">{formatArrayValue(Number(item[sort]))}</span>
                </button>
              )
            })}
            {ranked > WORST && (
              <span className="flex gap-1.5">
                {(
                  [
                    ['前', rank - WORST],
                    ['次', rank + WORST],
                  ] as const
                ).map(([word, next]) => (
                  <button
                    key={word}
                    type="button"
                    disabled={next < 0 || next >= ranked}
                    onClick={() => turn(next)}
                    className="h-7 rounded-lg px-2 text-xs text-accent-text hover:bg-surface-2 disabled:text-ink-3 disabled:opacity-50"
                  >
                    {word}の {WORST} 件
                  </button>
                ))}
              </span>
            )}
          </div>
        )}
        <div className="flex min-w-0 flex-wrap items-center gap-2">
          <label htmlFor="artifact-row">件 (#)</label>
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
          {views.data?.name && (
            <span className="min-w-0 font-mono text-xs break-all text-ink-2">
              {views.data.name}
            </span>
          )}
        </div>
        <NameNote result={result} />
        <RunFiles result={result} />
      </div>
      {opening.isPending && row === null && <Spinner />}
      {opening.error && row === null && <ErrorBox error={opening.error} live={false} />}
      {shown === null && opening.isSuccess && (
        <p className="text-sm text-ink-2">推論できた件がありません。</p>
      )}
      {shown !== null && (views.isPending || given.isPending) && (
        <Spinner label="配列を読み込んでいます" />
      )}
      {views.error && <ErrorBox error={views.error} live={false} />}
      {/* 無い件の番号などでは, 入力と出力が同じエラーになる. 同じ文を 2 度出さない */}
      {given.error && given.error.message !== views.error?.message && (
        <ErrorBox error={given.error} live={false} />
      )}
      {views.data && !given.isPending && (
        <div className="flex flex-col gap-3">
          {shown !== null && <ShapeFile result={result} row={shown} />}
          {found?.diff && (
            <div className="text-sm tabular-nums">
              {(views.isPlaceholderData || errors.length > 0) && (
                <p>
                  この件の誤差{of}: {views.isPlaceholderData ? '読み込み中' : errors.join('、')}
                </p>
              )}
              {gap && (
                <p>
                  差が最も大きい所{of}: {placeText(found.diff.shape, gap.place)} ({gapText(gap)})
                  {hidden && (
                    <button
                      type="button"
                      onClick={() => select({ channel: output.channel, slice: gapSlice })}
                      className="ml-2 text-accent-text underline"
                    >
                      この切り口を見る
                    </button>
                  )}
                </p>
              )}
            </div>
          )}
          {/* 4 つを 1 列に並べられない幅では, 3 つと 1 つに分かれないように 2 つずつにする */}
          <div className="@container">
            <div className={clsx(panels.length === 4 && '@max-[68.4rem]:max-w-[44rem]')}>
              <ArrayCompare label="入力、正解、予測、差" panels={panels} />
            </div>
          </div>
          {notes.map((text) => (
            <p key={text} className="text-sm text-ink-2">
              {text}
            </p>
          ))}
        </div>
      )}
    </Card>
  )
}
