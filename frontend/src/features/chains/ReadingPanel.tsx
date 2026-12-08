import { useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { useEffect, useId, useMemo, useState } from 'react'

import { useApi } from '../../api/client'
import type { ChainReading, ShapeOptions } from '../../api/types'
import { Button, ErrorBox, Spinner } from '../../components/common'
import { initialDraft, optionsOf, suggestedDraft, type ReadingDraft } from '../../lib/reading'
import { useDebounced } from '../../lib/useDebounced'

/** 読めるかの結果の文 (読めない理由か, 無い列か, 読めた列と行の数) */
function CheckNote({ reading }: { reading: ChainReading }) {
  if (reading.error) {
    return <p className="text-sm text-warning-text">{reading.error}</p>
  }
  if (reading.missing.length > 0) {
    return (
      <p className="text-sm text-warning-text">
        {`モデルが使う列のうち、まだ無い列があります: ${reading.missing.join('、')}。下の表の「推論で使う名前」で、ファイルのどの列かを選んでください。`}
      </p>
    )
  }
  return (
    <p className="text-sm text-good-text">
      {`この読み方で、${reading.columns.length} 列、${reading.rows.toLocaleString()} 行を読めます。`}
    </p>
  )
}

/** ファイルの先頭の行をそのまま見せる表 (列の名前の行とデータの始まる行に印を付ける) */
function RawRows({ rows, draft }: { rows: string[][]; draft: ReadingDraft }) {
  const header = Number.parseInt(draft.headerRow, 10)
  const start = Number.parseInt(draft.dataStart, 10)
  return (
    <div className="max-h-64 overflow-auto rounded-lg border border-line">
      <table className="text-xs">
        <tbody>
          {rows.map((cells, index) => {
            const line = index + 1
            const mark = line === header ? '列の名前' : line === start ? 'データの始まり' : ''
            return (
              <tr
                key={index}
                className={clsx(
                  'border-t border-line first:border-t-0',
                  line === header && 'bg-accent-soft font-medium',
                  line === start && 'bg-surface-2',
                )}
              >
                <th scope="row" className="px-2 py-0.5 text-right font-normal text-ink-3">
                  {line}
                </th>
                <td className="px-2 py-0.5 whitespace-nowrap text-ink-2">{mark}</td>
                {cells.map((cell, position) => (
                  <td key={position} className="max-w-40 truncate px-2 py-0.5 whitespace-nowrap">
                    {cell}
                  </td>
                ))}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

/** 読み方を決める欄 (行の番号, 使う列, 推論で使う名前) */
function ReadingEditor({
  reading,
  draft,
  onChange,
  check,
}: {
  reading: ChainReading
  draft: ReadingDraft
  onChange: (draft: ReadingDraft) => void
  check: { data?: ChainReading; error: Error | null; isFetching: boolean }
}) {
  const id = useId()
  const shape = reading.shape!
  const needs = reading.needs.map((need) => need.column)
  const named = new Set(
    Object.values(draft.columns)
      .filter((column) => column.use)
      .map((column) => column.name.trim()),
  )
  const setColumn = (position: number, value: Partial<{ use: boolean; name: string }>) =>
    onChange({
      ...draft,
      columns: {
        ...draft.columns,
        [position]: { ...draft.columns[position]!, ...value },
      },
    })
  return (
    <div className="mt-3 flex flex-col gap-3">
      <p className="text-sm text-ink-2">
        ファイルの先頭の行です。行の番号は、空の行も数えて上から何行目かです。
      </p>
      <RawRows rows={shape.rows} draft={draft} />
      <div className="flex flex-wrap gap-4">
        <label className="text-xs font-medium text-ink-2">
          列の名前の行
          <input
            type="number"
            min={1}
            value={draft.headerRow}
            onChange={(event) => onChange({ ...draft, headerRow: event.target.value })}
            className="mt-1 block h-8 w-28 rounded-lg border border-line bg-surface px-2 text-sm"
          />
        </label>
        <label className="text-xs font-medium text-ink-2">
          データの始まる行
          <input
            type="number"
            min={1}
            value={draft.dataStart}
            onChange={(event) => onChange({ ...draft, dataStart: event.target.value })}
            className="mt-1 block h-8 w-28 rounded-lg border border-line bg-surface px-2 text-sm"
          />
        </label>
      </div>
      {needs.length > 0 && (
        <p className="text-sm">
          {'モデルが使う列: '}
          {needs.map((column, index) => (
            <span key={column}>
              {index > 0 && '、'}
              <span className={named.has(column) ? 'text-good-text' : 'text-warning-text'}>
                {named.has(column) ? column : `${column} (まだ無い)`}
              </span>
            </span>
          ))}
        </p>
      )}
      <div className="max-h-96 overflow-auto rounded-lg border border-line">
        <table className="w-full text-sm">
          <thead className="sticky top-0 z-10 bg-surface-2 text-xs">
            <tr>
              <th scope="col" className="px-2 py-1 text-left">
                使う
              </th>
              <th scope="col" className="px-2 py-1 text-left">
                列
              </th>
              <th scope="col" className="px-2 py-1 text-left">
                列の名前の行
              </th>
              <th scope="col" className="px-2 py-1 text-left">
                補足
              </th>
              <th scope="col" className="px-2 py-1 text-left">
                値の例
              </th>
              <th scope="col" className="px-2 py-1 text-left">
                推論で使う名前
              </th>
            </tr>
          </thead>
          <tbody>
            {shape.columns.map((column) => {
              const value = draft.columns[column.position] ?? { use: false, name: column.header }
              const label = `左から ${column.position + 1} 列目`
              return (
                <tr key={column.position} className="border-t border-line">
                  <td className="px-2 py-1">
                    <input
                      type="checkbox"
                      checked={value.use}
                      aria-label={`${label}を使う`}
                      onChange={(event) =>
                        setColumn(column.position, { use: event.target.checked })
                      }
                    />
                  </td>
                  <td className="px-2 py-1 whitespace-nowrap text-ink-2">{label}</td>
                  <td className="px-2 py-1">{column.header}</td>
                  <td className="px-2 py-1 text-ink-2">{column.note}</td>
                  <td className="px-2 py-1 text-ink-2">{column.values.join('、')}</td>
                  <td className="px-2 py-1">
                    <input
                      list={`${id}-needs`}
                      value={value.name}
                      disabled={!value.use}
                      aria-label={`${label}の推論で使う名前`}
                      onChange={(event) => setColumn(column.position, { name: event.target.value })}
                      className="h-7 w-44 rounded-md border border-line bg-surface px-2 text-sm disabled:opacity-50"
                    />
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
        <datalist id={`${id}-needs`}>
          {needs.map((column) => (
            <option key={column} value={column} />
          ))}
        </datalist>
      </div>
      <div role="status">
        {check.isFetching && !check.data && <Spinner label="読めるかを確認しています" />}
        {check.error && <ErrorBox error={check.error} live={false} />}
        {check.data && <CheckNote reading={check.data} />}
      </div>
    </div>
  )
}

/**
 * 読み方の欄の中身. 読めないか列が足りなければ, 欄を開いておく. 欄を開いている間は,
 * 決めた読み方を onOptions で返す (閉じていれば undefined で, 学習のときの読み方のまま)
 */
function ReadingBody({
  problem,
  bundles,
  file,
  reading,
  onOptions,
}: {
  problem: string
  bundles: Record<string, string>
  file: string
  reading: ChainReading
  onOptions: (options: ShapeOptions | undefined, ready: boolean) => void
}) {
  const api = useApi()
  const [editing, setEditing] = useState(
    () => Boolean(reading.shape) && (reading.error != null || reading.missing.length > 0),
  )
  const [draft, setDraft] = useState<ReadingDraft | null>(() => initialDraft(reading))
  const options = useMemo(() => (editing && draft ? optionsOf(draft) : undefined), [editing, draft])
  const asked = useDebounced(options, 400)
  const check = useQuery({
    queryKey: ['chain-reading', problem, bundles, file, asked],
    queryFn: () => api.chainReading(problem, { bundles, source: file, options: asked }),
    enabled: asked !== undefined,
    placeholderData: (before) => before,
  })
  const fits = Boolean(check.data && !check.data.error && check.data.missing.length === 0)
  useEffect(() => {
    onOptions(options, options === undefined || (fits && asked === options))
  }, [options, fits, asked, onOptions])
  // 欄が無くなったら, 学習のときの読み方に戻す
  useEffect(() => () => onOptions(undefined, true), [onOptions])

  if (!editing || !draft || !reading.shape) {
    return (
      <div className="mt-2">
        {reading.error || reading.missing.length > 0 ? (
          <>
            <CheckNote reading={reading} />
            {!reading.shape && (
              <p className="mt-1 text-sm text-ink-2">
                このファイルは、画面で読み方を決められる形 (CSV など) ではありません。
              </p>
            )}
          </>
        ) : (
          <p className="text-sm">
            {`学習のときと同じ読み方で読めます (${reading.rows.toLocaleString()} 行)。`}
          </p>
        )}
        {reading.shape && (
          <Button className="mt-2" onClick={() => setEditing(true)}>
            読み方を変える
          </Button>
        )}
      </div>
    )
  }
  return (
    <>
      {reading.error ? (
        <p className="mt-2 text-sm text-ink-2">
          {`学習のときの読み方では読めません。${reading.error.replace(/^「[^」]*」の段の読み方で読めません: /, '')}下の欄に、このファイルから作った読み方の案を入れました。使う列と名前を確かめてから推論してください。`}
        </p>
      ) : (
        <p className="mt-2 text-sm text-ink-2">
          このファイルの読み方を決めてください。推論にはこの読み方を使います。
        </p>
      )}
      <ReadingEditor reading={reading} draft={draft} onChange={setDraft} check={check} />
      <div className="mt-3 flex flex-wrap gap-2">
        <Button onClick={() => setDraft(suggestedDraft(reading))}>ファイルから案を作る</Button>
        <Button
          variant="ghost"
          onClick={() => {
            setEditing(false)
            setDraft(initialDraft(reading))
          }}
        >
          学習のときの読み方に戻す
        </Button>
      </div>
    </>
  )
}

/**
 * 推論するファイルの読み方. 学習のときの読み方で読めるかを確かめ, 読めないか列が
 * 足りなければ, 読み方を決める欄を開く
 */
export function ReadingPanel({
  problem,
  bundles,
  source,
  onOptions,
}: {
  problem: string
  bundles: Record<string, string>
  source: string
  onOptions: (options: ShapeOptions | undefined, ready: boolean) => void
}) {
  const api = useApi()
  const file = useDebounced(source.trim(), 400)
  const base = useQuery({
    queryKey: ['chain-reading', problem, bundles, file],
    queryFn: () => api.chainReading(problem, { bundles, source: file }),
    enabled: file !== '',
  })
  if (file === '') return null
  return (
    <div className="mt-4 rounded-lg border border-line p-4">
      <h3 className="text-[15px] font-bold">読み方を決める</h3>
      {base.isPending && <Spinner label="ファイルを確認しています" />}
      {base.error && <ErrorBox error={base.error} live={false} />}
      {base.data && (
        // ファイルか段の推論パッケージが替わったら, 欄を作り直す
        <ReadingBody
          key={base.dataUpdatedAt}
          problem={problem}
          bundles={bundles}
          file={file}
          reading={base.data}
          onOptions={onOptions}
        />
      )}
    </div>
  )
}
