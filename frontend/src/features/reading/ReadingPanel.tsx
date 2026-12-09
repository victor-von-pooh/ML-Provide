import { useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { useEffect, useId, useMemo, useState } from 'react'

import { useApi } from '../../api/client'
import type { FileReading, ShapeOptions } from '../../api/types'
import { Button, ErrorBox, Spinner } from '../../components/common'
import { initialDraft, optionsOf, type ReadingDraft } from '../../lib/reading'
import { useDebounced } from '../../lib/useDebounced'

/**
 * 読み方を確認する相手. 段をつなぐ推論は問題と段ごとの推論パッケージ, 推論パッケージ 1 つの推論は
 * その推論パッケージ
 */
export type ReadingTarget =
  { problem: string; bundles: Record<string, string> } | { bundle: string }

/** 読み方の確認を API に聞く (options を省くと学習のときの読み方のまま) */
function useCheck(target: ReadingTarget) {
  const api = useApi()
  return (file: string, options?: ShapeOptions) =>
    'bundle' in target
      ? api.bundleReading(target.bundle, { source: file, options })
      : api.chainReading(target.problem, { bundles: target.bundles, source: file, options })
}

/** 列がそろうかを確認できないときに添える文 (学習のデータの列が分からない推論パッケージ) */
const UNKNOWN_COLUMNS = 'ただし、モデルが使う列がそろっているかは、推論のときに分かります。'

/**
 * 読めない理由の文. API の理由 (頭なし) を, どの段で, どの読み方で読めなかったかにつなぐ. edited は
 * 欄で決めた読み方で確認したか. 段をつなぐ画面と推論パッケージ 1 つの画面で, 同じ文にするため.
 * 読み方でない理由 (段ごとに読んだ行の数が違うなど) は, 頭を付けずにそのまま出す
 */
function reasonText(reading: FileReading, edited: boolean): string {
  // この欄が「読み方を決める」なので, そこへ案内する ML-EDA の文は除く
  const reason = (reading.error ?? '').replace(/「読み方を決める」で[^。]*。/, '')
  // 偽のときだけ頭を外す (古い API などで値が無いときは, 読み方の理由として扱う)
  if (reading.by_reading === false) return reason
  const part = reading.part ? `「${reading.part}」の段を` : null
  const head = edited
    ? part
      ? `${part}この読み方で読むと、`
      : 'この読み方では、'
    : part
      ? `${part}学習のときの読み方で読むと、`
      : '学習のときの読み方では、'
  return `${head}${reason}`
}

/** 読めるかの結果の文 (読めない理由か, 無い列か, 読めた列と行の数) */
function CheckNote({ reading, edited }: { reading: FileReading; edited: boolean }) {
  if (reading.error) {
    return <p className="text-sm text-warning-text">{reasonText(reading, edited)}</p>
  }
  if (reading.missing.length > 0) {
    return (
      <p className="text-sm text-warning-text">
        {`モデルが使う列のうち、ファイルに無い列があります: ${reading.missing.join('、')}。下の表で、その列にあたるファイルの列を探してください。見つけた列の行で「使う」に印を付け、「推論で使う名前」${
          reading.missing.length === 1
            ? `に ${reading.missing[0]} と入れてください。`
            : `には、見つけた列にあたる名前 (${reading.missing.join('、')} のどれか) を入れてください。`
        }`}
      </p>
    )
  }
  if (!reading.columns_known) {
    return (
      <p className="text-sm text-ink-2">
        {`この読み方で、${reading.columns.length} 列、${reading.rows.toLocaleString()} 行を読めました。${UNKNOWN_COLUMNS}`}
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
      <table className="text-xs" aria-label="ファイルの先頭の行">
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
  shape,
  draft,
  onChange,
  check,
}: {
  reading: FileReading
  shape: NonNullable<FileReading['shape']>
  draft: ReadingDraft
  onChange: (draft: ReadingDraft) => void
  check: { data?: FileReading; error: Error | null; checking: boolean }
}) {
  const id = useId()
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
        [position]: { use: false, name: '', ...draft.columns[position], ...value },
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
                {named.has(column) ? column : `${column} (ファイルに無い)`}
              </span>
            </span>
          ))}
        </p>
      )}
      <div className="max-h-96 overflow-auto rounded-lg border border-line">
        <table className="w-full text-sm" aria-label="ファイルの列と推論で使う名前">
          <thead className="sticky top-0 z-10 bg-surface-2 text-xs">
            <tr>
              <th scope="col" className="px-2 py-1 text-left">
                使う
              </th>
              <th scope="col" className="px-2 py-1 text-left">
                列
              </th>
              <th scope="col" className="px-2 py-1 text-left">
                ファイルの列の名前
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
                      aria-label={`${label} (${column.header || '名前なし'}) を使う`}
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
                      aria-label={`${label} (${column.header || '名前なし'}) の推論で使う名前`}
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
        {check.checking && <p className="text-sm text-ink-2">読み方を確認しています。</p>}
        {check.error && <ErrorBox error={check.error} live={false} />}
        {!check.checking && check.data && <CheckNote reading={check.data} edited />}
      </div>
    </div>
  )
}

/**
 * 読み方の欄の中身. 読めないとき, または列が足りないときは, 欄を開いておく. 欄を開いている間は,
 * 決めた読み方を onOptions で返す (閉じていれば undefined で, 学習のときの読み方のまま)
 */
function ReadingBody({
  target,
  file,
  reading,
  onOptions,
}: {
  target: ReadingTarget
  file: string
  reading: FileReading
  onOptions: (options: ShapeOptions | undefined, ready: boolean) => void
}) {
  const ask = useCheck(target)
  const [editing, setEditing] = useState(
    () => Boolean(reading.shape) && (reading.error != null || reading.missing.length > 0),
  )
  const [draft, setDraft] = useState<ReadingDraft | null>(() => initialDraft(reading))
  const options = useMemo(() => (editing && draft ? optionsOf(draft) : undefined), [editing, draft])
  const asked = useDebounced(options, 400)
  const check = useQuery({
    queryKey: ['reading', target, file, asked],
    queryFn: () => ask(file, asked),
    enabled: asked !== undefined,
    placeholderData: (before) => before,
  })
  // 確認が返るまで (欄を変えて待つ間と, 前の結果を出している間) は, 前の結果で読めるとしない
  const checking = options !== undefined && (asked !== options || check.isFetching)
  const fits = Boolean(
    !checking &&
    !check.isPlaceholderData &&
    check.data &&
    !check.data.error &&
    check.data.missing.length === 0,
  )
  useEffect(() => {
    onOptions(options, options === undefined || fits)
  }, [options, fits, onOptions])

  if (!editing || !draft || !reading.shape) {
    return (
      <div className="mt-2">
        {reading.error || reading.missing.length > 0 ? (
          <>
            <CheckNote reading={reading} edited={false} />
            {!reading.shape && (
              <p className="mt-1 text-sm text-ink-2">
                このファイルは、画面で読み方を決められません。学習のときと同じ形のファイルを選んでください。
              </p>
            )}
          </>
        ) : (
          <p className="text-sm">
            {reading.columns_known
              ? `学習のときと同じ読み方で読めます (${reading.rows.toLocaleString()} 行)。`
              : `学習のときと同じ読み方で ${reading.rows.toLocaleString()} 行を読めました。${UNKNOWN_COLUMNS}`}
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
      {reading.error != null ? (
        <p className="mt-2 text-sm text-ink-2">
          {`${reasonText(reading, false)}下の欄に、このファイルから作った読み方の案を入れました。列の名前の行、データの始まる行、使う列と名前を確認してください。`}
        </p>
      ) : (
        <p className="mt-2 text-sm text-ink-2">
          このファイルの読み方を決めてください。推論にはこの読み方を使います。
        </p>
      )}
      <ReadingEditor
        reading={reading}
        shape={reading.shape}
        draft={draft}
        onChange={setDraft}
        check={{ data: check.data, error: check.error, checking }}
      />
      <div className="mt-3 flex flex-wrap gap-2">
        <Button onClick={() => setDraft(initialDraft(reading, true))}>ファイルから案を作る</Button>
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
 * 推論するファイルの読み方. 学習のときの読み方で読めるかを確認し, 読めないとき, または列が
 * 足りないときは, 読み方を決める欄を開く. ファイルを打っている間と確認している間は, 推論の
 * ボタンを押せないようにする (前のファイルの読み方を新しいファイルに渡さないため)
 */
export function ReadingPanel({
  target,
  source,
  onOptions,
}: {
  target: ReadingTarget
  source: string
  onOptions: (options: ShapeOptions | undefined, ready: boolean) => void
}) {
  const ask = useCheck(target)
  const file = useDebounced(source.trim(), 400)
  const base = useQuery({
    queryKey: ['reading', target, file],
    queryFn: () => ask(file),
    enabled: file !== '',
  })
  // 欄の中身を出すのは, 打ち終えたファイルを確認し終えたときだけ
  const pending = source.trim() !== file || (file !== '' && base.isPending)
  const shown = !pending && base.data != null
  useEffect(() => {
    // 欄の中身が無い間は, 学習のときの読み方のまま (確認の途中なら押せない)
    if (!shown) onOptions(undefined, !pending)
  }, [shown, pending, onOptions])
  if (file === '' && !pending) return null
  return (
    <div className="mt-4 rounded-lg border border-line p-4">
      <h3 className="text-[15px] font-bold">読み方を決める</h3>
      {pending && <Spinner label="ファイルを確認しています" />}
      {!pending && base.error && <ErrorBox error={base.error} live={false} />}
      {shown && (
        // ファイルか推論パッケージが変わったら, 欄を作り直す
        <ReadingBody
          key={`${file}\n${JSON.stringify(target)}`}
          target={target}
          file={file}
          reading={base.data!}
          onOptions={onOptions}
        />
      )}
    </div>
  )
}
