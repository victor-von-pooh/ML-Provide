import { useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { type ReactNode, useEffect, useId, useMemo, useState } from 'react'

import { useApi } from '../../api/client'
import type { ChainPart, FileReading, ShapeOptions } from '../../api/types'
import { Button, ErrorBox, Spinner } from '../../components/common'
import { partTitleOf } from '../../lib/chain'
import { optionName } from '../../lib/labels'
import {
  choicesWith,
  ENCODING_CHOICES,
  initialDraft,
  optionsOf,
  SEP_CHOICES,
  textOf,
  textOrigin,
  type ReadingDraft,
  type TextChoice,
} from '../../lib/reading'
import { useDebounced } from '../../lib/useDebounced'

/**
 * 読み方を確認する相手. 段をつなぐ推論は問題と段ごとの推論パッケージ, 推論パッケージ 1 つの推論は
 * その推論パッケージ. parts は段の並びで, 読めない理由の文で段を「2 段目「傘」」の形で呼ぶのに使う
 */
export type ReadingTarget =
  | { problem: string; bundles: Record<string, string>; parts?: Pick<ChainPart, 'index' | 'id'>[] }
  | { bundle: string }

/** 段の並び (段をつなぐ推論だけ. 推論パッケージ 1 つの推論は空) */
function partsOf(target: ReadingTarget): Pick<ChainPart, 'index' | 'id'>[] {
  return 'parts' in target ? (target.parts ?? []) : []
}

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
 * 読み方でない理由 (段ごとに読んだ行の数が違うなど) は, 頭を付けずにそのまま出す. 段は parts
 * (段の並び) から「2 段目「傘」」の形で呼ぶ (段のカードの題と同じ形)
 */
function reasonText(
  reading: FileReading,
  edited: boolean,
  parts: Pick<ChainPart, 'index' | 'id'>[],
): string {
  // この欄が「読み方を決める」なので, そこへ案内する ML-EDA の文は除く
  const reason = (reading.error ?? '').replace(/「読み方を決める」で[^。]*。/, '')
  // 偽のときだけ頭を外す (古い API などで値が無いときは, 読み方の理由として扱う)
  if (reading.by_reading === false) return reason
  const part = reading.part ? `${partTitleOf(parts, reading.part)}を` : null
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
function CheckNote({
  reading,
  edited,
  parts,
}: {
  reading: FileReading
  edited: boolean
  parts: Pick<ChainPart, 'index' | 'id'>[]
}) {
  if (reading.error) {
    return <p className="text-sm text-warning-text">{reasonText(reading, edited, parts)}</p>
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
    <div className="max-h-64 relative overflow-auto rounded-lg border border-line">
      <table className="text-xs" aria-label="ファイルの先頭の行">
        <tbody>
          {rows.map((cells, index) => {
            const line = index + 1
            // 列の名前の行の印は, ML-EDA の読み込みの設定 header の名前 (「列の名前の行」)
            const mark =
              line === header ? optionName('header') : line === start ? 'データの始まり' : ''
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

/**
 * 文字コードと区切り文字を選ぶ項目. 変えると, 選んだ値で読み方の案を作り直す. 項目の下に, 今の値が
 * 学習のときに選んだ値か, ファイルから推定した値か, ここで選んだ値かを書く
 */
function TextFields({
  reading,
  chosen,
  focus,
  onText,
}: {
  reading: FileReading
  chosen: Partial<TextChoice> | null
  focus: keyof TextChoice | null
  onText: (text: Partial<TextChoice>, key: keyof TextChoice) => void
}) {
  // 見せるのは今の値 (選んだ項目は選んだ値). 選び直したときは, 変えた項目だけを返す
  const value = { ...textOf(reading), ...chosen }
  // 選んだ区切り文字で列が 1 つしかないときは, 区切り文字が合っていない見込みが高い
  const oneColumn = chosen?.sep !== undefined && reading.shape?.columns.length === 1
  const fields = [
    { key: 'encoding' as const, label: optionName('encoding'), choices: ENCODING_CHOICES },
    { key: 'sep' as const, label: optionName('sep'), choices: SEP_CHOICES },
  ]
  return (
    <div className="flex flex-wrap gap-4">
      {fields.map((field) => (
        <label key={field.key} className="text-xs font-medium text-ink-2">
          {field.label}
          <select
            value={value[field.key]}
            autoFocus={focus === field.key}
            onChange={(event) => onText({ ...chosen, [field.key]: event.target.value }, field.key)}
            className="mt-1 block h-8 w-48 rounded-lg border border-line bg-surface px-2 text-sm"
          >
            {value[field.key] === '' && <option value="">分からない</option>}
            {choicesWith(field.choices, value[field.key]).map((choice) => (
              <option key={choice.value} value={choice.value}>
                {choice.label}
              </option>
            ))}
          </select>
          <span className="mt-1 block font-normal text-ink-3">
            {textOrigin(field.key, reading, chosen)}
          </span>
        </label>
      ))}
      {oneColumn && (
        <p className="w-full text-sm text-warning-text">
          この区切り文字では列が 1 つしかありません。区切り文字が合っていない可能性があります。
        </p>
      )}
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
  text,
  parts,
}: {
  reading: FileReading
  shape: NonNullable<FileReading['shape']>
  draft: ReadingDraft
  onChange: (draft: ReadingDraft) => void
  check: { data?: FileReading; error: Error | null; checking: boolean }
  text: ReactNode
  parts: Pick<ChainPart, 'index' | 'id'>[]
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
      {text}
      <p className="text-sm text-ink-2">
        ファイルの先頭の行です。行の番号は、空の行も数えて上から何行目かです。
      </p>
      <RawRows rows={shape.rows} draft={draft} />
      <div className="flex flex-wrap gap-4">
        <label className="text-xs font-medium text-ink-2">
          {optionName('header')}
          <input
            type="number"
            min={1}
            value={draft.headerRow}
            onChange={(event) => onChange({ ...draft, headerRow: event.target.value })}
            className="mt-1 block h-8 w-28 rounded-lg border border-line bg-surface px-2 text-sm"
          />
        </label>
        <label className="text-xs font-medium text-ink-2">
          {optionName('data_start')}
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
      <div className="max-h-96 relative overflow-auto rounded-lg border border-line">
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
        {!check.checking && check.data && <CheckNote reading={check.data} edited parts={parts} />}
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
  chosen,
  focus,
  onText,
}: {
  target: ReadingTarget
  file: string
  reading: FileReading
  onOptions: (options: ShapeOptions | undefined, ready: boolean) => void
  /** 欄で選んだ文字コードと区切り文字 (変えた項目だけ. 選んでいなければ null) */
  chosen: Partial<TextChoice> | null
  /** 作り直した後に戻す, 選んだ項目 */
  focus: keyof TextChoice | null
  onText: (text: Partial<TextChoice> | null, key: keyof TextChoice | null) => void
}) {
  const ask = useCheck(target)
  // 文字コードか区切り文字を選んだ後は, 作り直した案で欄を開く
  const [editing, setEditing] = useState(
    () =>
      chosen !== null ||
      (Boolean(reading.shape) && (reading.error != null || reading.missing.length > 0)),
  )
  const [draft, setDraft] = useState<ReadingDraft | null>(() =>
    initialDraft(reading, chosen !== null),
  )
  const options = useMemo(
    () => (editing && draft ? { ...optionsOf(draft), ...(chosen ?? {}) } : undefined),
    [editing, draft, chosen],
  )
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
  // 選んだ文字コードと区切り文字で案を作れないときは, 学習のときの読み方で推論させない
  const unusable = chosen !== null && !reading.shape
  useEffect(() => {
    onOptions(options, !unusable && (options === undefined || fits))
  }, [options, fits, unusable, onOptions])

  const text = (
    <TextFields
      reading={reading}
      chosen={chosen}
      focus={focus}
      onText={(next, key) => onText(next, key)}
    />
  )
  if (chosen !== null && !reading.shape) {
    // 選んだ値で表の形の行が見つからない. 選び直すか, 学習のときの読み方に戻す
    return (
      <div className="mt-2 flex flex-col gap-3">
        <p className="text-sm text-warning-text">
          この文字コードと区切り文字では、ファイルに表の形の行が見つかりません。選び直してください。
        </p>
        {text}
        <div>
          <Button variant="ghost" onClick={() => onText(null, null)}>
            学習のときの読み方に戻す
          </Button>
        </div>
      </div>
    )
  }
  if (!editing || !draft || !reading.shape) {
    return (
      <div className="mt-2">
        {reading.error || reading.missing.length > 0 ? (
          <>
            <CheckNote reading={reading} edited={false} parts={partsOf(target)} />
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
      {chosen !== null ? (
        <p className="mt-2 text-sm text-ink-2">
          選んだ値で、読み方の案を作り直しました。列の名前の行、データの始まる行、使う列と名前を確認してください。
        </p>
      ) : reading.error != null ? (
        <p className="mt-2 text-sm text-ink-2">
          {`${reasonText(reading, false, partsOf(target))}下の欄に、このファイルから作った読み方の案を入れました。列の名前の行、データの始まる行、使う列と名前を確認してください。`}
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
        text={text}
        parts={partsOf(target)}
      />
      <div className="mt-3 flex flex-wrap gap-2">
        <Button onClick={() => setDraft(initialDraft(reading, true))}>ファイルから案を作る</Button>
        <Button
          variant="ghost"
          onClick={() => {
            if (chosen !== null) {
              // 選んだ文字コードと区切り文字も外し, 学習のときの読み方の確認に戻す
              onText(null, null)
              return
            }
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
 * 文字コードと区切り文字を選んだら, その値で読み方の案と読めるかを聞き直し, 欄を作り直す
 * (区切り文字が変わると列の位置が変わるため). 聞き直している間は, 推論のボタンを押せない
 */
function ReadingChoice({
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
  const [chosen, setChosen] = useState<Partial<TextChoice> | null>(null)
  const [focus, setFocus] = useState<keyof TextChoice | null>(null)
  const asked = useQuery({
    queryKey: ['reading', target, file, 'text', chosen],
    queryFn: () => ask(file, { ...chosen! }),
    enabled: chosen !== null,
  })
  const waiting = chosen !== null && asked.data === undefined
  useEffect(() => {
    if (waiting) onOptions(undefined, false)
  }, [waiting, onOptions])
  if (waiting) {
    return asked.error ? (
      <div className="mt-2">
        <ErrorBox error={asked.error} live={false} />
        <Button className="mt-2" variant="ghost" onClick={() => setChosen(null)}>
          学習のときの読み方に戻す
        </Button>
      </div>
    ) : (
      <Spinner label="選んだ値で読み方の案を作り直しています" />
    )
  }
  return (
    <ReadingBody
      key={JSON.stringify(chosen)}
      target={target}
      file={file}
      reading={chosen !== null ? asked.data! : reading}
      onOptions={onOptions}
      chosen={chosen}
      focus={focus}
      onText={(next, key) => {
        setChosen(next)
        setFocus(key)
      }}
    />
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
        <ReadingChoice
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
