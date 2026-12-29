import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Play, Plus, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { useApi } from '../../api/client'
import type { AskedFile, Bundle, LanguageInfo, Result, Writing } from '../../api/types'
import { Button, Card, ErrorBox } from '../../components/common'
import { PathField } from '../../components/PathPicker'
import {
  askable,
  chosenText,
  countText,
  FIRST,
  installText,
  timeText,
  wayName,
  type AskedState,
} from '../../lib/askedTexts'
import { useStage } from '../../lib/stage'
import { useDebounced } from '../../lib/useDebounced'
import { GivenText, WrittenTextsCard } from '../results/WrittenTextsCard'
import { WritingCard } from './WritingCard'

/** 裏で書かせている間の進みを読み直す間隔 (ミリ秒) */
const POLL_MILLISECONDS = 1000

/** 渡す文を書く欄. 1 つの欄が 1 件で, 改行も文に含める */
function TextFields({ texts, onChange }: { texts: string[]; onChange: (texts: string[]) => void }) {
  return (
    <div className="flex flex-col gap-3">
      {texts.map((text, index) => {
        const id = `ask-text-${index}`
        const name = texts.length > 1 ? `渡す文 ${index + 1}` : '渡す文'
        return (
          <div key={index}>
            <div className="mb-1 flex min-h-6 items-center justify-between gap-2">
              <label htmlFor={id} className="text-xs font-medium text-ink-2">
                {name}
              </label>
              {texts.length > 1 && (
                <button
                  type="button"
                  aria-label={`${name}を消す`}
                  className="rounded p-1 text-ink-3 hover:bg-surface-2 hover:text-ink"
                  onClick={() => onChange(texts.filter((_, place) => place !== index))}
                >
                  <X className="size-4" aria-hidden />
                </button>
              )}
            </div>
            <textarea
              id={id}
              rows={3}
              value={text}
              onChange={(event) =>
                onChange(texts.map((one, place) => (place === index ? event.target.value : one)))
              }
              className="w-full rounded-lg border border-line bg-surface p-2 text-[15px]"
            />
          </div>
        )
      })}
      <div className="flex flex-wrap items-center gap-3">
        <Button icon={Plus} onClick={() => onChange([...texts, ''])}>
          文を足す
        </Button>
        <p className="text-xs text-ink-3">1 つの欄が 1 件。改行も文に含めて渡す。</p>
      </div>
    </div>
  )
}

/** 選んだファイルの, 文として読む列, 件数, 先頭の文 */
function AskedFileView({
  asked,
  onColumn,
}: {
  asked: AskedFile
  onColumn: (column: string) => void
}) {
  return (
    <div className="flex flex-col gap-3">
      {asked.columns.length > 1 ? (
        <div className="max-w-sm">
          <label htmlFor="ask-column" className="mb-1 block text-xs font-medium text-ink-2">
            文の列
          </label>
          <select
            id="ask-column"
            value={asked.column ?? ''}
            onChange={(event) => onColumn(event.target.value)}
            aria-describedby={asked.column === null ? 'ask-column-note' : undefined}
            className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
          >
            {asked.column === null && <option value="">選ぶ</option>}
            {asked.columns.map((column) => (
              <option key={column} value={column}>
                {column}
              </option>
            ))}
          </select>
          {asked.column === null && (
            <p id="ask-column-note" className="mt-1 text-sm text-warning-text">
              {`学習に使った列 ${asked.trained} が、このファイルに無い。文の入っている列を選ぶ。`}
            </p>
          )}
        </div>
      ) : (
        <p className="text-sm text-ink-2">{chosenText(asked)}</p>
      )}
      {asked.column !== null && (
        <section aria-label="渡す文の先頭">
          <p className="mb-2 text-sm">{countText(asked)}</p>
          <ol className="flex flex-col gap-2 rounded-lg border border-line bg-surface-2 p-3">
            {asked.samples.map((sample, index) => (
              <li key={index} className="min-w-0">
                <span className="text-xs text-ink-3">{`#${index}`}</span>
                <GivenText value={sample.text} turns={sample.talk} />
              </li>
            ))}
          </ol>
        </section>
      )}
    </div>
  )
}

/**
 * 言語モデルに文を渡して, 返事か続きを書かせる欄. 書いた文の返事は, 次の文をすぐ試せるように, 同じ画面の
 * すぐ下で読む. ファイルは件数の分だけ時間がかかるので, 文として読む列と先頭の文を見せ, 先頭の数件を
 * 試すと全件の時間が分かるようにする. 全ての件は裏で書かせ, 進みを見て途中で止められるようにする
 */
export function AskCard({
  bundle,
  language,
  start: arrived,
}: {
  bundle: Bundle
  language: LanguageInfo
  /** 結果の画面の「全ての件に書かせる」から来たときの, ファイルと文の列 */
  start?: AskedState
}) {
  const api = useApi()
  const navigate = useNavigate()
  const client = useQueryClient()
  const { embedded, onProgressChange } = useStage()
  const [mode, setMode] = useState<'texts' | 'file'>(arrived ? 'file' : 'texts')
  const [texts, setTexts] = useState([''])
  const [source, setSource] = useState(arrived?.source ?? '')
  const [column, setColumn] = useState<string | null>(arrived?.column ?? null)
  const [result, setResult] = useState<Result | null>(null)
  // 書いた返事が画面の下に隠れていれば, 見える所まで動かす
  const replies = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (result) replies.current?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' })
  }, [result])
  const name = wayName(language)
  const missing = bundle.missing_library ?? null

  // 選んだファイルを先に読む (打っている間は待つ)
  const file = useDebounced(source.trim())
  const look = useQuery({
    queryKey: ['asked', bundle.id, file, column],
    queryFn: () => api.asked(bundle.id, { source: file, ...(column ? { column } : {}) }),
    enabled: mode === 'file' && file !== '' && missing === null,
    // 書かせた後に戻ったとき, 測った秒で見積もり直す
    staleTime: 0,
  })
  const asked = mode === 'file' && file === source.trim() ? look.data : undefined

  // 結果の有無は推論の段階の次の 1 手を変えるので, ML-Studio に進みを読み直してもらう
  const added = () => {
    client.invalidateQueries({ queryKey: ['results'] })
    onProgressChange()
  }
  const given = {
    source: file,
    ...(asked?.column ? { options: { text_column: asked.column } } : {}),
  }
  const predict = useMutation({
    // 送ったときの欄の目印 (欄を変えたら前のエラーを出さないため)
    mutationFn: ({ first }: { first?: number; key: string }) =>
      api.predict(bundle.id, mode === 'texts' ? { texts } : { ...given, first }),
    onSuccess: (made) => {
      added()
      if (mode === 'texts') setResult(made)
      else navigate(`/results/${made.id}`)
    },
  })
  const key = JSON.stringify([mode, texts, file, column])

  // ファイルの全ての件は裏で書かせる. この画面を離れている間に終わっていれば, 知らせを出す
  const writingKey = ['writing', bundle.id]
  const { data: writing = null } = useQuery({
    queryKey: writingKey,
    queryFn: () => api.writing(bundle.id),
    refetchInterval: (query) => (query.state.data?.running ? POLL_MILLISECONDS : false),
    staleTime: 0,
  })
  const change = (view: Writing | null) => client.setQueryData(writingKey, view)
  const start = useMutation({
    mutationFn: ({ body }: { body: typeof given; key: string }) =>
      api.startWriting(bundle.id, body),
    onSuccess: change,
  })
  const openResult = (id: string) => {
    // 結果を開いたら, 知らせは消す
    change(null)
    void api.closeWriting(bundle.id).catch(() => undefined)
    navigate(`/results/${id}`)
  }
  const running = writing?.running ?? false
  const wasRunning = useRef(false)
  useEffect(() => {
    if (wasRunning.current && !running && writing?.result) {
      added()
      // 待っている間に別の文を書き始めていたら, 画面を移さずに知らせだけを出す
      if (start.variables?.key === key) openResult(writing.result)
    }
    wasRunning.current = running
  })

  const waiting = predict.isPending || start.isPending
  const ready =
    missing === null &&
    !waiting &&
    (mode === 'texts' ? texts.some((text) => text.trim()) : asked !== undefined && askable(asked))
  const send = (first?: number) => {
    if (!ready) return
    if (mode === 'texts' || first) predict.mutate({ first, key })
    else start.mutate({ body: given, key })
  }
  const failed = [predict, start].find((one) => one.error && one.variables?.key === key)
  // 先頭だけを試せるのは, 件がそれより多いときだけ. 時間が分からないうちは, 試す方を次にすることにする
  const many = mode === 'file' && (asked?.count ?? 0) > FIRST
  const tryFirst = many && asked?.seconds == null
  return (
    <>
      {writing && (
        <WritingCard
          bundle={bundle.id}
          name={name}
          view={writing}
          onChange={change}
          onOpen={openResult}
        />
      )}
      <Card title={`${name}を書かせる`}>
        <form
          className="flex flex-col gap-4"
          onSubmit={(event) => {
            event.preventDefault()
            send(tryFirst ? FIRST : undefined)
          }}
        >
          {missing !== null && <ErrorBox error={installText(missing, embedded)} live={false} />}
          <div role="radiogroup" aria-label="渡し方" className="flex flex-wrap gap-4 text-sm">
            {(
              [
                ['texts', '文を書く'],
                ['file', 'ファイルを渡す'],
              ] as const
            ).map(([value, label]) => (
              <label key={value} className="flex items-center gap-1">
                <input
                  type="radio"
                  name="ask-mode"
                  checked={mode === value}
                  onChange={() => setMode(value)}
                />
                {label}
              </label>
            ))}
          </div>
          {mode === 'texts' ? (
            <TextFields texts={texts} onChange={setTexts} />
          ) : (
            <>
              <PathField
                id="ask-source"
                label="文を並べたファイル"
                value={source}
                onChange={(value) => {
                  setSource(value)
                  // 列はファイルごとに選び直す
                  setColumn(null)
                }}
                hint="1 行に 1 件の表 (CSV、Excel、parquet、JSONL)。1 行に 1 つの文だけを書いた .txt でもよい。"
              />
              {look.isFetching && !asked && (
                <p role="status" className="text-sm text-ink-2">
                  ファイルを読んでいます…
                </p>
              )}
              {look.error && file === source.trim() && <ErrorBox error={look.error} />}
              {asked && <AskedFileView asked={asked} onColumn={setColumn} />}
              {asked && askable(asked) && many && (
                <p className="text-sm text-ink-2">{timeText(asked, name)}</p>
              )}
            </>
          )}
          {failed && <ErrorBox error={failed.error} />}
          <div className="flex flex-wrap justify-end gap-2">
            {many && (
              <Button
                type={tryFirst ? 'submit' : 'button'}
                variant={tryFirst ? 'primary' : 'secondary'}
                icon={tryFirst ? Play : undefined}
                disabled={!ready}
                onClick={tryFirst ? undefined : () => send(FIRST)}
              >
                {`先頭の ${FIRST} 件を試す`}
              </Button>
            )}
            <Button
              type={tryFirst ? 'button' : 'submit'}
              variant={tryFirst ? 'secondary' : 'primary'}
              icon={tryFirst ? undefined : Play}
              disabled={!ready || (mode === 'file' && running)}
              onClick={tryFirst ? () => send() : undefined}
            >
              {many
                ? `全ての ${(asked?.count ?? 0).toLocaleString()} 件に書かせる`
                : `${name}を書かせる`}
            </Button>
          </div>
          {waiting && (
            <p role="status" className="text-right text-sm text-ink-2">
              {`${name}を書いています…`}
            </p>
          )}
          <div className="text-xs text-ink-3">
            {language.sentences.map((sentence) => (
              <p key={sentence}>{sentence}</p>
            ))}
          </div>
        </form>
      </Card>
      {mode === 'texts' && result && (
        <div ref={replies} className="flex flex-col gap-2">
          <WrittenTextsCard key={result.id} result={result} />
          <div className="flex justify-end">
            <Button onClick={() => navigate(`/results/${result.id}`)}>結果の画面で開く</Button>
          </div>
        </div>
      )}
    </>
  )
}
