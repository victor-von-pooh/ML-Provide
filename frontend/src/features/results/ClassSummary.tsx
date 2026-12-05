import clsx from 'clsx'
import { useId, type ReactNode } from 'react'
import { Link } from 'react-router'

import type { Result, RunVerdict, Verdict } from '../../api/types'
import { type PremiseTile, type Tone, VERDICT_BADGES } from '../../lib/conclusion'

// ラベルの色 (地, 文字, 枠). 色の変数が入る前の画面でも同じ色になるよう, 設計の値を代わりに書く
const TONE_CLASSES: Record<Tone, string> = {
  done: 'bg-[var(--label-done-bg,#dafbe1)] text-[var(--label-done-text,#116329)] border-[var(--label-done-border,#4ac26b)]',
  running:
    'bg-[var(--label-running-bg,#ddf4ff)] text-[var(--label-running-text,#0550ae)] border-[var(--label-running-border,#54aeff)]',
  warn: 'bg-[var(--label-warn-bg,#fff8c5)] text-[var(--label-warn-text,#7d4e00)] border-[var(--label-warn-border,#d4a72c)]',
  fail: 'bg-[var(--label-fail-bg,#ffebe9)] text-[var(--label-fail-text,#a40e26)] border-[var(--label-fail-border,#ff8182)]',
  todo: 'bg-[var(--label-todo-bg,#f6f8fa)] text-[var(--label-todo-text,#59636e)] border-[var(--label-todo-border,#d0d7de)]',
}

// 学習の評価の判定ごとのラベルの色
const TRAINING_TONES: Record<RunVerdict['level'], Tone> = {
  good: 'done',
  unclear: 'warn',
  bad: 'fail',
  unknown: 'todo',
}

/** 状態を示す色の付いたラベル */
export function ToneLabel({
  tone,
  children,
  small = false,
}: {
  tone: Tone
  children: ReactNode
  small?: boolean
}) {
  return (
    <span
      className={clsx(
        'inline-block rounded-full border font-bold',
        small ? 'px-2.5 text-[13px]' : 'px-3 py-0.5 text-[13px]',
        TONE_CLASSES[tone],
      )}
    >
      {children}
    </span>
  )
}

/** 枠のある白いカード (見出しがあれば見出しを名前にした区域) */
function Panel({
  title,
  actions,
  children,
  className,
}: {
  title?: string
  actions?: ReactNode
  children: ReactNode
  className?: string
}) {
  const titleId = useId()
  return (
    <section
      aria-labelledby={title ? titleId : undefined}
      className={clsx(
        'flex flex-col gap-3.5 rounded-xl border border-line bg-surface px-7 py-6',
        className,
      )}
    >
      {title && (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2 id={titleId} className="text-xl font-bold">
            {title}
          </h2>
          {actions}
        </div>
      )}
      {children}
    </section>
  )
}

/** 結論のカード (判定のラベル, 結論の大きな 1 文, 1 文の補足) */
export function ConclusionCard({
  verdict,
  sentence,
  note,
}: {
  verdict: Verdict | null
  sentence: string
  note: string | null
}) {
  const badge = verdict ? VERDICT_BADGES[verdict] : null
  return (
    <section
      aria-label="結論"
      className="flex flex-col gap-3.5 rounded-xl border border-line bg-surface p-7"
    >
      {badge && verdict && (
        <div data-verdict={verdict}>
          <ToneLabel tone={badge.tone}>{badge.text}</ToneLabel>
        </div>
      )}
      <p className="text-[15px] text-ink-3">結論</p>
      <p className="text-[28px] leading-snug font-bold">{sentence}</p>
      {note && <p className="text-[15px] text-ink-2">{note}</p>}
    </section>
  )
}

/** 当てにできるか (できないか) の理由の箇条書き */
export function ReasonsCard({ heading, points }: { heading: string; points: string[] }) {
  if (points.length === 0) return null
  return (
    <Panel title={heading}>
      <ul className="flex list-disc flex-col gap-2 pl-5 text-[15px] leading-relaxed">
        {points.map((point) => (
          <li key={point}>{point}</li>
        ))}
      </ul>
    </Panel>
  )
}

/** 決めた前提のタイルと「前提を変えて試す」(意思決定が無ければ, 決めていないことと「前提を決めて試す」) */
export function PremiseCard({ tiles, onTry }: { tiles: PremiseTile[] | null; onTry: () => void }) {
  const decided = tiles !== null
  return (
    <Panel
      title="決めた前提"
      actions={
        <button
          type="button"
          onClick={onTry}
          className="rounded-md border border-line bg-surface-2 px-3.5 py-2 text-sm hover:bg-surface"
        >
          {decided ? '前提を変えて試す' : '前提を決めて試す'}
        </button>
      }
    >
      {decided ? (
        <dl className="grid grid-cols-[repeat(auto-fit,minmax(160px,1fr))] gap-3">
          {tiles.map((tile) => (
            <div key={tile.key} className="flex flex-col gap-1 rounded-lg bg-surface-2 p-3.5">
              <dt className="text-[13px] text-ink-3">{tile.label}</dt>
              <dd className="tabular-nums text-xl font-bold">{tile.value}</dd>
            </div>
          ))}
        </dl>
      ) : (
        <p className="text-[15px] text-ink-2">
          何をするかは、まだ決めていない。損得と上限を書くと、手を打つ行を選ぶ。
        </p>
      )}
    </Panel>
  )
}

/** 「詳しく」に畳む項目を並べるカード */
export function MoreCard({ children }: { children: ReactNode }) {
  return (
    <section
      aria-label="詳しく"
      className="overflow-hidden rounded-xl border border-line bg-surface [&>details+details]:border-t [&>details+details]:border-line"
    >
      {children}
    </section>
  )
}

/** 「詳しく」の 1 項目 (閉じた状態で始める) */
export function MoreItem({
  id,
  summary,
  children,
}: {
  id?: string
  summary: string
  children: ReactNode
}) {
  return (
    <details id={id} className="group">
      <summary className="cursor-pointer px-7 py-4 text-[15px] font-medium">{summary}</summary>
      <div className="flex flex-col gap-4 px-7 pb-5">{children}</div>
    </details>
  )
}

/** 右の補足の欄 (元の学習, この結果, 推論パッケージ) */
export function ResultSide({
  data,
  verdict,
  bundleAlive,
  source,
}: {
  data: Result
  verdict: RunVerdict | null
  bundleAlive: boolean
  /** 入力の短い形 (全体のパスは title に置く) */
  source: string
}) {
  return (
    <aside aria-label="この結果の補足" className="flex flex-col gap-5 text-sm">
      {verdict && (
        <div className="flex flex-col gap-2 border-b border-line pb-5">
          <h2 className="text-[15px] font-bold">元の学習</h2>
          <div className="flex flex-wrap items-center gap-2">
            <ToneLabel tone={TRAINING_TONES[verdict.level]} small>
              学習の評価
            </ToneLabel>
            <span className="text-ink-2">{verdict.title}</span>
          </div>
        </div>
      )}
      <div className="flex flex-col gap-1.5">
        <h2 className="text-[15px] font-bold">この結果</h2>
        {data.created_at && (
          <p className="text-ink-2">{new Date(data.created_at).toLocaleString()} に作成</p>
        )}
        {data.forecast && <p className="text-ink-2">何段も先の予測</p>}
        <p className="text-ink-2">
          入力:{' '}
          <span className="font-mono break-all" title={data.source ?? undefined}>
            {source}
          </span>
        </p>
        <p className="text-ink-2">
          推論パッケージ:{' '}
          {bundleAlive ? (
            <Link to={`/bundles/${data.bundle_id}`}>{data.bundle?.name ?? '推論パッケージ'}</Link>
          ) : (
            (data.bundle?.name ?? '-')
          )}
        </p>
      </div>
    </aside>
  )
}
