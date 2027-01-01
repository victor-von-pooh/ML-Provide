import { bundleLabel } from '../../lib/headings'
import clsx from 'clsx'
import { useId, type ReactNode } from 'react'
import { Link } from 'react-router'

import type { BriefLevel, ProblemGuard, Result, RunVerdict, Verdict } from '../../api/types'
import { Badge, Button, VerdictBadge } from '../../components/common'
import {
  type PremiseTile,
  smallColumnsText,
  TRAINING_LEVELS,
  VERDICT_LEVELS,
} from '../../lib/conclusion'
import { levelBadge, verdictHead, verdictName } from '../../lib/labels'
import { formatTime } from '../../lib/format'
import { readingDetail, readingNames } from '../../lib/names'
import { STAGE_NAMES, useStage } from '../../lib/stage'

/** 枠のある白いカード (見出しがあれば見出しを名前にした区域) */
export function Panel({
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

/**
 * 結論のカードの先頭に出す判定のラベル. 共通の部品の VerdictBadge (印, 色, 文字の組) を
 * 一段大きくする (結論の文より先に, 当てになるかが目に入るように). 印は読み上げず, 文字だけを読む.
 * 語と色は判定の色 (level) から決める (黄と灰を同じラベルにしないため).
 * 黄はバッジのすぐ後に理由の文の頭「差がはっきりしない」を添える (「注意」だけでは何に注意するかが
 * 分からないため). 何を上回ったかの見出し (brief.title) があれば, バッジの外の右に普通の文字で
 * 添える (共通のバッジは文を入れない形のため. 「良い」だけでは, 問題の設定で答えた比べる相手にも
 * 勝ったと読めるため)
 */
export function VerdictLabel({
  level,
  title = null,
}: {
  level: BriefLevel
  title?: string | null
}) {
  // 色と形は共通のバッジのまま使い, 文字, 印, 余白だけを外から一段大きくする
  return (
    <span className="inline-flex flex-wrap items-center gap-x-2.5 gap-y-1">
      <span className="inline-flex [&>span]:gap-1.5 [&>span]:px-3.5 [&>span]:py-1 [&>span]:text-[15px] [&>span]:font-bold [&_svg]:size-4">
        <VerdictBadge text={verdictName(level)} level={VERDICT_LEVELS[level]} />
      </span>
      {level === 'unclear' && (
        <span data-verdict-head className="text-[15px] font-bold text-warning-text">
          {verdictHead(level)}
        </span>
      )}
      {title && (
        <span data-verdict-title className="text-[15px] font-bold text-ink">
          {title}
        </span>
      )}
    </span>
  )
}

/**
 * 結論のカード (判定のラベル, 結論の大きな 1 文, 1 文の補足, 正解の列と比べた行動の数).
 * weak のとき (この結果: 失敗) は, 枠を赤にして見出しを「この結論は当てにできません」にし,
 * 理由 (children) をカードの中に入れ, 結論の文は下に灰色の小さな文字で参考として残す
 */
export function ConclusionCard({
  verdict,
  level,
  sentence,
  note,
  counted = null,
  tried = false,
  caution = null,
  cautionMore = null,
  hint = null,
  weak = false,
  title = null,
  children,
}: {
  /** この結果の判定のキー (data-verdict に出す) */
  verdict: Verdict | null
  /** この結果の判定の色 (ラベルの語と色. verdict が無ければ使わない) */
  level: BriefLevel | null
  sentence: string
  note: string | null
  /** 正解の列と比べた行動の数の文 (数えていなければ null) */
  counted?: string | null
  /** 前提を変えて試した結論か (問題と結果はまだ変わっていないことを添える) */
  tried?: boolean
  /** 「この結果: 注意」と「この結果: 判定できない」のラベルに添える, 何に注意するかの文 (黄か灰でなければ null) */
  caution?: string | null
  /** 注意の文の続きを, 理由の欄で読むよう添える文 (注意の文を頭の 1 文に削ったときだけ) */
  cautionMore?: string | null
  /** 問題の言葉に答えると結論がどう変わるかの案内 (答えが全てあれば null) */
  hint?: string | null
  /** 当てにできない結論を弱めて見せるか (この結果: 失敗で, 結論を隠していない結果) */
  weak?: boolean
  /** 判定のラベルの横に添える, 何を上回ったかの見出し (brief.title. 無ければ null) */
  title?: string | null
  /** 弱めて見せるときにカードの中に入れる理由 */
  children?: ReactNode
}) {
  const triedNote = tried && (
    <p data-tried className="text-[15px] font-medium text-warning-text">
      前提を変えて試した結論。試しただけで、問題の設定はまだ変えていない。
    </p>
  )
  if (weak) {
    return (
      <section
        aria-label="結論"
        data-weak
        className="flex flex-col gap-3.5 rounded-xl border-2 border-critical bg-surface p-7"
      >
        <div data-verdict="unreliable">
          <VerdictLabel level="bad" />
        </div>
        <h2 className="text-2xl leading-snug font-bold">この結論は当てにできません</h2>
        {children}
        {triedNote}
        <div data-reference className="flex flex-col gap-1 text-sm text-ink-3">
          <p>
            {`出た結論 (参考): ${sentence}`}
            {note && ` ${note}`}
          </p>
          {counted && <p data-counted>{counted}</p>}
        </div>
      </section>
    )
  }
  return (
    <section
      aria-label="結論"
      className="flex flex-col gap-3.5 rounded-xl border border-line bg-surface p-7"
    >
      {verdict && level && (
        <div data-verdict={verdict} data-level={level}>
          <VerdictLabel level={level} title={title} />
        </div>
      )}
      <p className="text-[15px] text-ink-3">結論</p>
      <p data-sentence className="text-[28px] leading-snug font-bold">
        {sentence}
      </p>
      {note && <p className="text-[15px] text-ink-2">{note}</p>}
      {hint && (
        <p data-terms-hint className="text-sm text-ink-3">
          {hint}
        </p>
      )}
      {verdict && caution && (
        <p className="text-[15px]">
          {/* 文の色はラベルと同じにする (黄は黄, 灰は灰. 黄と灰を混ぜないため) */}
          <span data-caution className={level === 'unknown' ? 'text-ink-2' : 'text-warning-text'}>
            {caution}
          </span>
          {cautionMore && (
            <span data-caution-more className="text-ink-2">
              {cautionMore}
            </span>
          )}
        </p>
      )}
      {counted && (
        <p data-counted className="text-[15px] text-ink-2">
          {counted}
        </p>
      )}
      {triedNote}
    </section>
  )
}

/**
 * 当てにできるか (できないか) の理由の中身. 先頭に, 問題の設定の成功の基準と比べる相手と,
 * この画面で確認できることを並べる (criteria). 失敗の結論のカードの中にも入れる
 */
export function ReasonsBody({
  points,
  criteria = [],
  note = null,
}: {
  points: string[]
  criteria?: string[]
  /** 箇条の上に添える文 (前提を変えて試している間の, どの前提の数かの断り) */
  note?: string | null
}) {
  if (points.length === 0 && criteria.length === 0) return null
  return (
    <>
      {criteria.length > 0 && (
        <div
          data-criteria
          className="flex flex-col gap-1.5 rounded-lg bg-surface-2 px-4 py-3 text-[15px] leading-relaxed"
        >
          {criteria.map((line) => (
            <p key={line}>{line}</p>
          ))}
        </div>
      )}
      {points.length > 0 && note && (
        <p data-reasons-note className="text-[15px] font-medium text-warning-text">
          {note}
        </p>
      )}
      {points.length > 0 && (
        <ul className="flex list-disc flex-col gap-2 pl-5 text-[15px] leading-relaxed">
          {points.map((point) => (
            <li key={point}>{point}</li>
          ))}
        </ul>
      )}
    </>
  )
}

/** 当てにできるか (できないか) の理由のカード (見出しと ReasonsBody) */
export function ReasonsCard({
  heading,
  points,
  criteria = [],
  note = null,
}: {
  heading: string
  points: string[]
  criteria?: string[]
  /** 箇条の上に添える文 (前提を変えて試している間の, どの前提の数かの断り) */
  note?: string | null
}) {
  if (points.length === 0 && criteria.length === 0) return null
  return (
    <Panel title={heading}>
      <ReasonsBody points={points} criteria={criteria} note={note} />
    </Panel>
  )
}

/**
 * 決めた前提のタイルと「前提を変えて試す」. 意思決定が無ければ, 見出しは「何をするか」で,
 * まだ決めていないことと「前提を決めて試す」
 */
/**
 * 意思決定の無い結果の, 問題のガードレール指標のカード
 * (数えていないことを言い, 使う場で確かめるよう案内する)
 */
export function GuardPendingCard({ guard }: { guard: ProblemGuard }) {
  const side = guard.better === 'higher' ? '以上' : '以下'
  const unit = guard.unit ? ` ${guard.unit}` : ''
  const line =
    guard.line === null ? '' : ` (しきい値は ${guard.line.toLocaleString()}${unit} ${side})`
  return (
    <Panel title="ガードレール指標">
      <p className="text-[15px]">
        {`「${guard.name}」${line} は、この結果では数えていません。意思決定をしない問題なので、使う場で数えて守れているかを確認してください。`}
      </p>
    </Panel>
  )
}

export function PremiseCard({
  tiles,
  onTry,
  idle = 'まだ決めていません。損得と上限を書くと、手を打つ行を選びます。',
  reselect = null,
}: {
  tiles: PremiseTile[] | null
  /** 前提を変えて試す操作 (無ければボタンを出さない) */
  onTry?: () => void
  /** まだ決めていないときの文 */
  idle?: string
  /**
   * 意思決定が無い問題の結果の, 問題の設定での選び直しの案内.
   * unasked は損得を聞かない課題 (意思決定の型でなく課題の種類を選び直す) か.
   * onOpen は問題の設定の段階へ移る操作 (ML-Studio の下で移れるときだけ. 無ければ文だけ)
   */
  reselect?: { unasked: boolean; onOpen?: () => void } | null
}) {
  const decided = tiles !== null
  return (
    <Panel
      title={decided ? '決めた前提' : '何をするか'}
      actions={
        onTry && (
          <button
            type="button"
            onClick={onTry}
            className="rounded-md border border-line bg-surface-2 px-3.5 py-2 text-sm hover:bg-surface"
          >
            {decided ? '前提を直す' : '前提を決めて試す'}
          </button>
        )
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
        <>
          <p className="text-[15px] text-ink-2">{idle}</p>
          {reselect && (
            <p className="text-[15px] text-ink-2">
              損得で決めたいときは、{STAGE_NAMES.problem}で
              {reselect.unasked
                ? '課題の種類を「出力を使って何かを決める」に変えてください。'
                : '意思決定の型を選び直してください。'}
            </p>
          )}
          {reselect?.onOpen && (
            <div>
              <Button onClick={reselect.onOpen}>{STAGE_NAMES.problem}を開く</Button>
            </div>
          )}
        </>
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

/**
 * 右の補足の欄の「この問題」. 名前, 課題の 1 文, 決めた行動の言い方と数え方を出す.
 * つないだ問題の無い結果と前に保存した結果 (問題の値が無い) では出さない.
 * 問題の設定の段階へは, ML-Studio の下で保存場所の問題なら移れる
 */
function ProblemSide({ data }: { data: Result }) {
  const { onProjectChange, onStageChange } = useStage()
  // 段をつないだ前の結果は問題の名前だけが対象
  const info =
    data.problem_info ??
    (data.chain ? { id: data.chain.problem_id, name: data.chain.problem, pain: null } : null)
  if (!info) return null
  const terms = data.problem_terms
  const id = info.id
  return (
    <div className="flex flex-col gap-2 border-b border-line pb-5">
      <h2 className="text-[15px] font-bold">この問題</h2>
      <p className="font-medium break-words">{info.name}</p>
      {info.pain && <p className="text-ink-2">{info.pain}</p>}
      {terms?.action && <p className="text-ink-2">行動: {terms.verb ?? terms.action}</p>}
      {terms?.unit && <p className="text-ink-2">数え方: {terms.unit}</p>}
      {terms?.loss_unit && <p className="text-ink-2">損の単位: {terms.loss_unit}</p>}
      {onStageChange !== undefined && id && (
        <div>
          <Button
            onClick={() => {
              onProjectChange(id)
              onStageChange('problem')
            }}
          >
            {STAGE_NAMES.problem}を開く
          </Button>
        </div>
      )}
    </div>
  )
}

/** 右の補足の欄 (この問題, 元の学習, この結果, 推論パッケージ) */
export function ResultSide({
  data,
  verdict,
  bundleAlive,
  source,
}: {
  data: Result
  verdict: RunVerdict | null
  bundleAlive: boolean
  /** 入力の短い形 (全体のパスは title. パスはファイル名だけ) */
  source: string
}) {
  // パスの入力はファイル名だけ (折り返さないため)
  const shown = /^[/~]/.test(source) ? (source.split('/').filter(Boolean).pop() ?? source) : source
  const reading = readingDetail(data.options)
  // 答え合わせのある結果は, 学習のときの評価が過去のデータでの評価だと分かる名前にする.
  // 学習のときは良くても, 答え合わせが失敗かまだ判断できないときは緑にせず, 1 文を添える
  // (緑のラベルと答え合わせの失敗が並んで食い違って見えないため)
  const aheadChecked = Boolean(data.ahead_tally)
  const checkedVerdict = data.brief?.verdict
  const doubted =
    aheadChecked && verdict?.level === 'good' && checkedVerdict && checkedVerdict !== 'reliable'
      ? checkedVerdict === 'unreliable'
        ? '学習のときは良かったものの、今回の期間では当たっていません。'
        : '学習のときは良かったものの、今回の期間ではまだ判断できません。'
      : null
  // 比べる相手を上回ってはいるが, 差が小さい列 (平均を答えるのとほぼ同じ弱い列に, 結論を読む前に
  // 気付けるように. 学習・評価の画面にある判定のカードと同じ条件)
  const smallColumns = smallColumnsText(verdict)
  return (
    <aside aria-label="この結果の補足" className="flex flex-col gap-5 text-sm">
      <ProblemSide data={data} />
      {verdict && (
        <div className="flex flex-col gap-2 border-b border-line pb-5">
          <h2 className="text-[15px] font-bold">元の学習</h2>
          <div className="flex flex-wrap items-center gap-2" data-level={verdict.level}>
            {doubted ? (
              // 学習のときは良かったが今回の期間で当たっていないときは, 良いの緑にせず灰で出す
              <Badge tone="todo" mark={false}>
                学習のときの評価 (過去のデータ): {levelBadge(verdict.level)}
              </Badge>
            ) : (
              <VerdictBadge
                text={`${aheadChecked ? '学習のときの評価 (過去のデータ)' : '学習の評価'}: ${levelBadge(verdict.level)}`}
                level={TRAINING_LEVELS[verdict.level]}
              />
            )}
          </div>
          <p className="text-ink-2">
            {verdict.level === 'unknown' ? 'この結果の判定には使っていません。' : verdict.title}
          </p>
          {smallColumns && <p className="text-ink-2">{smallColumns}</p>}
          {doubted && <p className="text-ink-2">{doubted}</p>}
        </div>
      )}
      <div className="flex flex-col gap-1.5">
        <h2 className="text-[15px] font-bold">この結果</h2>
        {data.created_at && <p className="text-ink-2">{formatTime(data.created_at)} に作成</p>}
        {data.forecast && <p className="text-ink-2">何期も先の予測</p>}
        <p className="text-ink-2">
          入力:{' '}
          <span className="font-mono break-all" title={data.source ?? undefined}>
            {shown}
          </span>
        </p>
        {/* 画面で決めた読み方だけ出す (学習のときと同じか, 言えることが無ければ出さず, 欄を散らかさない) */}
        {reading && (
          <p className="text-ink-2" title={readingNames(data.options)}>
            読み方: {reading}
          </p>
        )}
        <p className="text-ink-2">
          推論パッケージ:{' '}
          {bundleAlive ? (
            <Link to={`/bundles/${data.bundle_id}`} title={data.bundle?.name ?? undefined}>
              {bundleLabel(data.bundle?.name, {
                problem: data.problem_info?.name,
                target: data.bundle?.target,
                task: data.task,
              }) || '推論パッケージ'}
            </Link>
          ) : (
            <span title={data.bundle?.name ?? undefined}>
              {bundleLabel(data.bundle?.name, {
                problem: data.problem_info?.name,
                target: data.bundle?.target,
                task: data.task,
              }) || '-'}
            </span>
          )}
        </p>
      </div>
    </aside>
  )
}
