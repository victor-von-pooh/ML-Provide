import { Download } from 'lucide-react'
import { useId, useState } from 'react'

import { useApi } from '../../api/client'
import type { AnswerRun, AnswerTable } from '../../api/types'
import { Button, Card, PageHeader } from '../../components/common'
import { formatTime } from '../../lib/format'
import { STAGE_NAMES, useStage } from '../../lib/stage'

/** 実験の選択肢の文 (日時と名前. 使えない実験はそのことも添える) */
function runLabel(run: AnswerRun): string {
  const mark = !run.finished ? ' (終わっていない)' : run.unusable ? ' (注意あり)' : ''
  return `${formatTime(run.modified)} ${run.experiment}${mark}`
}

/** 表のマスの文 (小数は画面では有効数字 7 桁. CSV は全ての桁) */
function cellText(cell: AnswerTable['rows'][number][number]): string {
  if (cell === null) return ''
  return typeof cell === 'number' ? String(Number(cell.toPrecision(7))) : String(cell)
}

/** 答えの表 1 つ (先頭の行と, CSV の受け取り) */
function TableCard({ table, href }: { table: AnswerTable; href: string }) {
  return (
    <Card title={table.title} padded={false}>
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-6 py-3 text-sm">
        <p className="text-ink-2">
          {table.total > table.rows.length
            ? `全 ${table.total.toLocaleString()} 行のうち、先頭の ${table.rows.length} 行。`
            : `全 ${table.total.toLocaleString()} 行。`}
        </p>
        <a
          href={href}
          download
          aria-label={`${table.title}を CSV でダウンロード`}
          className="inline-flex items-center gap-1.5 font-medium text-accent-text hover:underline"
        >
          <Download className="size-4" aria-hidden />
          CSV でダウンロード
        </a>
      </div>
      {/* 列の多い表は横に動かして読む */}
      <div className="overflow-x-auto" tabIndex={0} role="group" aria-label={`${table.title}の表`}>
        <table className="w-full text-sm">
          <thead>
            <tr className="border-b border-line text-left">
              {table.columns.map((column, index) => (
                <th key={index} scope="col" className="px-6 py-2 font-medium whitespace-nowrap">
                  {column}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row, index) => (
              <tr key={index} className="border-b border-line last:border-0">
                {row.map((cell, at) => (
                  <td key={at} className="px-6 py-1.5 whitespace-nowrap tabular-nums">
                    {cellText(cell)}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}

/** 求めた値そのものが答えの問題の画面 (推論パッケージを作らず, 実験の答えの表を出す) */
export function AnswersView({ project, runs }: { project: string; runs: AnswerRun[] }) {
  return (
    <>
      <PageHeader title="推論" subtitle="この問題は、学習で求めた値そのものが答え。" />
      <AnswerCards project={project} runs={runs} primary />
    </>
  )
}

/** 実験の答えの表 (求めた値) */
export function AnswerCards({
  project,
  runs,
  primary,
}: {
  project: string
  runs: AnswerRun[]
  /** 学習し直すボタンを緑にしてよいか (同じ画面に, 先にすることのボタンが無いか) */
  primary: boolean
}) {
  const api = useApi()
  const { onStageChange } = useStage()
  const [chosen, setChosen] = useState<string | null>(null)
  const selectId = useId()
  // 初めは, 最後まで終わった一番新しい実験 (数を変えて試した実験は後に回す). 場所の名前は
  // プロジェクトをまたぐと重なるので, 日時と組で見分ける
  const key = (run: AnswerRun) => `${run.modified} ${run.experiment}`
  const run =
    runs.find((item) => key(item) === chosen) ??
    runs.find((item) => item.finished && !item.variant) ??
    runs.find((item) => item.finished) ??
    runs[0]
  const toTrain = onStageChange !== undefined && (
    <Button
      variant={primary && (run === undefined || run.unusable) ? 'primary' : 'secondary'}
      className="mt-3"
      onClick={() => onStageChange('train')}
    >
      {STAGE_NAMES.train}の段階へ
    </Button>
  )
  return (
    <div className="flex flex-col gap-4">
      {run === undefined ? (
        <Card tone="warning">
          <p role="status" className="text-sm">
            学習の結果がまだない。先に{STAGE_NAMES.train}の段階で学習する。
          </p>
          {toTrain}
        </Card>
      ) : (
        <>
          <Card title="答え" tone={run.unusable ? 'warning' : 'default'}>
            <div className="flex flex-col items-start gap-2 text-sm">
              <label htmlFor={selectId} className="font-medium">
                どの実験の答えか
              </label>
              <select
                id={selectId}
                value={key(run)}
                onChange={(event) => setChosen(event.target.value)}
                className="h-8 max-w-full rounded-lg border border-line bg-surface px-2"
              >
                {runs.map((item) => (
                  <option key={key(item)} value={key(item)}>
                    {runLabel(item)}
                  </option>
                ))}
              </select>
              {runs[0] !== run && runs[0]?.finished === false && (
                <p className="text-ink-2">これより新しい実験は、まだ終わっていない。</p>
              )}
              <p role="status">
                {run.unusable ?? '学習は最後まで終わっていて、守る条件を破っている値はない。'}
              </p>
              <p className="text-ink-2">
                {run.variant
                  ? '数を変えて試した結果。今の問題の答えとしては使わない。'
                  : run.changed
                    ? `今の問題の答えが要るときは、学習のコードを書き出し直して、${STAGE_NAMES.train}の段階で学習する。`
                    : run.unusable
                      ? `この答えはそのまま使わない。${STAGE_NAMES.train}の段階で、学習の様子を確認して学習し直す。`
                      : '下の表を CSV で受け取り、列の名前で値を読んで使う。'}
              </p>
              {toTrain}
            </div>
          </Card>
          {run.tables.map((table) => (
            <TableCard
              key={table.key}
              table={table}
              href={api.answerDownloadUrl(project, run.experiment, run.modified, table.key)}
            />
          ))}
        </>
      )}
    </div>
  )
}
