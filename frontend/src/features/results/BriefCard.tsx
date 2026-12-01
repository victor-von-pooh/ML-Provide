import clsx from 'clsx'

import type { RunVerdict } from '../../api/types'
import { Card } from '../../components/common'
import {
  type Brief,
  RESULT_HEADING,
  splitReason,
  TRAINING_HEADING,
  type Verdict,
} from '../../lib/brief'

/** 判定ごとの文字の色 */
const VERDICT_TONES: Record<Verdict, string> = {
  reliable: 'text-good-text',
  unreliable: 'text-critical-text',
  unknown: 'text-ink-2',
}

/** 学習の評価の判定ごとの文字の色 (緑, 黄, 赤だけ出す) */
const TRAINING_TONES: Partial<Record<RunVerdict['level'], string>> = {
  good: 'text-good-text',
  unclear: 'text-warning-text',
  bad: 'text-critical-text',
}

/**
 * 結果の画面の頭の要約 (決めたこと, この結果の判定, 学習の評価の判定, 次にすること).
 * 2 つの判定は見ているものが違うので, 行の見出しで何についての判定かを書き分ける
 */
export function BriefCard({ brief, verdict }: { brief: Brief; verdict?: RunVerdict | null }) {
  const [head, rest] = splitReason(brief)
  const trainingTone = verdict ? TRAINING_TONES[verdict.level] : undefined
  return (
    <Card title="要約">
      <dl className="grid grid-cols-[7rem_1fr] gap-x-3 gap-y-2 text-base">
        <dt className="text-sm text-ink-2">決めたこと</dt>
        <dd>{brief.decided}</dd>
        <dt className="text-sm text-ink-2">{RESULT_HEADING}</dt>
        <dd data-verdict={brief.verdict}>
          <strong className={clsx('font-semibold', VERDICT_TONES[brief.verdict])}>{head}</strong>
          {rest}
        </dd>
        {verdict && trainingTone && (
          <>
            <dt className="text-sm text-ink-2">{TRAINING_HEADING}</dt>
            <dd data-level={verdict.level}>
              <strong className={clsx('font-semibold', trainingTone)}>{verdict.title}</strong>
            </dd>
          </>
        )}
        <dt className="text-sm text-ink-2">次にすること</dt>
        <dd>{brief.next}</dd>
      </dl>
    </Card>
  )
}
