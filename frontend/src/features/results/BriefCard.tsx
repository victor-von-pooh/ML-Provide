import clsx from 'clsx'

import { Card } from '../../components/common'
import { type Brief, VERDICT_LABELS, type Verdict } from '../../lib/brief'

/** 判定ごとの文字の色 */
const VERDICT_TONES: Record<Verdict, string> = {
  reliable: 'text-good-text',
  unreliable: 'text-critical-text',
  unknown: 'text-ink-2',
}

/** 結果の画面の頭の 3 行の要約 (何を決めたか, 当てになるか, 次にすること) */
export function BriefCard({ brief }: { brief: Brief }) {
  const head = VERDICT_LABELS[brief.verdict]
  // 理由の文は判定の言葉から始まるので, 言葉だけ色を付けて続きを並べる
  const rest = brief.reason.startsWith(head) ? brief.reason.slice(head.length) : ` ${brief.reason}`
  return (
    <Card title="要約">
      <dl className="grid grid-cols-[7rem_1fr] gap-x-3 gap-y-2 text-base">
        <dt className="text-sm text-ink-2">何を決めたか</dt>
        <dd>{brief.decided}</dd>
        <dt className="text-sm text-ink-2">当てになるか</dt>
        <dd data-verdict={brief.verdict}>
          <strong className={clsx('font-semibold', VERDICT_TONES[brief.verdict])}>{head}</strong>
          {rest}
        </dd>
        <dt className="text-sm text-ink-2">次にすること</dt>
        <dd>{brief.next}</dd>
      </dl>
    </Card>
  )
}
