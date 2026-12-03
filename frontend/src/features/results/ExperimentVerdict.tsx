import { CircleX, TriangleAlert } from 'lucide-react'

import type { RunVerdict } from '../../api/types'
import { Button, Card } from '../../components/common'
import {
  type Brief,
  RESULT_HEADING,
  splitReason,
  TRAINING_HEADING,
  worstVerdict,
} from '../../lib/brief'

/**
 * 元の実験の判定が赤の結果で, 結論の代わりに出すバッジ. 判定の見出しと数を入れた 1 文と偶然で
 * 起きる見込みを出し, 「承知の上で結論を見る」で結論を出す (最後に使うかは利用者が決めるため)
 */
export function HeldConclusion({ verdict, onShow }: { verdict: RunVerdict; onShow: () => void }) {
  return (
    <Card title="結論はまだ出していません">
      <div className="flex flex-col gap-1 text-base">
        <p className="flex items-center gap-1.5 font-medium text-critical-text">
          <CircleX className="size-5 shrink-0" aria-hidden />
          {verdict.title}
        </p>
        {verdict.text && <p>{verdict.text}</p>}
        {verdict.chance && <p className="text-sm text-ink-2">{verdict.chance}</p>}
        <p className="mt-2 text-sm text-ink-2">
          この推論パッケージは, 学習の評価で比べる相手を明らかに下回った実験から作ったため,
          結論を出していません.
        </p>
      </div>
      <div className="mt-3">
        <Button variant="secondary" onClick={onShow}>
          承知の上で結論を見る
        </Button>
      </div>
    </Card>
  )
}

/**
 * 結果の画面の先頭の 1 行. この結果の判定と学習の評価の判定のうち悪い方を, 何についての
 * 判定かを添えて出す (色とアイコンと文字で示す. 色だけで伝えないため)
 */
export function VerdictCaution({
  brief,
  verdict,
}: {
  brief: Brief | null
  verdict: RunVerdict | null
}) {
  const worst = worstVerdict(brief, verdict)
  if (!worst) return null
  const Icon = worst.bad ? CircleX : TriangleAlert
  const tone = worst.bad ? 'text-critical-text' : 'text-warning-text'
  let head: string
  let rest: string | null
  if (worst.source === 'result' && brief) {
    const [label, detail] = splitReason(brief)
    head = `${RESULT_HEADING}: ${label}`
    rest = detail.replace(/^\./, '').trim()
  } else {
    head = `${TRAINING_HEADING}: ${verdict?.title ?? ''}`
    rest = verdict?.text ?? null
  }
  return (
    <p className="flex items-start gap-1.5 text-sm text-ink-2" role="note" aria-label="判定の注意">
      <Icon className={`mt-0.5 size-4 shrink-0 ${tone}`} aria-hidden />
      <span>
        <strong className={`font-semibold ${tone}`}>{head}.</strong>
        {rest && ` ${rest}`}
      </span>
    </p>
  )
}
