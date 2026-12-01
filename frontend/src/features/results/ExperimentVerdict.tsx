import { CircleX, TriangleAlert } from 'lucide-react'

import type { RunVerdict } from '../../api/types'
import { Button, Card } from '../../components/common'

/**
 * 元の実験の判定が赤の結果で, 結論の代わりに出す札. 判定の見出しと数を入れた 1 文と偶然で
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
 * 元の実験の判定が黄の結果と, 赤を承知の上で結論を出した結果で, 結論に添える 1 行の注意
 * (色とアイコンと文字で示す. 色だけで伝えないため)
 */
export function VerdictCaution({ verdict }: { verdict: RunVerdict }) {
  const bad = verdict.level === 'bad'
  const Icon = bad ? CircleX : TriangleAlert
  const tone = bad ? 'text-critical-text' : 'text-warning-text'
  return (
    <p
      className="flex items-start gap-1.5 text-sm text-ink-2"
      role="note"
      aria-label="学習の評価の注意"
    >
      <Icon className={`mt-0.5 size-4 shrink-0 ${tone}`} aria-hidden />
      <span>
        <strong className={`font-semibold ${tone}`}>注意: 学習の評価で{verdict.title}.</strong>
        {verdict.text && ` ${verdict.text}`}
      </span>
    </p>
  )
}
