import { useQuery } from '@tanstack/react-query'
import { Link } from 'react-router'

import { useApi } from '../../api/client'
import { Card } from '../../components/common'
import { partsText } from '../../lib/chain'

/**
 * 推論パッケージの一覧の上に出す, 段に分けた問題の行 (段をつないで推論する画面へ).
 * ML-Studio で問題を選んでいれば, その問題が段に分けた問題のときだけ出す.
 * 合うテンプレートの無い段がある問題と, 段の間で表の列でないものを渡す問題は, この画面ではつなげないので出さない
 */
export function ChainsCard({ project }: { project: string | null }) {
  const api = useApi()
  const chains = useQuery({ queryKey: ['chains'], queryFn: api.chains })
  const shown = (chains.data ?? []).filter(
    (chain) => chain.joinable && (project === null || chain.id === project),
  )
  if (shown.length === 0) return null
  return (
    <Card title="段に分けた問題" className="mb-4">
      <p className="mb-3 text-sm text-ink-2">
        段ごとに推論パッケージを選ぶ。前の段の予測が、次の段の入力になる。
      </p>
      <ul className="flex flex-col gap-2">
        {shown.map((chain) => (
          <li key={chain.id} className="flex flex-wrap items-center gap-x-3 gap-y-1">
            <Link
              to={`/chains/${chain.id}`}
              className="font-medium text-accent-text hover:underline"
            >
              {chain.name}
            </Link>
            <span className="text-sm text-ink-2">{partsText(chain.parts)}</span>
          </li>
        ))}
      </ul>
    </Card>
  )
}
