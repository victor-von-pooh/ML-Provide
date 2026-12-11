import { useQuery } from '@tanstack/react-query'

import { useApi } from '../../api/client'
import { Card, ErrorBox, PageHeader, Spinner } from '../../components/common'
import { Crumbs } from '../../components/ui'
import { PolicyResultList } from '../policies/PolicyResults'
import { CompareResultsCard, MAX_COMPARE } from './CompareResultsCard'

/** 全ての推論パッケージの結果と, 方策の結果 (新しい順). パッケージの結果は選んで比べる */
export function ResultsPage() {
  const api = useApi()
  const results = useQuery({ queryKey: ['results', 'all'], queryFn: () => api.results() })
  const policies = useQuery({
    queryKey: ['policy-results', 'all'],
    queryFn: () => api.policyResults(),
  })
  return (
    <>
      <PageHeader
        title="結果"
        subtitle="推論した結果。推論パッケージを消しても結果は残る。"
        breadcrumb={<Crumbs />}
      />
      <div className="flex flex-col gap-4">
        <CompareResultsCard
          title="推論パッケージの結果"
          results={results}
          showBundle
          hint={`同じ推論パッケージか同じ入力のファイルの結果を 2 つから ${MAX_COMPARE} つ選ぶと、結論、判断の内訳、意思決定を並べて比べる。段をつないだ結果は、同じ問題の結果どうしで答え合わせの数を比べる。`}
        />
        <Card title="方策の結果">
          {policies.isPending && <Spinner />}
          {policies.error && <ErrorBox error={policies.error} live={false} />}
          {policies.data && <PolicyResultList results={policies.data} showPolicy />}
        </Card>
      </div>
    </>
  )
}
