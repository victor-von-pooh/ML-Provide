import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Link, useNavigate, useParams } from 'react-router'

import { useApi } from '../../api/client'
import type { SideBySide } from '../../api/types'
import { Button, Card, ErrorBox, MoreMenu, PageHeader } from '../../components/common'
import { Crumbs, PageStatus } from '../../components/ui'
import { isOutdated, isRebuilt, modelNames } from '../../lib/sideBySide'
import { AnswerCard } from './AnswerCard'
import { ComparedCard } from './ComparedCard'

/** 作っている途中の進みを読み直す間隔 (ミリ秒) */
const POLL_MILLISECONDS = 1000

/** 出力を作っている間の欄 (作り終えると, 答える欄に替わる) */
function MakingCard({ view }: { view: SideBySide }) {
  const total = view.pairs.length
  return (
    <Card title="見比べるものを作っています">
      <div className="flex items-center gap-3">
        <div
          role="progressbar"
          aria-label="作り終えた組"
          aria-valuemin={0}
          aria-valuemax={total}
          aria-valuenow={view.made}
          className="h-2 w-full max-w-md overflow-hidden rounded-full bg-surface-2"
        >
          <div className="h-full bg-accent" style={{ width: `${(view.made / total) * 100}%` }} />
        </div>
        <span className="tabular-nums shrink-0 text-sm text-ink-2">
          {view.made} / {total} 組
        </span>
      </div>
      <div className="mt-4 flex flex-col gap-2 text-sm text-ink-2">
        <p>
          作り終えると、2 つのモデルが作ったものを左右に並べます。良いと思うほうを選んでください。
        </p>
        {view.data && (
          <p>
            どちらのモデルも学習に使っていない件から、ランダムに選びます。2
            つの文が同じ件は組にしないので、組の数は減ることがあります。
          </p>
        )}
        {view.counted === 0 && !view.data && (
          <p>
            {total} 組なら、10 組のうち 7 組か 8
            組で片方が選ばれるくらいの差があれば、良いと言えます。小さな差は、分からないことがあります。
          </p>
        )}
        <p>この画面を閉じても、続けて作ります。</p>
      </div>
    </Card>
  )
}

/** 同じ 2 つとデータの見比べを始める (中身が同じなら前の続き, 変わっていれば新しい記録が返る) */
function useStart(view: SideBySide, onSuccess: (view: SideBySide) => void) {
  const api = useApi()
  return useMutation({
    mutationFn: () => {
      const [first, second] = view.models.map((model) => model.bundle)
      const data = view.data ? { source: view.data.source, options: view.data.options } : undefined
      return api.startSideBySide([first ?? '', second ?? ''], data)
    },
    onSuccess,
  })
}

/** 出力を作れずに止まったときの欄 */
function StoppedCard({
  view,
  onChange,
}: {
  view: SideBySide
  onChange: (view: SideBySide) => void
}) {
  const again = useStart(view, onChange)
  return (
    <Card title="見比べるものを作れていません">
      {view.error ? (
        <ErrorBox error={view.error} live={false} />
      ) : (
        <p className="text-sm text-ink-2">
          作っている途中で、アプリが止まりました。もう一度作ってください。
        </p>
      )}
      <Button
        variant="primary"
        className="mt-4"
        disabled={again.isPending}
        onClick={() => again.mutate()}
      >
        もう一度作る
      </Button>
      {again.error && (
        <div className="mt-3">
          <ErrorBox error={again.error} />
        </div>
      )}
    </Card>
  )
}

/** 見比べた後に推論パッケージかデータが変わったことの知らせ (今のモデルとデータで始め直せる) */
function ChangedCard({
  view,
  onChange,
}: {
  view: SideBySide
  onChange: (view: SideBySide) => void
}) {
  const start = useStart(view, onChange)
  const names = modelNames(view.models)
  const changed = names.filter((_, index) => view.models[index]?.bundle_now === 'changed')
  if (!isOutdated(view)) return null
  const when = view.result ? '見比べた' : '見比べを始めた'
  return (
    <Card
      title={
        isRebuilt(view) ? `${when}後に作り直されています` : `${when}後にデータが変わっています`
      }
    >
      <p className="text-sm text-ink-2">
        {changed.length > 0
          ? `${changed.map((name) => `「${name}」`).join('と')}の推論パッケージが作り直されています。この見比べは、作り直す前のモデルのものです。`
          : '2 つのモデルに渡す文のデータの中身が変わっています。この見比べは、変わる前のデータのものです。'}
      </p>
      <Button
        variant="primary"
        className="mt-4"
        disabled={start.isPending}
        onClick={() => start.mutate()}
      >
        {changed.length > 0 ? '今のモデルで見比べる' : '今のデータで見比べる'}
      </Button>
      {start.error && (
        <div className="mt-3">
          <ErrorBox error={start.error} />
        </div>
      )}
    </Card>
  )
}

/** 2 つのモデルが作ったものを見比べて, どちらが良いかに答える画面 */
export function SideBySidePage() {
  const api = useApi()
  const navigate = useNavigate()
  const client = useQueryClient()
  const { id = '' } = useParams()
  const key = ['side-by-side', id]
  const { data, error } = useQuery({
    queryKey: key,
    queryFn: () => api.sideBySide(id),
    refetchInterval: (query) => (query.state.data?.state === 'making' ? POLL_MILLISECONDS : false),
  })
  const change = (view: SideBySide) => {
    client.setQueryData(['side-by-side', view.id], view)
    // (作り直した推論パッケージで始めると, 新しい記録になる)
    if (view.id !== id) navigate(`/side-by-side/${view.id}`)
  }
  const remove = useMutation({
    mutationFn: () => api.deleteSideBySide(id),
    onSuccess: () => {
      client.removeQueries({ queryKey: key })
      navigate(`/bundles/${data?.models[0]?.bundle ?? ''}`)
    },
  })
  if (!data) return <PageStatus id="見比べ" thing="見比べ" error={error} />
  const names = modelNames(data.models)
  return (
    <>
      <PageHeader
        title="2 つのモデルの見比べ"
        subtitle={data.models.map((model, index) => (
          <span key={model.bundle}>
            {index > 0 && ' と '}
            <Link to={`/bundles/${model.bundle}`} className="text-accent-text hover:underline">
              {names[index]}
            </Link>
          </span>
        ))}
        breadcrumb={<Crumbs />}
        actions={
          <MoreMenu
            actions={[
              {
                label: '消す',
                danger: true,
                disabled: remove.isPending,
                onSelect: () =>
                  window.confirm(
                    'この見比べを消しますか (答えと、作ったものを消す。始め直すと、新しく作り直す)',
                  ) && remove.mutate(),
              },
            ]}
          />
        }
      />
      <div className="flex min-w-0 flex-col gap-4">
        {(remove.error ?? error) && <ErrorBox error={remove.error ?? error} />}
        <ChangedCard key={`changed-${id}`} view={data} onChange={change} />
        {data.state === 'making' && <MakingCard view={data} />}
        {data.state === 'stopped' && !isOutdated(data) && (
          <StoppedCard view={data} onChange={change} />
        )}
        {data.state === 'answering' && (
          <AnswerCard key={data.created_at} view={data} onChange={change} />
        )}
        {data.result && <ComparedCard view={data} result={data.result} onChange={change} />}
      </div>
    </>
  )
}
