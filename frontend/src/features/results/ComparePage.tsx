import { bundleLabel } from '../../lib/headings'
import { useQuery } from '@tanstack/react-query'
import clsx from 'clsx'
import { useState } from 'react'
import { Link, useSearchParams } from 'react-router'

import { useApi } from '../../api/client'
import type { Comparison, Result } from '../../api/types'
import { Card, ErrorBox, PageHeader, Spinner } from '../../components/common'
import { Crumbs } from '../../components/ui'
import { clusterUnit } from '../../lib/clusters'
import { compareSections, NONE_TEXT } from '../../lib/compare'
import { resultName, resultTime } from '../../lib/names'
import { useShortPathsIn } from '../../lib/useShortPath'

// 全ての結果で同じものの名前
const BASIS: Record<string, string> = {
  bundle: '同じ推論パッケージ',
  source: '同じ入力のファイル',
  problem: '同じ問題',
}

/** 列の見出しの結果の呼び名 (名前か案. どちらも無ければ「結果 n」) */
function columnName(result: Result, index: number) {
  return resultName(result, `結果 ${index + 1}`)
}

/** 結果を推論した順に並べ替える (時刻の無い結果は後ろ) */
function byTime(data: Comparison): Comparison {
  // API の chain_order (changes の並べ方) と同じく, 時刻の順で同じ時刻は id の順. 「何が違うか」の
  // 「→」と表の列の向きをそろえるため, 並べ方を変えるときは両方を変える
  const time = (result: Result) =>
    result.created_at ? new Date(result.created_at).getTime() : Number.POSITIVE_INFINITY
  const order = (a: Result, b: Result) => {
    if (time(a) !== time(b)) return time(a) < time(b) ? -1 : 1
    return a.id < b.id ? -1 : a.id > b.id ? 1 : 0
  }
  return { ...data, results: [...data.results].sort(order) }
}

/** 推論した順の, 隣どうしの結果の違い (段をつないだ結果どうし) */
function ChangesCard({ data }: { data: Comparison }) {
  const changes = data.changes ?? []
  if (changes.length === 0) return null
  // 結果は「結果 n (時刻)」で指す (名前は表の見出しに出ている. 案をそのまま名前にした結果で,
  // 名前と違いの文が 2 回並ばないため)
  const label = (id: string) => {
    const index = data.results.findIndex((result) => result.id === id)
    const result = data.results[index]
    return result ? `結果 ${index + 1} (${resultTime(result)})` : id
  }
  return (
    <Card title="何が違うか">
      <ul className="flex flex-col gap-1 text-sm">
        {changes.map((change) => (
          <li key={`${change.from}-${change.to}`}>
            <span className="font-medium">{`${label(change.from)} → ${label(change.to)}`}</span>
            {': '}
            {change.items.length > 0
              ? `${change.items.join('、')}。`
              : '違いは見つかりませんでした。'}
          </li>
        ))}
      </ul>
    </Card>
  )
}

/**
 * 目的変数の作り方が違う結果を並べたときの注意. 答え合わせの「必要だった」を結果ごとに別の決め方で
 * 数えているので, 損の数をそのまま並べず, 比べる相手との差で比べることを伝える
 */
function TargetNotice() {
  return (
    <section
      aria-label="損の物差しが違う"
      className="rounded-xl border border-warning/40 bg-warning/10 px-4 py-3 text-sm"
    >
      <p className="font-medium text-warning-text">
        目的変数の作り方が違う結果を並べている。損の数は同じ物差しで並ばない。
      </p>
      <p className="mt-1 text-ink-2">
        答え合わせで何を「必要だった」と数えるかが、結果ごとに違う。損の数をそのまま比べず、「比べる相手との損の差」で、それぞれが自分の比べる相手にどれだけ勝ったかを比べる。
      </p>
    </section>
  )
}

/** 比べの表 (行は項目, 列は結果. 違う行を目立たせる) */
function CompareTable({ data, onlyDiffers }: { data: Comparison; onlyDiffers: boolean }) {
  const sections = compareSections(data.results)
  return (
    <div className="relative overflow-auto rounded-xl border border-line bg-surface">
      <table className="w-full text-sm">
        <caption className="sr-only">
          {data.chain
            ? '結果ごとの答え合わせ、最終の答え、最終の答えの決め方、何で推論したか (違う行に「違う」の目印)'
            : data.grouping
              ? '結果ごとの結論、グループの大きさ、結果 1 からの割合の差、グループごとの列の特徴 (違う行に「違う」の目印)'
              : '結果ごとの結論、判断の内訳、意思決定 (違う行に「違う」の目印)'}
        </caption>
        <thead className="text-xs text-ink-3">
          <tr className="border-b border-line">
            <th scope="col" className="px-4 py-2 text-left font-normal">
              項目
            </th>
            {data.results.map((result, index) => {
              const name = columnName(result, index)
              return (
                <th key={result.id} scope="col" className="px-4 py-2 text-left font-normal">
                  <Link
                    to={`/results/${result.id}`}
                    className="font-medium text-accent-text hover:underline"
                  >
                    {name.text}
                  </Link>
                  {name.hint && <span className="ml-1">(名前の案)</span>}
                  {data.chain && <div>{resultTime(result)}</div>}
                </th>
              )
            })}
          </tr>
        </thead>
        {sections.map((section) => {
          const rows = section.rows.filter((row) => !onlyDiffers || row.differs)
          if (rows.length === 0) return null
          return (
            <tbody key={section.title} className="border-b border-line last:border-0">
              <tr>
                <th
                  scope="colgroup"
                  colSpan={data.results.length + 1}
                  className="bg-surface-2 px-4 py-1.5 text-left text-xs font-semibold text-ink-2"
                >
                  {section.title}
                </th>
              </tr>
              {rows.map((row) => (
                <tr key={row.label} className={clsx('align-top', row.differs && 'bg-warning/10')}>
                  <th scope="row" className="px-4 py-1.5 text-left font-medium">
                    {row.label}
                    {row.differs && (
                      <span className="ml-2 rounded bg-warning/20 px-1.5 text-xs font-medium text-warning-text">
                        違う
                      </span>
                    )}
                  </th>
                  {row.values.map((value, index) => (
                    <td
                      key={data.results[index]?.id ?? index}
                      className="tabular-nums max-w-xs px-4 py-1.5 break-words"
                    >
                      {value ?? NONE_TEXT}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          )
        })}
      </table>
    </div>
  )
}

/** 選んだ結果どうしの比べ (同じ推論パッケージか同じ入力の結果だけ) */
export function ComparePage() {
  const shortIn = useShortPathsIn()
  const api = useApi()
  const [params] = useSearchParams()
  const ids = (params.get('ids') ?? '').split(',').filter(Boolean)
  const [onlyDiffers, setOnlyDiffers] = useState(false)
  const compare = useQuery({
    queryKey: ['results', 'compare', ids],
    queryFn: () => api.compare(ids),
  })
  // 段をつないだ結果どうしは推論した順に並べる (何が違うかの「→」と同じ向きに読めるように)
  const data = compare.data?.chain ? byTime(compare.data) : compare.data
  return (
    <>
      <PageHeader
        title="結果どうしの比べ"
        subtitle={
          data?.comparable
            ? data.chain
              ? `「${data.results[0]?.chain?.problem ?? ''}」の段をつないだ ${data.results.length} つの結果`
              : `${data.basis.map((name) => BASIS[name]).join('、')}の ${data.results.length} つの結果`
            : '同じ推論パッケージか同じ入力の結果を並べる。'
        }
        breadcrumb={<Crumbs items={[{ to: '/results', label: '結果' }]} />}
      />
      {compare.isPending && <Spinner />}
      {compare.error && <ErrorBox error={compare.error} live={false} />}
      {data && !data.comparable && (
        <Card title="比べられない">
          <ul className="mb-3 flex list-disc flex-col gap-1 pl-5 text-sm">
            {data.reasons.map((reason) => (
              <li key={reason}>{reason}</li>
            ))}
          </ul>
          <ul className="flex flex-col gap-1 text-sm">
            {data.results.map((result, index) => (
              <li key={result.id}>
                <Link to={`/results/${result.id}`} className="text-accent-text hover:underline">
                  結果 {index + 1}
                </Link>
                <span className="ml-2 text-xs text-ink-3">
                  <span title={result.bundle?.name ?? undefined}>
                    {bundleLabel(result.bundle?.name, {
                      problem: result.problem_info?.name,
                      target: result.bundle?.target,
                      task: result.task,
                    })}
                  </span>{' '}
                  / <span title={result.source ?? undefined}>{shortIn(result.source)}</span>
                </span>
              </li>
            ))}
          </ul>
        </Card>
      )}
      {data?.comparable && (
        <div className="flex flex-col gap-3">
          <label className="flex items-center gap-2 text-sm text-ink-2">
            <input
              type="checkbox"
              checked={onlyDiffers}
              onChange={(event) => setOnlyDiffers(event.target.checked)}
            />
            違う行だけを出す
          </label>
          {data.chain && (
            <p className="text-xs text-ink-3">
              同じ問題で条件を変えて推論した結果を並べ、答え合わせの数、最終の答え、最終の答えの決め方、何で推論したかを比べる。名前は結果の画面で付けられる。
            </p>
          )}
          {data.chain && <ChangesCard data={data} />}
          {data.chain && data.same_target === false && <TargetNotice />}
          {data.grouping && (
            <p className="text-xs text-ink-3">
              同じグループ分けの推論パッケージの結果の、グループごとの件数と割合、学習のときの割合との差、結果
              1 からの割合の差、グループを作る列の特徴
              (数の列は平均、種類の列は最も多い値とグループの中の割合) 。割り当てた
              {clusterUnit(data.results[0]?.grouping?.kind)}の無いグループも 0 件で並べる。
            </p>
          )}
          <CompareTable data={data} onlyDiffers={onlyDiffers} />
        </div>
      )}
    </>
  )
}
