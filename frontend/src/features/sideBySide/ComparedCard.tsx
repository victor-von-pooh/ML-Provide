import { useMutation } from '@tanstack/react-query'
import clsx from 'clsx'

import { useApi } from '../../api/client'
import type { SideBySide, SideBySideResult } from '../../api/types'
import { Button, Card, ErrorBox, Fold, StatTile } from '../../components/common'
import { isOutdated, modelNames } from '../../lib/sideBySide'
import { SideOutput, TextOutput } from './SideOutput'

/** 割合の差を, 符号の付いたポイントにする */
function points(value: number): string {
  const rounded = Math.round(value * 100)
  return `${rounded > 0 ? '+' : ''}${rounded === 0 ? 0 : rounded}`
}

/** 選ばれた割合の差の文. 多く選ばれたほうを先に言う */
function gapText({ value, low, high }: SideBySideResult['gap'], names: string[]): string {
  const [first = '', second = ''] = value < 0 ? [...names].reverse() : names
  const width = Math.abs(Math.round(value * 100))
  const said =
    width === 0
      ? '選ばれた割合は、2 つとも同じです'
      : `「${first}」が選ばれた割合は、「${second}」より ${width} ポイント高くなりました`
  // (全ての組が同じくらいのときは, 幅も 0 になる)
  if (low === null || high === null || low === high) return `${said}。`
  const range = value < 0 ? [-high, -low] : [low, high]
  return `${said} (差の 90 % の信頼区間は ${range.map(points).join(' から ')} ポイント)。`
}

/** 組ごとに, どちらのモデルが作ったかと自分の答えを見る欄 */
function PairsFold({ view, names }: { view: SideBySide; names: string[] }) {
  const api = useApi()
  return (
    <Fold title="組ごとのモデルと答え">
      <ul className={clsx('grid gap-4', !view.data && 'md:grid-cols-2 xl:grid-cols-3')}>
        {view.pairs.map((pair, number) => {
          const left = view.models.findIndex((model) => model.bundle === pair.left)
          return (
            <li key={number} className="rounded-lg border border-line p-3">
              <p className="mb-2 text-xs text-ink-3">
                {number + 1} 組目{pair.choice === 'same' && ' (同じくらい)'}
              </p>
              {view.data && (
                <div className="mb-2">
                  <TextOutput
                    url={api.sideUrl(view, number, 'input')}
                    label={`${number + 1} 組目の渡した文`}
                  />
                </div>
              )}
              <div className="grid grid-cols-2 items-start gap-2">
                {(['left', 'right'] as const).map((side, index) => {
                  const name = names[index === 0 ? left : 1 - left] ?? ''
                  const chosen = pair.choice === side
                  return (
                    <figure key={side} className="min-w-0">
                      <SideOutput
                        kind={view.kind}
                        url={api.sideUrl(view, number, side)}
                        label={`${number + 1} 組目の「${name}」`}
                      />
                      <figcaption
                        className={clsx(
                          'mt-1 text-xs break-words',
                          chosen ? 'font-semibold text-ink' : 'text-ink-3',
                        )}
                      >
                        {name}
                        {chosen && ' (選んだ)'}
                      </figcaption>
                    </figure>
                  )
                })}
              </div>
            </li>
          )
        })}
      </ul>
    </Fold>
  )
}

/** 数え終えた見比べの結果 */
export function ComparedCard({
  view,
  result,
  onChange,
}: {
  view: SideBySide
  result: SideBySideResult
  /** 組を足して, 記録が変わったら呼ぶ */
  onChange: (view: SideBySide) => void
}) {
  const api = useApi()
  const more = useMutation({
    mutationFn: () => api.addSidePairs(view.id),
    onSuccess: onChange,
  })
  const names = modelNames(view.models)
  const total = view.pairs.length
  const chosen = names[view.models.findIndex((model) => model.bundle === result.chosen)]
  const { alike } = result
  // 入力のデータから組を作るときは, 2 つの文が同じ件を除くので, 上限より少なくなることがある
  const added = view.data ? `最大 ${result.more} 組` : `${result.more} 組`
  return (
    <div className="flex min-w-0 flex-col gap-4">
      <Card
        name="見比べた結果"
        title={
          chosen
            ? `「${chosen}」のほうが良いと言えます`
            : `${total} 組では、どちらが良いか分かりませんでした`
        }
      >
        <div className="grid gap-3 sm:grid-cols-3">
          {result.models.map((model, index) => (
            <StatTile
              key={model.bundle}
              label={`「${names[index]}」を選んだ`}
              value={`${model.wins} 組`}
            />
          ))}
          <StatTile label="同じくらい" value={`${result.same} 組`} />
        </div>
        <p className="mt-4 text-sm">
          {alike}
          {alike && '違った件だけで数えると、'}
          {gapText(result.gap, names)}
        </p>
        {result.limits.length > 0 && (
          <ul className="mt-2 list-disc pl-5 text-sm text-ink-2">
            {/* (すぐ上に書いた文は繰り返さない) */}
            {result.limits
              .filter((limit) => !alike || !limit.startsWith(alike))
              .map((limit) => (
                <li key={limit}>{limit}</li>
              ))}
          </ul>
        )}
        {/* (モデルかデータが変わっていると, 同じ条件では足せない) */}
        {result.can_add && !isOutdated(view) && (
          <div className="mt-4 border-t border-line pt-4">
            <p className="mb-3 text-sm text-ink-2">
              あと{view.data ? '' : ' '}
              {added}を見ると、分かるかもしれません。足せるのは 1
              度だけです。足すと、本当は差が無いのに「良い」と出るおそれが、10 % から 15 %
              ほどに上がります。どの組をどちらのモデルが作ったかは、足した分も見終わると見られます。
            </p>
            <Button variant="primary" disabled={more.isPending} onClick={() => more.mutate()}>
              {view.data ? `組を足す (${added})` : `あと ${added}見る`}
            </Button>
            {/* (足す組を作れなかったら, サーバーは前の結果に理由を付けて返す) */}
            {(more.error ?? view.error) && (
              <div className="mt-3">
                <ErrorBox error={more.error ?? view.error} />
              </div>
            )}
          </div>
        )}
      </Card>
      {!result.can_add && <PairsFold view={view} names={names} />}
    </div>
  )
}
