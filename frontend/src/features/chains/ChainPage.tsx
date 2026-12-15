import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Play } from 'lucide-react'
import { useCallback, useState } from 'react'
import { Link, useLocation, useNavigate, useParams } from 'react-router'

import { useApi } from '../../api/client'
import type { Chain, ChainPart, ShapeOptions } from '../../api/types'
import { PathField } from '../../components/PathPicker'
import { Button, Card, ErrorBox, Fold, PageHeader } from '../../components/common'
import { Crumbs, PageStatus } from '../../components/ui'
import { inputsText, partTitle, partTitleOf } from '../../lib/chain'
import { useStage } from '../../lib/stage'
import { CompareResultsCard, MAX_COMPARE } from '../results/CompareResultsCard'
import { ReadingPanel } from '../reading/ReadingPanel'

/** 1 つの段の推論パッケージを選ぶ欄 (① 決める欄. 段の中身は ③ の「段の中身」に置く) */
function PartCard({
  part,
  value,
  onChange,
}: {
  part: ChainPart
  value: string
  onChange: (value: string) => void
}) {
  const id = `chain-part-${part.index}`
  const mine = part.choices.filter((choice) => choice.from_part)
  const others = part.choices.filter((choice) => !choice.from_part)
  return (
    <Card title={`${partTitle(part)}${part.final ? ' (最終の答え)' : ''}`}>
      <label htmlFor={id} className="mb-1 block text-xs font-medium text-ink-2">
        推論パッケージ
      </label>
      {part.choices.length === 0 ? (
        <>
          <p className="text-sm text-warning-text">
            登録した推論パッケージがありません。この段の学習の結果を、推論パッケージの一覧の「推論パッケージを足す」→「実験の一覧から登録」で登録してください。
          </p>
          {/* この画面には登録のボタンが無いので, 一覧の実験の一覧のダイアログを開くリンクを置く */}
          <Link
            to="/?add=experiments"
            className="mt-2 inline-block text-sm font-medium text-accent-text hover:underline"
          >
            実験の一覧を開く
          </Link>
        </>
      ) : (
        <select
          id={id}
          value={value}
          onChange={(event) => onChange(event.target.value)}
          className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
        >
          <option value="">選んでください</option>
          {mine.length > 0 && (
            <optgroup label="この段の学習のプロジェクトから作ったもの">
              {mine.map((choice) => (
                <option key={choice.id} value={choice.id}>
                  {choice.name}
                </option>
              ))}
            </optgroup>
          )}
          {others.length > 0 && (
            <optgroup label="ほかの推論パッケージ">
              {others.map((choice) => (
                <option key={choice.id} value={choice.id}>
                  {choice.name}
                </option>
              ))}
            </optgroup>
          )}
        </select>
      )}
      {part.choices.length > 0 && mine.length === 0 && (
        <p className="mt-1 text-xs text-ink-3">
          この段の学習のプロジェクトから作った推論パッケージは、まだ登録されていません。
        </p>
      )}
    </Card>
  )
}

/**
 * 段の中身 (③ 詳しく見る欄). 段ごとの予測する列と前の段から受け取る列, 最終の答えの決め方.
 * 推論パッケージを選ぶのに要らないので, ① の段のカードから分けて置く
 */
function PartsDetail({ chain }: { chain: Chain }) {
  return (
    <Card title="段の中身">
      <ol className="flex flex-col gap-3">
        {chain.parts.map((part) => (
          <li key={part.id}>
            <p className="text-sm font-medium">{`${partTitle(part)}${part.final ? ' (最終の答え)' : ''}`}</p>
            <p className="text-sm">{`予測する列: ${part.outputs.join('、')}`}</p>
            <p className="text-sm text-ink-2">{inputsText(part, chain.parts)}</p>
          </li>
        ))}
      </ol>
      <p className="mt-3 text-sm text-ink-2">{`最終の答えの決め方: ${chain.decision_text}`}</p>
    </Card>
  )
}

/** 段ごとの推論パッケージを選び, 推論するファイルを渡して推論する欄 (① 決める欄) */
function ChainForm({ chain }: { chain: Chain }) {
  const api = useApi()
  const navigate = useNavigate()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  // 既定は段の学習のプロジェクトから作ったもののうち最後に登録したもの
  const [chosen, setChosen] = useState<Record<string, string>>(() =>
    Object.fromEntries(chain.parts.map((part) => [part.id, part.selected ?? ''])),
  )
  // 推論するデータの既定は, その問題で前に段をつないで推論したファイル (作り直したモデルで同じ
  // データを推論し直して見比べるため)
  const [source, setSource] = useState(chain.source ?? '')
  // 画面で決めた読み方 (欄を閉じていれば undefined で, 学習のときの読み方のまま)
  const [reading, setReading] = useState<{ options?: ShapeOptions; ready: boolean }>({
    ready: true,
  })
  const onOptions = useCallback(
    (options: ShapeOptions | undefined, ready: boolean) => setReading({ options, ready }),
    [],
  )
  const run = useMutation({
    mutationFn: () =>
      api.predictChain(chain.id, {
        bundles: chosen,
        source: source.trim(),
        ...(reading.options ? { options: reading.options } : {}),
      }),
    onSuccess: (result) => {
      client.invalidateQueries({ queryKey: ['results'] })
      client.invalidateQueries({ queryKey: ['progress'] })
      // 推論するデータの既定は開いたときの値で決めるので, 前の値を残さない
      client.removeQueries({ queryKey: ['chain', chain.id] })
      onProgressChange()
      navigate(`/results/${result.id}`)
    },
  })
  const missing = chain.parts.filter((part) => !chosen[part.id])
  const ready = missing.length === 0 && source.trim() !== '' && reading.ready
  return (
    <div className="flex flex-col gap-4">
      <p className="text-[15px]">
        {`1 段目から順に推論し、前の段の予測を次の段の入力にします。最終の答えは ${partTitleOf(chain.parts, chain.final)}の出力から出します。`}
      </p>
      {chain.parts.map((part) => (
        <PartCard
          key={part.id}
          part={part}
          value={chosen[part.id] ?? ''}
          onChange={(value) => setChosen((before) => ({ ...before, [part.id]: value }))}
        />
      ))}
      <Card title="推論する">
        <PathField
          id="chain-source"
          label="推論するデータ (最新の数日分など、各段の入力の列があるファイル)"
          value={source}
          onChange={setSource}
          pickFiles
        />
        {missing.length === 0 && (
          <ReadingPanel
            target={{ problem: chain.id, bundles: chosen, parts: chain.parts }}
            source={source}
            onOptions={onOptions}
          />
        )}
        {missing.length > 0 && (
          <p className="mt-2 text-xs text-ink-3">
            {`推論パッケージを選んでいない段があります: ${missing.map((part) => partTitle(part)).join('、')}。`}
          </p>
        )}
        <Button
          variant="primary"
          icon={Play}
          className="mt-4"
          disabled={!ready || run.isPending}
          onClick={() => run.mutate()}
        >
          {run.isPending ? '推論しています…' : '段をつないで推論する'}
        </Button>
        {run.error && (
          <div className="mt-3">
            <ErrorBox error={run.error} />
          </div>
        )}
      </Card>
    </div>
  )
}

/** 段に分けた問題の段をつないで推論する画面 */
export function ChainPage() {
  const api = useApi()
  const { id = '' } = useParams()
  const chain = useQuery({ queryKey: ['chain', id], queryFn: () => api.chain(id) })
  // ML-Studio から開いたときに, 段の推論パッケージを自動で登録した直後か
  const location = useLocation()
  const autoRegistered = (location.state as { autoRegistered?: boolean } | null)?.autoRegistered
  // この問題の段をつないだ結果 (条件を変えて推論し直す場所から離れずに比べるため)
  const results = useQuery({
    queryKey: ['results', 'all'],
    queryFn: () => api.results(),
    select: (items) => items.filter((item) => item.chain?.problem_id === id),
  })
  if (!chain.data) {
    return <PageStatus id={id} thing="段に分けた問題" error={chain.error} />
  }
  return (
    <>
      <PageHeader title={chain.data.name} subtitle="段をつないで推論する" breadcrumb={<Crumbs />} />
      {autoRegistered === true && (
        <p role="status" className="mb-4 text-sm text-ink-2">
          学習した最も新しい実験 (比べる相手を明らかに下回った実験を除く)
          の推論パッケージを登録し、段の既定にした。他の実験を使うときは、推論パッケージの一覧の「推論パッケージを足す」→「実験の一覧から登録」で登録してから、段の欄で選ぶ。
        </p>
      )}
      <ChainForm key={chain.data.id} chain={chain.data} />
      {/* ② 調整する欄は置かない (docs/DESIGN.md の「3 つの欄」). ③ は段の中身と結果の一覧 */}
      <div className="mt-6">
        <Fold key={chain.data.id} title="詳しく見る">
          <div className="flex flex-col gap-4">
            <PartsDetail chain={chain.data} />
            <CompareResultsCard
              title="この問題の結果"
              results={results}
              showBundle={false}
              hint={`条件を変えて推論した結果を 2 つから ${MAX_COMPARE} つ選ぶと、答え合わせの数と最終の答えを並べて比べる。名前は結果の画面で付けられる。`}
            />
          </div>
        </Fold>
      </div>
    </>
  )
}
