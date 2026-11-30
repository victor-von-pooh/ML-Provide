import { useQuery } from '@tanstack/react-query'
import { CircleX, FolderInput, TriangleAlert } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router'

import { useApi, type Api } from '../../api/client'
import type {
  ExperimentList,
  ExperimentRow,
  PolicyExperimentRow,
  RunVerdict,
} from '../../api/types'
import { Button, Dialog, ErrorBox, Spinner } from '../../components/common'
import { useStage } from '../../lib/stage'

/** 一覧から登録する一式の名前 (問題の名前と実験の場所) */
function experimentName(row: { problem: string; experiment: string }): string {
  return `${row.problem} (${row.experiment})`
}

/** 行の判定 (推論の一式の行だけが持つ. 方策の一式の行は null) */
function verdictOf(row: ExperimentRow | PolicyExperimentRow): RunVerdict | null {
  return 'verdict' in row ? row.verdict : null
}

/**
 * 行に添える判定. 赤は見出しと数を入れた文と偶然で起きる見込み, 黄は注意の見出しと数を入れた文.
 * 緑と判定できない場合は出さない (判定できないだけで悪いと分かったわけではないため)
 */
function VerdictNote({ verdict }: { verdict: RunVerdict | null }) {
  if (verdict?.level === 'bad') {
    return (
      <span className="mt-1.5 block font-sans">
        <span className="flex items-center gap-1 text-sm font-medium text-critical-text">
          <CircleX className="size-4 shrink-0" aria-hidden />
          {verdict.title}
        </span>
        {verdict.text && <span className="block text-xs text-ink">{verdict.text}</span>}
        {verdict.chance && <span className="block text-xs text-ink-2">{verdict.chance}</span>}
      </span>
    )
  }
  if (verdict?.level === 'unclear') {
    return (
      <span className="mt-1.5 block font-sans">
        <span className="flex items-center gap-1 text-xs text-warning-text">
          <TriangleAlert className="size-3.5 shrink-0" aria-hidden />
          注意: {verdict.title}
        </span>
        {verdict.text && <span className="block text-xs text-ink-2">{verdict.text}</span>}
      </span>
    )
  }
  return null
}

/** 一覧の 1 行と, 登録済みなら開く画面の場所 */
interface Row {
  row: ExperimentRow | PolicyExperimentRow
  opened: string | null
}

/** 一式の種類ごとの, 一覧の読み方と文 */
const KINDS = {
  bundle: {
    key: 'experiments',
    load: async (api: Api, project: string | null): Promise<ExperimentList<Row>> => {
      const data = await api.experiments(project)
      return {
        ...data,
        experiments: data.experiments.map((row) => ({
          row,
          opened: row.bundle_id ? `/bundles/${row.bundle_id}` : null,
        })),
      }
    },
    caption: '推論の一式を持つ実験',
    intro: '学習が推論の一式 (inference) を作った実験',
    checking: '推論の一式を確認しています',
  },
  policy: {
    key: 'policy-experiments',
    load: async (api: Api, project: string | null): Promise<ExperimentList<Row>> => {
      const data = await api.policyExperiments(project)
      return {
        ...data,
        experiments: data.experiments.map((row) => ({
          row,
          opened: row.policy_id ? `/policies/${row.policy_id}` : null,
        })),
      }
    },
    caption: '方策の一式を持つ実験',
    intro: '学習が方策の一式 (policy. policy.json を持つ) を書き出した実験',
    checking: '方策の一式を確認しています',
  },
} as const

/**
 * 問題に記録した学習のプロジェクトの, 推論の一式か方策の一式を持つ実験の一覧.
 * 場所を打たずに, 学習した実験の一式を登録する
 */
export function ExperimentsDialog({
  kind = 'bundle',
  onClose,
  onRegister,
  pending,
  error,
}: {
  /** 並べる一式の種類 (推論の一式か方策の一式) */
  kind?: keyof typeof KINDS
  onClose: () => void
  /**
   * 一式の場所と, 登録する名前 (問題の名前と実験の場所). 殻で選んだ問題の実験から登録する
   * 推論の一式は, その識別子も渡す (登録と同時につなぐため)
   */
  onRegister: (path: string, name: string, problem?: string, problemName?: string) => void
  pending: boolean
  /** 登録できなかった理由 */
  error: Error | null
}) {
  const api = useApi()
  // 殻で問題を選んでいれば, その問題が記録した学習のプロジェクトの実験に絞る
  // (上限で打ち切る前に絞るように API に渡す). 殻で問題を替えるとまた絞る
  const { project } = useStage()
  const [showAll, setShowAll] = useState(false)
  const [allFor, setAllFor] = useState(project)
  if (allFor !== project) {
    // 殻で問題を替えたら外した状態を消す (A → B → A で外したままにしない)
    setAllFor(project)
    setShowAll(false)
  }
  const filtering = project !== null && !showAll
  const asked = filtering ? project : null
  // 開くたびに読み直す (学習が終わった実験を拾うため)
  const config = KINDS[kind]
  const listing = useQuery({
    queryKey: [config.key, asked],
    queryFn: () => config.load(api, asked),
    staleTime: 0,
  })
  const data = listing.data
  // 選んだ問題の名前 (一覧の行から読む. 読めないときだけ識別子)
  // (一覧を読むまでは出さない. 識別子から名前へのちらつきを避けるため)
  const chosen =
    project === null || !data
      ? null
      : (data.experiments.flatMap(({ row }) => row.problems).find((item) => item.id === project)
          ?.name ?? project)
  // 一覧の行の一式を登録する (選んだ問題の実験の推論の一式は, その問題につなぐ)
  const register = (row: ExperimentRow | PolicyExperimentRow) =>
    onRegister(
      row.path,
      experimentName(row),
      kind === 'bundle' && project !== null && row.problem_ids.includes(project)
        ? project
        : undefined,
      chosen ?? undefined,
    )
  return (
    <Dialog title="実験の一覧から登録" onClose={onClose} busy={pending}>
      <p className="mb-3 text-xs text-ink-3">
        問題の設定の段階で学習のプロジェクトを書き出した問題から, {config.intro}
        を新しい順に並べます. 推論の一式はコピーせずに, 場所だけを覚えます.
      </p>
      {kind === 'bundle' && project !== null && chosen !== null && (
        <p className="mb-3 text-xs text-ink-3">
          選んだ問題 {chosen} の実験から登録した一式は登録と同時にその問題につなぎます (つなぐと,
          問題の設定を直したときに推論の段階が古いと判定されます). 他の問題の実験の一式は
          つながずに登録します.
        </p>
      )}
      {project !== null && chosen !== null && (
        <label className="mb-3 flex items-center gap-2 text-xs text-ink-2">
          <input
            type="checkbox"
            checked={!filtering}
            onChange={(event) => setShowAll(event.target.checked)}
          />
          全ての問題の実験を出す (出さなければ, 選んだ問題 {chosen}
          の実験だけ)
        </label>
      )}
      {listing.isPending && <Spinner label="実験を探しています" />}
      {pending && <Spinner label={config.checking} />}
      {error && (
        <div className="mb-3">
          <ErrorBox error={error} />
        </div>
      )}
      {listing.error && <ErrorBox error={listing.error} live={false} />}
      {data && data.experiments.length === 0 && filtering && (
        <p role="status" className="text-sm text-ink-2">
          選んだ問題が記録した学習のプロジェクトに, 推論の一式を持つ実験がありません.
          全ての問題の実験を出すか, 「場所で登録」を使ってください. 先に学習することもできます.
        </p>
      )}
      {data && data.experiments.length === 0 && !filtering && (
        <p role="status" className="text-sm text-ink-2">
          推論の一式を持つ実験がありません ({data.projects} 個の学習のプロジェクトを見ました).
          問題の設定の段階で学習のプロジェクトを書き出して学習するか, 「場所で登録」を使います.
          問題の設定の段階の保存先: <span className="font-mono text-xs">{data.problems}</span>
        </p>
      )}
      {data && data.experiments.length > 0 && (
        <table className="w-full table-auto text-sm">
          <caption className="sr-only">{config.caption}</caption>
          <thead className="text-xs text-ink-3">
            <tr className="border-b border-line">
              <th scope="col" className="px-2 py-1 text-left font-normal">
                問題と実験
              </th>
              <th scope="col" className="px-2 py-1 text-left font-normal">
                推論の一式を作った時刻
              </th>
              <th scope="col" className="px-2 py-1 text-right font-normal">
                <span className="sr-only">操作</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {data.experiments.map(({ row, opened }) => (
              <tr key={row.path} className="border-b border-line last:border-0">
                <th scope="row" className="px-2 py-2 text-left font-normal">
                  <span className="font-medium">{row.problem}</span>{' '}
                  <span className="font-mono text-xs">{row.experiment}</span>
                  <span className="block break-all font-mono text-xs text-ink-3">{row.path}</span>
                  {!opened && <VerdictNote verdict={verdictOf(row)} />}
                </th>
                <td className="whitespace-nowrap px-2 py-2 text-ink-2">
                  {new Date(row.modified).toLocaleString('ja-JP')}
                </td>
                <td className="whitespace-nowrap px-2 py-2 text-right">
                  {opened ? (
                    <Link
                      to={opened}
                      onClick={onClose}
                      className="text-xs text-accent-text hover:underline"
                    >
                      登録済み
                    </Link>
                  ) : verdictOf(row)?.level === 'bad' ? (
                    // 赤の実験は「登録」の代わりに, 判定を承知の上で登録するボタン
                    <Button
                      variant="ghost"
                      className="whitespace-nowrap"
                      disabled={pending}
                      aria-label={`${experimentName(row)} を承知の上で登録する`}
                      onClick={() => register(row)}
                    >
                      承知の上で登録する
                    </Button>
                  ) : (
                    <Button
                      icon={FolderInput}
                      className="whitespace-nowrap"
                      disabled={pending}
                      aria-label={`${experimentName(row)} を登録`}
                      onClick={() => register(row)}
                    >
                      登録
                    </Button>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {data?.truncated && (
        <p className="mt-2 text-xs text-warning-text">
          実験が多いので, 一覧は途中までです. 他の一式は「場所で登録」で選びます.
        </p>
      )}
    </Dialog>
  )
}
