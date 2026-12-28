import { useQuery } from '@tanstack/react-query'
import { FolderInput } from 'lucide-react'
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
import { chosenProblem } from '../../lib/bundleScope'
import { formatTime } from '../../lib/format'
import { STAGE_NAMES, useStage } from '../../lib/stage'
import { VerdictNote } from './VerdictNote'

/** 一覧から登録する推論パッケージの名前 (問題の名前と実験の場所) */
function experimentName(row: { problem: string; experiment: string; value?: string }): string {
  const name = `${row.problem} (${row.experiment})`
  return row.value ? `${row.value} / ${name}` : name
}

/** 使う値の推論パッケージを作れなかった理由 (値ごとの行だけが持つ) */
function reasonOf(row: ExperimentRow | PolicyExperimentRow): string | null {
  return 'reason' in row ? (row.reason ?? null) : null
}

/** 行の判定 (推論パッケージの行だけが持つ. 方策パッケージの行は null) */
function verdictOf(row: ExperimentRow | PolicyExperimentRow): RunVerdict | null {
  return 'verdict' in row ? row.verdict : null
}

/** 一覧の行を見分ける文字 (推論パッケージの無い値の行は, 実験と値の名前) */
function experimentKey(row: ExperimentRow | PolicyExperimentRow): string {
  return row.path ?? `${row.project}\n${experimentName(row)}`
}

/** 一覧の 1 行と, 登録済みなら開く画面の場所 */
interface Row {
  row: ExperimentRow | PolicyExperimentRow
  opened: string | null
}

/** 推論パッケージの種類ごとの, 一覧の読み方と文 */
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
    caption: '推論パッケージがある実験',
    intro: '学習が推論パッケージ (inference) を作った実験',
    checking: '推論パッケージを確認しています',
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
    caption: '方策パッケージがある実験',
    intro: '学習が方策パッケージ (policy。policy.json がある) を書き出した実験',
    checking: '方策パッケージを確認しています',
  },
} as const

/**
 * 問題に記録した学習のプロジェクトの, 推論パッケージか方策パッケージを持つ実験の一覧.
 * 場所を打たずに, 学習した実験の推論パッケージを登録する
 */
export function ExperimentsDialog({
  kind = 'bundle',
  onClose,
  onRegister,
  pending,
  error,
}: {
  /** 並べるパッケージの種類 (推論パッケージか方策パッケージ) */
  kind?: keyof typeof KINDS
  onClose: () => void
  /**
   * 推論パッケージの場所と, 登録する名前 (問題の名前と実験の場所). ML-Studio で選んだ問題の実験から登録する
   * 推論パッケージは, その識別子も渡す (登録と同時につなぐため)
   */
  onRegister: (path: string, name: string, problem?: string, problemName?: string) => void
  pending: boolean
  /** 登録できなかった理由 */
  error: Error | null
}) {
  const api = useApi()
  // ML-Studio で問題を選んでいれば, その問題が記録した学習のプロジェクトの実験に絞る
  // (上限で打ち切る前に絞るように API に渡す). ML-Studio で問題を替えるとまた絞る
  const { project } = useStage()
  const [showAll, setShowAll] = useState(false)
  const [allFor, setAllFor] = useState(project)
  if (allFor !== project) {
    // ML-Studio で問題を替えたら外した状態を消す (A → B → A で外したままにしない)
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
  // 選んだ問題の名前 (一覧の行から読む. 読めないときは識別子)
  // (一覧を読むまでは出さない. 識別子から名前へのちらつきを避けるため)
  const named =
    project === null || !data
      ? undefined
      : data.experiments
          .flatMap(({ row }) => row.problems)
          .find((item) => item.id === project)
          ?.name?.trim()
  const chosen = project === null || !data ? null : named || project
  // 画面の文で選んだ問題を指す言葉 (12 桁の識別子はユーザーには意味が分からないので書かない)
  const chosenText = chosenProblem(named)
  // 一覧の行の推論パッケージを登録する (選んだ問題の実験のパッケージは, その問題につなぐ)
  const register = (row: ExperimentRow | PolicyExperimentRow) =>
    row.path !== null &&
    onRegister(
      row.path,
      experimentName(row),
      kind === 'bundle' && project !== null && row.problem_ids.includes(project)
        ? project
        : undefined,
      named || undefined,
    )
  return (
    <Dialog title="実験の一覧から登録" onClose={onClose} busy={pending}>
      <p className="mb-3 text-xs text-ink-3">
        {STAGE_NAMES.problem}の段階で学習のプロジェクトを書き出した問題から、{config.intro}
        を新しい順に並べます。推論パッケージはコピーせずに、場所だけを保存します。
      </p>
      {kind === 'bundle' && project !== null && chosen !== null && (
        <p className="mb-3 text-xs text-ink-3">
          {chosenText}の実験から登録した推論パッケージは登録と同時にその問題につなぎます
          (つなぐと、問題の設定を直したときに{STAGE_NAMES.infer}
          の段階が古いと判定されます)。他の問題の実験の推論パッケージは つながずに登録します。
        </p>
      )}
      {project !== null && chosen !== null && (
        <label className="mb-3 flex items-center gap-2 text-xs text-ink-2">
          <input
            type="checkbox"
            checked={!filtering}
            onChange={(event) => setShowAll(event.target.checked)}
          />
          {`全ての問題の実験を出す (出さなければ、${chosenText}の実験だけ)`}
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
          選んだ問題が記録した学習のプロジェクトに、推論パッケージがある実験がありません。全ての問題の実験を出すか、「場所で登録」を使ってください。先に学習することもできます。
        </p>
      )}
      {data && data.experiments.length === 0 && !filtering && (
        <p role="status" className="text-sm text-ink-2">
          推論パッケージがある実験がありません ({data.projects} 個の学習のプロジェクトを見ました)。
          {STAGE_NAMES.problem}
          の段階で学習のプロジェクトを書き出して学習するか、「場所で登録」を使います。
          {STAGE_NAMES.problem}の段階の保存先:{' '}
          <span className="font-mono text-xs">{data.problems}</span>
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
              {/* 狭い幅では時刻を実験の場所の下に出し, 列を 2 つにする (「登録」をはみ出させないため) */}
              <th scope="col" className="hidden px-2 py-1 text-left font-normal sm:table-cell">
                推論パッケージを作った時刻
              </th>
              <th scope="col" className="px-2 py-1 text-right font-normal">
                <span className="sr-only">操作</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {data.experiments.map(({ row, opened }) => (
              <tr key={experimentKey(row)} className="border-b border-line last:border-0">
                <th scope="row" className="px-2 py-2 text-left font-normal">
                  {'value' in row && row.value && (
                    <span className="block font-medium">{row.value}</span>
                  )}
                  <span className="font-medium">{row.problem}</span>{' '}
                  <span className="break-all font-mono text-xs">{row.experiment}</span>
                  {row.path !== null && (
                    <span className="block break-all font-mono text-xs text-ink-3">{row.path}</span>
                  )}
                  <span className="block text-xs text-ink-2 sm:hidden">
                    {`推論パッケージを作った時刻: ${formatTime(row.modified)}`}
                  </span>
                  {reasonOf(row) !== null ? (
                    <span className="block text-xs text-ink-2">
                      推論パッケージを作れませんでした。{reasonOf(row)}
                    </span>
                  ) : (
                    !opened && <VerdictNote verdict={verdictOf(row)} />
                  )}
                </th>
                <td className="hidden whitespace-nowrap px-2 py-2 text-ink-2 sm:table-cell">
                  {formatTime(row.modified)}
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
                  ) : row.path === null ? null : verdictOf(row)?.level === 'bad' ? (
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
          実験が多いので、一覧は途中までです。他の推論パッケージは「場所で登録」で選びます。
        </p>
      )}
    </Dialog>
  )
}
