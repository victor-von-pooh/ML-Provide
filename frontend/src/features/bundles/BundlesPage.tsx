import { bundleNaming, monitorLabel } from '../../lib/headings'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { FlaskConical, FolderInput, ListChecks, Package, PackagePlus, Plus } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router'

import { useApi } from '../../api/client'
import type { Bundle, RunVerdict } from '../../api/types'
import { PathPicker } from '../../components/PathPicker'
import {
  Badge,
  Button,
  Card,
  Dialog,
  EmptyState,
  ErrorBox,
  PageHeader,
  Spinner,
} from '../../components/common'
import { firstTry, forgetTry } from '../../lib/autoRegister'
import { belongsToProject } from '../../lib/bundleScope'
import { formatNumber, formatTime, KIND_LABELS, TASK_LABELS } from '../../lib/format'
import { FORM_LABELS, isColumnOutput, ROLE_LABELS } from '../../lib/outputs'
import { classesText } from '../../lib/ready'
import { STAGE_NAMES, useStage } from '../../lib/stage'
import { ChainsCard } from '../chains/ChainsCard'
import { MoreCard, MoreItem } from '../results/ClassSummary'
import { CreateBundleDialog } from './CreateBundleDialog'
import { ExperimentsDialog } from './ExperimentsDialog'
import { ReadyBundleDialog } from './ReadyBundleDialog'
import { VerdictNote } from './VerdictNote'

/** 推論パッケージの行の, 種類とタスクとクラス */
function bundleSummary(bundle: Bundle): string {
  const description = bundle.description
  if (!description) return ''
  const kind = KIND_LABELS[description.kind] ?? description.kind
  // 予測 (時系列) は種類と重なるので, 種類の後は「予測」だけ
  const task =
    description.task === 'forecasting'
      ? '予測'
      : (TASK_LABELS[description.task] ?? description.task)
  // 列の出力でない推論パッケージは, 出力の形と役割
  if (!isColumnOutput(description)) {
    const form = description.output?.form ?? ''
    const role = description.role ?? 'predict'
    const roleLabel = ROLE_LABELS[role] ?? role
    // 既製の埋め込みの群分けは既製のモデルの出どころも添える
    const library = description.ready ? ` (${description.ready.library})` : ''
    return `${kind}${library}から${FORM_LABELS[form] ?? form} (${roleLabel})`
  }
  // 既製のモデルは種類が多い (ImageNet は 1000) ので数と先頭だけ
  if (description.kind === 'ready') {
    const library = description.ready ? ` (${description.ready.library})` : ''
    return `${kind}${library}の画像の${task} (${description.classes.length.toLocaleString()} 種類)`
  }
  const classes = description.classes.length > 0 ? ` (${classesText(description.classes)})` : ''
  return `${kind}の${task}${classes}`
}

/** 登録した推論パッケージの一覧 */
export function BundlesPage() {
  const api = useApi()
  const navigate = useNavigate()
  const client = useQueryClient()
  const bundles = useQuery({ queryKey: ['bundles'], queryFn: api.bundles })
  const [dialog, setDialog] = useState<
    'register' | 'experiments' | 'create' | 'ready' | 'verdict' | null
  >(null)
  // ML-Studio で問題を選んでいれば, その問題の推論パッケージに絞る (他のパッケージは「全ての推論パッケージを出す」で出す)
  // 問題は, つないだ問題か出どころ (問題が記録したプロジェクトの実験の中) で合わせる
  const { project, onStageChange, onProgressChange } = useStage()
  // 学習が要る問題で推論パッケージも, パッケージを持つ実験も無いとき (進みの blocked の戻り先が学習・評価) は,
  // 学習・評価の段階を名指す. 進みを読めなければ出さない
  const progress = useQuery({
    queryKey: ['progress', project],
    queryFn: () => api.progress(project ?? ''),
    enabled: project !== null,
  })
  const progressState = progress.data?.state
  const blocked = project !== null && progressState === 'blocked' && progress.data?.back === 'train'
  // 段に分けた問題で, 一部の段だけ学習した (none) か学習の結果が古い段がある (stale) ときは,
  // 前提が不足ではないが, 次にすることが無い (null). このときも学習の残る段を名指す
  const partsLeft =
    project !== null &&
    progress.data?.next == null &&
    (progressState === 'none' || (progressState === 'stale' && progress.data?.back === 'train'))
  // 段に分けた問題では, 学習が済んでいない段と選ぶ段をサーバーの短い文で出す (段の一覧は
  // 段をつなぐ行と同じ問い合わせ. 読み終えるまで文を出さず, 読めなければ段に分けない問題の文)
  const chains = useQuery({ queryKey: ['chains'], queryFn: api.chains })
  const chained =
    (blocked || partsLeft) &&
    Boolean(progress.data?.summary) &&
    (chains.data ?? []).some((chain) => chain.id === project)
  const needsTrain = blocked || chained
  const [showAll, setShowAll] = useState(false)
  const [allFor, setAllFor] = useState(project)
  if (allFor !== project) {
    // ML-Studio で問題を替えたら外した状態を消す (A → B → A で外したままにしない)
    setAllFor(project)
    setShowAll(false)
  }
  const filtering = project !== null && !showAll
  const shown = bundles.data?.filter(
    (bundle) => !filtering || (project !== null && belongsToProject(bundle, project)),
  )
  const hidden = (bundles.data?.length ?? 0) - (shown?.length ?? 0)
  const unreadable = shown?.filter((bundle) => !bundle.ok).length ?? 0
  const register = useMutation({
    mutationFn: ({
      path,
      name,
      problem,
    }: {
      path: string
      name?: string
      problem?: string
      problemName?: string
    }) => api.registerBundle(path, name, problem),
    onSuccess: (bundle, { problem, problemName }) => {
      setDialog(null)
      client.invalidateQueries({ queryKey: ['bundles'] })
      client.invalidateQueries({ queryKey: ['progress'] })
      client.invalidateQueries({ queryKey: ['experiments'] })
      // 段をつなぐ画面は開いたときの値で段の既定を決めるので, 前の値を残さない
      client.removeQueries({ queryKey: ['chain'] })
      onProgressChange()
      // ML-Studio で選んだ問題につないだ (つなげなかった理由は problem_note) ことは, 推論パッケージの画面で知らせる
      const note = bundle.problem_note
      navigate(
        `/bundles/${bundle.id}`,
        problem === undefined
          ? undefined
          : {
              state: note
                ? { problemNote: note, registered: true }
                : { problemLinked: problemName ?? problem },
            },
      )
    },
  })
  // ML-Studio で選んだ問題に推論パッケージがまだ無ければ (進捗が none), 学習した実験のうち
  // 最も新しいもの (判定が赤の実験を除く) の推論パッケージを自動で登録し, その画面へ移る.
  // 段に分けた問題では段をつなぐ画面へ移る (段の推論パッケージの画面で推論すると, その段だけの
  // 推論になるため). 既にあるかはサーバーがもう一度確かめるので, 二重に登録しない. 登録できた
  // 問題では, ページの読み込みごとに 1 回だけ試す (外した後と開き直したときに登録し直さない).
  // 登録できなければ, 次に開いたときにまた試す. 失敗したら理由を出して手動の登録に戻す.
  // 登録の後に学習し直した新しい実験があるとき (進捗が stale で戻る段階が学習・評価) も同じく
  // 登録する. このときはページの読み込みごとの記録を使わない (学習し直すたびに登録するため.
  // 外した実験を登録し直さないことはサーバーが記録する)
  const autoRegister = useMutation({
    mutationFn: (problem: string) => api.autoRegister(problem),
    // 一時的なエラーでも, 次に開いたときにまた試す
    onError: (_error, problem) => forgetTry(problem),
    onSuccess: (outcome, problem) => {
      const bundle = outcome.bundle
      // 登録できなければ記録を消す (学習し直して赤でない実験ができた後に, また試すため)
      if (bundle === null) {
        forgetTry(problem)
        return
      }
      if (!outcome.created) {
        // 別の画面が先に登録したときは, 一覧と進捗を読み直すだけにする
        client.invalidateQueries({ queryKey: ['bundles'] })
        client.invalidateQueries({ queryKey: ['progress'] })
        onProgressChange()
        return
      }
      client.invalidateQueries({ queryKey: ['bundles'] })
      client.invalidateQueries({ queryKey: ['progress'] })
      client.invalidateQueries({ queryKey: ['experiments'] })
      // 段をつなぐ画面は開いたときの値で段の既定を決めるので, 前の値を残さない
      client.removeQueries({ queryKey: ['chain'] })
      onProgressChange()
      if (outcome.chained) {
        navigate(`/chains/${problem}`, { state: { autoRegistered: true } })
        return
      }
      const note = bundle.problem_note
      navigate(`/bundles/${bundle.id}`, {
        state: note
          ? { problemNote: note, registered: true, autoRegistered: true }
          : { problemLinked: outcome.problem_name ?? problem, autoRegistered: true },
      })
    },
  })
  const { mutate: tryRegister } = autoRegister
  // 推論パッケージがあって結果の無い none と, 最後に登録したパッケージで推論していない stale
  // (どちらも行き先がパッケージか段をつなぐ画面) は試さない. ユーザーが登録したパッケージが
  // あるのに, 別の実験のパッケージを重ねて登録しないため. 段の学習が残る none と stale (次に
  // することが無い) も試さない. 学習した段だけを登録して段をつなぐ画面へ移っても, 残る段が
  // 無いので推論できないため
  const step = progress.data?.next
  const fresh =
    progressState === 'stale' &&
    progress.data?.back === 'train' &&
    step !== null &&
    step?.path == null
  const unregistered = progressState === 'none' && step !== null && step?.path == null
  useEffect(() => {
    if (project === null) return
    if (fresh || (unregistered && firstTry(project))) tryRegister(project)
  }, [project, unregistered, fresh, tryRegister])
  const skipped = autoRegister.data?.created === false ? autoRegister.data.reason : null
  // 場所で選んだ推論パッケージの元の実験の判定が赤か黄なら, 登録する前に判定を見せる (実験の一覧と
  // 同じ). 緑, 灰, 判定を読めない場合はそのまま登録する (判定は補助の情報のため).
  // 読む間は他のダイアログを開かせず, 結果は最後に選んだ場所の分だけを使う (mutate に渡した
  // 処理は最後の呼び出しの分だけが呼ばれる)
  const [placed, setPlaced] = useState<{ path: string; verdict: RunVerdict } | null>(null)
  const judge = useMutation({ mutationFn: api.placeVerdict })
  const judgePlace = (path: string) =>
    judge.mutate(path, {
      onSuccess: ({ verdict }) => {
        if (verdict.level === 'bad' || verdict.level === 'unclear') {
          setPlaced({ path, verdict })
          setDialog('verdict')
        } else register.mutate({ path })
      },
      onError: () => register.mutate({ path }),
    })
  // 判定を読む間と登録の間は, 登録と作るダイアログを開かない
  const busy = judge.isPending || register.isPending || autoRegister.isPending
  const samples = useMutation({
    mutationFn: api.addSamples,
    onSuccess: (added) => {
      client.invalidateQueries({ queryKey: ['bundles'] })
      client.invalidateQueries({ queryKey: ['progress'] })
      if (added.length > 0) onProgressChange()
    },
  })
  // 全て登録済みで何も足さなかった場合の通知
  const nothingAdded = samples.isSuccess && samples.data.length === 0
  const opened = (bundle: Bundle) => {
    setDialog(null)
    client.invalidateQueries({ queryKey: ['bundles'] })
    client.invalidateQueries({ queryKey: ['progress'] })
    onProgressChange()
    // 作るときに問題をつなげなかった理由は, 推論パッケージの画面で知らせる
    navigate(`/bundles/${bundle.id}`, {
      state: bundle.problem_note ? { problemNote: bundle.problem_note } : null,
    })
  }
  // 次にすること 1 つだけを緑にする. 学習が足りなければ学習・評価の段階へ, 推論パッケージが
  // 1 つも無ければ作る. 一覧に推論パッケージがあれば次は行を選ぶことなので, 緑のボタンは無い.
  // ダイアログを開いている間は, ダイアログの側が緑を持つ
  const next: 'train' | 'create' | null =
    needsTrain && onStageChange !== undefined
      ? 'train'
      : !needsTrain && bundles.data?.length === 0
        ? 'create'
        : null
  const green = (step: 'train' | 'create') =>
    dialog === null && next === step ? 'primary' : 'secondary'
  const actions = (
    <div role="group" aria-label="推論パッケージを足す" className="flex flex-wrap gap-2">
      <Button icon={FlaskConical} disabled={samples.isPending} onClick={() => samples.mutate()}>
        {samples.isPending ? '見本を学習しています…' : '見本の推論パッケージを入れる'}
      </Button>
      <Button
        icon={ListChecks}
        disabled={busy}
        onClick={() => {
          register.reset()
          setDialog('experiments')
        }}
        data-return="experiments"
      >
        実験の一覧から登録
      </Button>
      <Button
        icon={FolderInput}
        disabled={busy}
        onClick={() => setDialog('register')}
        data-return="register"
      >
        場所で登録
      </Button>
      <Button
        icon={PackagePlus}
        disabled={busy}
        onClick={() => setDialog('ready')}
        data-return="ready"
      >
        既製のモデルから作る
      </Button>
      <Button
        variant={green('create')}
        icon={Plus}
        disabled={busy}
        onClick={() => setDialog('create')}
        data-return="create"
      >
        学習の結果から作る
      </Button>
    </div>
  )
  return (
    <>
      <PageHeader title="推論" subtitle="学習したモデルで、新しいデータを推論する。" />
      <div className="flex flex-wrap items-start gap-6">
        <div className="flex min-w-0 flex-[999_1_560px] flex-col gap-4">
          {needsTrain && !chains.isPending && (
            <Card tone="warning">
              <p role="status" className="text-sm">
                {chained ? (
                  progress.data?.summary
                ) : (
                  <>
                    選んだ問題には、推論パッケージも、作った実験もない。推論には学習した結果が要るので、先に
                    {STAGE_NAMES.train}の段階で学習する。
                  </>
                )}
              </p>
              {onStageChange !== undefined && (
                <Button
                  variant={green('train')}
                  className="mt-3"
                  onClick={() => onStageChange('train')}
                >
                  {STAGE_NAMES.train}の段階へ
                </Button>
              )}
            </Card>
          )}
          {autoRegister.isPending ? (
            <Spinner label="学習した実験の推論パッケージを登録しています" />
          ) : (
            busy && <Spinner label="推論パッケージを確認しています" />
          )}
          {autoRegister.error && (
            <Card tone="warning">
              <p className="mb-2 text-sm">
                学習した実験の推論パッケージを、自動で登録できなかった。「実験の一覧から登録」で、実験を選んで登録できる。
              </p>
              <ErrorBox error={autoRegister.error} />
            </Card>
          )}
          {skipped && (
            <p role="status" className="text-sm text-ink-2">
              {skipped}
            </p>
          )}
          {nothingAdded && (
            <p role="status" className="text-sm text-ink-2">
              見本の推論パッケージは既に入っている。
            </p>
          )}
          {samples.error && <ErrorBox error={samples.error} />}
          {register.error && <ErrorBox error={register.error} />}
          <ChainsCard project={project} />
          {bundles.isPending && <Spinner />}
          {bundles.error && <ErrorBox error={bundles.error} live={false} />}
          {bundles.data && (
            <Card title="推論パッケージ" padded={false}>
              {shown && shown.length > 0 && (
                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-6 py-3 text-[15px]">
                  <p>
                    {filtering ? '選んだ問題の' : '登録した'}推論パッケージは {shown.length} 個。
                  </p>
                  {unreadable > 0 ? (
                    <Badge tone="warn">読めないものがある</Badge>
                  ) : (
                    <Badge tone="done">全て読める</Badge>
                  )}
                </div>
              )}
              {bundles.data.length === 0 && (
                <div className="p-4">
                  <EmptyState icon={Package} title="推論パッケージがありません" level={3}>
                    推論パッケージを登録するか、作って足す。試すだけなら「見本の推論パッケージを入れる」を押す。
                  </EmptyState>
                </div>
              )}
              {shown && shown.length === 0 && hidden > 0 && (
                <p role="status" className="p-4 text-sm text-ink-2">
                  選んだ問題の推論パッケージはまだ無い。ほかの問題の分は「全ての推論パッケージを出す」で出る。
                </p>
              )}
              {shown && shown.length > 0 && (
                <div className="overflow-x-auto">
                  <table className="w-full text-sm">
                    <caption className="sr-only">登録した推論パッケージ</caption>
                    <thead className="text-xs text-ink-3">
                      <tr className="border-b border-line">
                        <th scope="col" className="px-4 py-2 text-left font-normal">
                          名前
                        </th>
                        <th scope="col" className="px-4 py-2 text-left font-normal">
                          データとタスク
                        </th>
                        <th scope="col" className="px-4 py-2 text-left font-normal">
                          学習の結果
                        </th>
                      </tr>
                    </thead>
                    <tbody>
                      {shown.map((bundle) => {
                        const run = bundle.description?.run
                        const naming = bundleNaming(bundle.name, {
                          target: bundle.description?.target,
                          task: bundle.description?.task,
                        })
                        // 問題の分からない既定の名前は型の名前だけになるので, 登録した日時を添えて見分ける
                        const plain = naming.form === 'plain'
                        return (
                          <tr key={bundle.id} className="border-b border-line last:border-0">
                            <th scope="row" className="px-4 py-2 text-left font-medium">
                              <Link
                                to={`/bundles/${bundle.id}`}
                                className="text-accent-text hover:underline"
                                title={bundle.name}
                              >
                                {naming.text}
                              </Link>
                              {plain && bundle.added_at && (
                                <span className="ml-2 text-xs font-normal text-ink-3">
                                  {formatTime(bundle.added_at)} に登録
                                </span>
                              )}
                            </th>
                            <td className="px-4 py-2">
                              {bundle.ok ? (
                                bundleSummary(bundle)
                              ) : (
                                <span className="inline-flex flex-wrap items-center gap-2">
                                  <Badge tone="fail">読めない</Badge>
                                  <span className="text-critical-text">
                                    読めません: {bundle.error}
                                  </span>
                                </span>
                              )}
                            </td>
                            <td className="px-4 py-2 text-ink-2" title={run?.monitor ?? undefined}>
                              {run?.monitor && run.best_value != null
                                ? `${monitorLabel(run.monitor)} ${formatNumber(run.best_value)} (エポック ${run.best_epoch ?? '-'})`
                                : '-'}
                            </td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                </div>
              )}
            </Card>
          )}
          {actions}
          <MoreCard>
            <MoreItem summary="推論パッケージの足し方">
              <ul className="flex list-disc flex-col gap-1.5 pl-5 text-[15px] text-ink-2">
                <li>「実験の一覧から登録」は、学習のスクリプトが作った物を実験から選ぶ。</li>
                <li>「場所で登録」は、inference.yaml が入ったフォルダを選ぶ。</li>
                <li>
                  「既製のモデルから作る」は、学習しないライブラリの学習済みのモデルを使う。torchvision
                  の ResNet18 など。
                </li>
                <li>「学習の結果から作る」は、モデルの定義、データセット、実験から作る。</li>
                <li>
                  「見本の推論パッケージを入れる」は、小さな見本のデータで学習した物を入れる。表の分類、表の回帰、時系列の先の予測、文の分類の
                  4 つ。
                </li>
              </ul>
            </MoreItem>
          </MoreCard>
        </div>
        <div className="flex-[1_1_260px]">
          <aside aria-label="この画面の補足" className="flex flex-col gap-5 text-sm">
            <div className="flex flex-col gap-1.5">
              <h2 className="text-[15px] font-bold">推論パッケージとは</h2>
              <p className="text-ink-2">
                学習したモデル、前処理、重みをまとめたもの。選んで、新しいデータを推論する。
              </p>
            </div>
            {project !== null && bundles.data && bundles.data.length > 0 && (
              <div className="flex flex-col gap-1.5">
                <h2 className="text-[15px] font-bold">表示する物</h2>
                <label className="flex items-start gap-2 text-ink-2">
                  <input
                    type="checkbox"
                    className="mt-1"
                    checked={!filtering}
                    onChange={(event) => setShowAll(event.target.checked)}
                  />
                  全ての推論パッケージを出す (出さなければ、選んだ問題 {project}{' '}
                  の推論パッケージだけ)
                </label>
                {shown && shown.length > 0 && hidden > 0 && (
                  <p className="text-ink-3">
                    選んだ問題のものでない推論パッケージが {hidden.toLocaleString()}{' '}
                    件ある。全て出せば、ほかの問題の推論パッケージも出る。
                  </p>
                )}
              </div>
            )}
          </aside>
        </div>
      </div>
      {dialog === 'register' && (
        <PathPicker
          title="推論パッケージを場所で登録"
          description="inference.yaml が入ったフォルダ (箱のアイコン) を選ぶ。コピーせずに、場所だけを保存する。"
          pickFiles={false}
          onClose={() => setDialog(null)}
          onPick={(path) => {
            setDialog(null)
            register.reset()
            judgePlace(path)
          }}
        />
      )}
      {dialog === 'verdict' && placed && (
        <Dialog title="推論パッケージを場所で登録" onClose={() => setDialog(null)}>
          <p className="break-all font-mono text-xs text-ink-3">{placed.path}</p>
          <p id="place-verdict" className="mb-4">
            <VerdictNote verdict={placed.verdict} />
          </p>
          <div className="flex justify-end gap-2">
            <Button variant="ghost" onClick={() => setDialog('register')}>
              選び直す
            </Button>
            {placed.verdict.level === 'bad' ? (
              <Button
                variant="ghost"
                aria-describedby="place-verdict"
                onClick={() => {
                  setDialog(null)
                  register.mutate({ path: placed.path })
                }}
              >
                承知の上で登録する
              </Button>
            ) : (
              <Button
                variant="primary"
                icon={FolderInput}
                aria-describedby="place-verdict"
                onClick={() => {
                  setDialog(null)
                  register.mutate({ path: placed.path })
                }}
              >
                登録
              </Button>
            )}
          </div>
        </Dialog>
      )}
      {dialog === 'experiments' && (
        <ExperimentsDialog
          pending={register.isPending}
          error={register.error}
          onClose={() => setDialog(null)}
          onRegister={(path, name, problem, problemName) =>
            register.mutate({ path, name, problem, problemName })
          }
        />
      )}
      {dialog === 'ready' && (
        <ReadyBundleDialog onClose={() => setDialog(null)} onCreated={opened} />
      )}
      {dialog === 'create' && (
        <CreateBundleDialog onClose={() => setDialog(null)} onCreated={opened} />
      )}
    </>
  )
}
