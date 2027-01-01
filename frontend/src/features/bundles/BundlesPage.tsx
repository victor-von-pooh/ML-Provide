import { bundleNaming, monitorLabel } from '../../lib/headings'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import {
  ChevronDown,
  ChevronUp,
  FlaskConical,
  FolderInput,
  ListChecks,
  Package,
  Plus,
} from 'lucide-react'
import { useEffect, useId, useRef, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router'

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
import { belongsToProject, showAllLabel } from '../../lib/bundleScope'
import { composedStep } from '../../lib/composed'
import { formatNumber, formatTime } from '../../lib/format'
import { formName, isTaskKind, kindName, roleName, taskName } from '../../lib/labels'
import { isColumnOutput } from '../../lib/outputs'
import { classesText } from '../../lib/ready'
import { STAGE_NAMES, useStage } from '../../lib/stage'
import { ChainsCard } from '../chains/ChainsCard'
import { AnswerCards, AnswersView } from './AnswersView'
import { ComposedGuide } from './ComposedGuide'
import { CreateBundleDialog } from './CreateBundleDialog'
import { ExperimentsDialog } from './ExperimentsDialog'
import { VerdictNote } from './VerdictNote'

/** 進捗の次にすることが, 実験の一覧のダイアログを開く行き先 (/?add=experiments) を指すときの値 */
const ADD_EXPERIMENTS_PATH = '/?add=experiments'

/** 推論パッケージの行の, 種類とタスクとクラス */
function bundleSummary(bundle: Bundle): string {
  const description = bundle.description
  if (!description) return ''
  const kind = kindName(description.kind)
  // 時系列の予測は種類 (時系列) と重なるので, 種類の後は「予測」だけ
  const task = description.task === 'forecasting' ? '予測' : taskName(description.task)
  // 列の出力でない推論パッケージは, 出力の形と役割
  if (!isColumnOutput(description)) {
    const form = description.output?.form ?? ''
    const role = description.role ?? 'predict'
    const roleLabel = roleName(role)
    // 学習済みの埋め込みの群分けは学習済みのモデルの出どころも添える
    const library = description.ready ? ` (${description.ready.library})` : ''
    // タスクと同じ名前の種類 (異常の検知, 効果を見積もるなど) は, タスクの名前だけで何をするかが分かる
    if (isTaskKind(description.kind)) return `${kind}${library}`
    return `${kind}${library}から${formName(form)} (${roleLabel})`
  }
  // 学習済みのモデルは種類が多い (ImageNet は 1000) ので数と先頭だけ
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
  const [dialog, setDialog] = useState<'register' | 'experiments' | 'create' | 'verdict' | null>(
    null,
  )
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
  // 求めた値そのものが答えの問題では, 推論パッケージの画面の代わりに答えの表を出す. 求めた値から
  // 新しい入力での値も計算する問題では, 推論パッケージの一覧の下に答えの表を並べる
  const answers = useQuery({
    queryKey: ['answers', project],
    queryFn: () => api.answers(project ?? ''),
    enabled: project !== null,
  })
  const solved = project !== null && answers.data?.solved === true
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
  const listId = useId()
  // 式で組み立てた課題の推論パッケージは, 学習のコードが学習の終わりに作り, 画面からは作れない.
  // 「学習の結果から作る」を出さず, その問題の分が 1 つも無ければ, 無い理由と次にすることを出す
  const composed = project !== null && (answers.data?.uses ?? null) !== null
  const missing =
    composed &&
    bundles.data !== undefined &&
    !bundles.data.some((bundle) => belongsToProject(bundle, project))
  const packed = bundles.data !== undefined && !missing
  // 実験の一覧のダイアログ (同じ API) とは形が違うので, 別の鍵で持つ
  const made = useQuery({
    queryKey: ['experiments', project, 'rows'],
    queryFn: () => api.experiments(project),
    enabled: missing,
  })
  const composedNext =
    missing && answers.data && !made.isPending && !progress.isPending
      ? composedStep(answers.data, made.data?.experiments ?? [], progress.data)
      : null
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
      // ML-Studio で選んだ問題につないだ (つなげなかった理由は problem_note) ことは, 推論パッケージの画面で通知する
      const note = bundle.problem_note
      navigate(
        `/bundles/${bundle.id}`,
        problem === undefined
          ? undefined
          : {
              state: note
                ? { problemNote: note, registered: true }
                : { problemLinked: true, problemName: problemName ?? null },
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
      // 答えの表も並ぶ画面では, 表を見られるように移らない (登録した推論パッケージは一覧に出る)
      if (solved) return
      if (outcome.chained) {
        navigate(`/chains/${problem}`, { state: { autoRegistered: true } })
        return
      }
      const note = bundle.problem_note
      navigate(`/bundles/${bundle.id}`, {
        state: note
          ? { problemNote: note, registered: true, autoRegistered: true }
          : {
              problemLinked: true,
              problemName: outcome.problem_name ?? null,
              autoRegistered: true,
            },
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
  // 答えの表だけを出す問題では, 推論パッケージを自動で登録しない
  const packaged = !answers.isPending && (!answers.data?.solved || answers.data.bundled)
  useEffect(() => {
    if (project === null || !packaged) return
    if (fresh || (unregistered && firstTry(project))) tryRegister(project)
  }, [project, packaged, unregistered, fresh, tryRegister])
  // 進捗の次にすることが実験の一覧のダイアログ (一覧の add=experiments) を指すとき (赤の実験しか
  // 無いときなど) は, 自動の登録を呼ばない. 代わりに次にすることの理由を一覧の上に出す (赤の
  // 実験しか無いことを知らずに登録へ進まないため)
  const pointed =
    progressState === 'none' && step?.path === ADD_EXPERIMENTS_PATH ? step.detail : null
  const skipped =
    (autoRegister.data?.created === false ? autoRegister.data.reason : null) ?? pointed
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
  // 「推論パッケージを足す」のボタン (見本を入れた後に focus を移す先)
  const addToggle = useRef<HTMLButtonElement>(null)
  const samples = useMutation({
    mutationFn: api.addSamples,
    onSuccess: async (added) => {
      client.invalidateQueries({ queryKey: ['progress'] })
      if (added.length > 0) onProgressChange()
      await client.invalidateQueries({ queryKey: ['bundles'] })
      // 空の一覧から入れると足し方が閉じ, 押したボタンが消えるので, 「推論パッケージを足す」へ
      // focus を移す (body に落とさないため)
      if (added.length > 0) addToggle.current?.focus()
    },
  })
  // 全て登録済みで何も足さなかった場合の通知
  const nothingAdded = samples.isSuccess && samples.data.length === 0
  const opened = (bundle: Bundle) => {
    setDialog(null)
    client.invalidateQueries({ queryKey: ['bundles'] })
    client.invalidateQueries({ queryKey: ['progress'] })
    onProgressChange()
    // 作るときに問題をつなげなかった理由は, 推論パッケージの画面で通知する
    navigate(`/bundles/${bundle.id}`, {
      state: bundle.problem_note ? { problemNote: bundle.problem_note } : null,
    })
  }
  // 次にすること 1 つだけを緑にする. 学習が足りなければ学習・評価の段階へ, 一覧に出す推論
  // パッケージ (問題を選んでいれば, その問題の分) が 1 つも無ければ作る. 一覧に推論パッケージが
  // あれば次は行を選ぶことなので, 緑のボタンは無い. ダイアログを開いている間は, ダイアログの
  // 側が緑を持つ
  // 式で組み立てた課題では, 案内のボタンが次にすることになる
  const next: 'train' | 'create' | null = composed
    ? null
    : needsTrain && onStageChange !== undefined
      ? 'train'
      : !needsTrain && shown?.length === 0
        ? 'create'
        : null
  const green = (step: 'train' | 'create') =>
    dialog === null && next === step ? 'primary' : 'secondary'
  // 足し方の一覧は「推論パッケージを足す」で開く. 一覧に出す推論パッケージがあれば次は行を
  // 選ぶことなので閉じておき, 1 つも無ければ足し方を選ぶことが次なので開いておく. 数えるのは
  // 緑と同じく絞った後の数 (選んだ問題の推論パッケージが無ければ開く). ユーザーが開け閉め
  // していなければ, 数が 0 から増えたときに閉じる
  const [addOpen, setAddOpen] = useState<boolean | null>(null)
  const adding = addOpen ?? (shown?.length === 0 && !composed)
  // URL の add=experiments で, 足し方を開いて実験の一覧のダイアログを開く (進捗の次にすることと,
  // 段をつなぐ画面のリンクの行き先). 開くのは描く間に決め, 開いた後に add を外す (読み直したときに
  // また開かないため). 登録の途中は, 済むまで開かずに待つ
  const [params, setParams] = useSearchParams()
  const addExperiments = params.get('add') === 'experiments'
  if (addExperiments && !busy && dialog !== 'experiments') {
    setAddOpen(true)
    setDialog('experiments')
  }
  const { reset: resetRegister } = register
  useEffect(() => {
    if (!addExperiments || dialog !== 'experiments') return
    // 前の登録のエラーを残さない (足し方のボタンで開いたときと同じ)
    resetRegister()
    setParams(
      (before) => {
        const after = new URLSearchParams(before)
        after.delete('add')
        return after
      },
      { replace: true },
    )
  }, [addExperiments, dialog, resetRegister, setParams])
  const addId = useId()
  // 足し方ごとのボタンと 1 行の説明 (よく使う順)
  const allWays: {
    key: string
    label: string
    note: string
    icon: typeof Plus
    onClick: () => void
    disabled: boolean
    green?: boolean
  }[] = [
    {
      key: 'experiments',
      label: '実験の一覧から登録',
      note: '学習した実験の中にある推論パッケージを、一覧から選んで登録する。',
      icon: ListChecks,
      disabled: busy,
      onClick: () => {
        register.reset()
        setDialog('experiments')
      },
    },
    {
      key: 'register',
      label: '場所で登録',
      note: 'inference.yaml が入ったフォルダを選んで登録する。',
      icon: FolderInput,
      disabled: busy,
      onClick: () => setDialog('register'),
    },
    {
      key: 'create',
      label: '学習の結果から作る',
      note: 'モデルの定義、データセット、学習した実験を選んで作る。',
      icon: Plus,
      disabled: busy,
      onClick: () => setDialog('create'),
      green: true,
    },
    {
      key: 'samples',
      label: samples.isPending ? '見本を学習しています…' : '見本の推論パッケージを入れる',
      note: '小さな見本のデータでその場で学習した推論パッケージを入れる。試すだけならこれを使う。',
      icon: FlaskConical,
      disabled: samples.isPending,
      onClick: () => samples.mutate(),
    },
  ]
  const ways = allWays.filter((way) => !(composed && way.key === 'create'))
  const actions = (
    <div className="flex flex-col gap-3">
      <div>
        <Button
          ref={addToggle}
          icon={adding ? ChevronUp : ChevronDown}
          aria-expanded={adding}
          aria-controls={adding ? addId : undefined}
          onClick={() => setAddOpen(!adding)}
        >
          推論パッケージを足す
        </Button>
      </div>
      {adding && (
        <ul id={addId} aria-label="推論パッケージの足し方" className="flex flex-col gap-3">
          {ways.map((way) => (
            <li
              key={way.key}
              className="flex flex-col items-start gap-1 sm:flex-row sm:items-center sm:gap-3"
            >
              <Button
                variant={way.green ? green('create') : 'secondary'}
                icon={way.icon}
                disabled={way.disabled}
                onClick={way.onClick}
                aria-describedby={`${addId}-${way.key}`}
                data-return={way.key === 'samples' ? undefined : way.key}
                className="shrink-0"
              >
                {way.label}
              </Button>
              <p id={`${addId}-${way.key}`} className="text-sm text-ink-2">
                {way.note}
              </p>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
  if (solved && !answers.data?.bundled) {
    return <AnswersView project={project} runs={answers.data?.runs ?? []} />
  }
  return (
    <>
      <PageHeader
        title="推論"
        subtitle={
          solved
            ? '推論パッケージで、新しい入力での値を計算する。学習で求めた値は、下の「答え」にある。'
            : '学習したモデルで、新しいデータを推論する。'
        }
      />
      <div className="flex flex-wrap items-start gap-6">
        <div className="flex min-w-0 flex-[999_1_560px] flex-col gap-4">
          {composedNext !== null && !autoRegister.isPending && (
            <ComposedGuide
              step={composedNext}
              primary={dialog === null}
              disabled={busy}
              onRegister={() => {
                register.reset()
                setDialog('experiments')
              }}
              onStageChange={onStageChange}
            />
          )}
          {needsTrain && !composed && !chains.isPending && (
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
                学習した実験の推論パッケージを、自動で登録できなかった。「推論パッケージを足す」→「実験の一覧から登録」で、実験を選んで登録できる。
              </p>
              <ErrorBox error={autoRegister.error} />
            </Card>
          )}
          {skipped && (
            <p role="status" className="text-sm text-ink-2">
              {skipped}
            </p>
          )}
          {samples.isSuccess && samples.data.length > 0 && (
            <p role="status" className="text-sm text-ink-2">
              見本の推論パッケージを {samples.data.length} 個入れた。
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
                    {composed
                      ? 'この課題の推論パッケージは、学習が作った後に登録すると、ここに並ぶ。'
                      : '推論パッケージを登録するか、作って足す。試すだけなら「見本の推論パッケージを入れる」を押す。'}
                  </EmptyState>
                </div>
              )}
              {shown && shown.length === 0 && hidden > 0 && (
                <p role="status" className="p-4 text-sm text-ink-2">
                  選んだ問題の推論パッケージはまだ無い。ほかの問題の分は「全ての推論パッケージを出す」で出る。
                </p>
              )}
              {shown && shown.length > 0 && (
                <ul aria-label="登録した推論パッケージ">
                  {shown.map((bundle, index) => {
                    const run = bundle.description?.run
                    const naming = bundleNaming(bundle.name, {
                      target: bundle.description?.target,
                      task: bundle.description?.task,
                    })
                    const lineId = `${listId}-${index}`
                    // 2 行目は「種類 ・ 学習の結果 ・ 登録の時刻」. 無い物は飛ばす
                    const details = [
                      bundle.ok ? bundleSummary(bundle) : '',
                      run?.monitor && run.best_value != null
                        ? `${monitorLabel(run.monitor)} ${formatNumber(run.best_value)} (エポック ${run.best_epoch ?? '-'})`
                        : '',
                      bundle.added_at ? `${formatTime(bundle.added_at)} に登録` : '',
                    ].filter((part) => part !== '')
                    return (
                      <li key={bundle.id} className="border-b border-line last:border-0">
                        {/* 行の全体を 1 つのリンクにする (中に別のボタンやリンクを入れない).
                            名前は 1 行目だけにし, 2 行目は説明として読ませる */}
                        <Link
                          to={`/bundles/${bundle.id}`}
                          title={bundle.name}
                          aria-labelledby={`${lineId}-name`}
                          aria-describedby={`${lineId}-detail`}
                          className="flex flex-col gap-0.5 px-6 py-3 hover:bg-surface-2 focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-accent"
                        >
                          <span
                            id={`${lineId}-name`}
                            className="break-words font-medium text-accent-text"
                          >
                            {naming.text}
                          </span>
                          <span
                            id={`${lineId}-detail`}
                            className="flex flex-wrap items-center gap-x-2 text-sm text-ink-2"
                          >
                            {!bundle.ok && (
                              <>
                                <Badge tone="fail">読めない</Badge>
                                <span className="text-critical-text">
                                  読めません: {bundle.error}
                                </span>
                              </>
                            )}
                            {details.join(' ・ ')}
                          </span>
                        </Link>
                      </li>
                    )
                  })}
                </ul>
              )}
            </Card>
          )}
          {/* 足し方を開いておくかは一覧の数で決めるので, 一覧を読んでから出す. 問題を選んでいれば,
              作る欄を出すかが決まるまで待つ */}
          {(bundles.data !== undefined || bundles.error) &&
            !(project !== null && answers.isPending) &&
            actions}
          {/* 推論パッケージが無ければ, 次にすることは上の案内が伝える. 学習の結果も無いときは, 同じ
              ことを 2 回伝えないように, 案内だけにする */}
          {solved && ((answers.data?.runs.length ?? 0) > 0 || packed) && (
            <AnswerCards
              project={project}
              runs={answers.data?.runs ?? []}
              primary={packed && dialog === null}
            />
          )}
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
                  {showAllLabel(progress.data?.problem_name)}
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
      {dialog === 'create' && (
        <CreateBundleDialog onClose={() => setDialog(null)} onCreated={opened} />
      )}
    </>
  )
}
