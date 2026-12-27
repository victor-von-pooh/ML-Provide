import { useIsMutating, useMutation, useQuery } from '@tanstack/react-query'
import { useRef, useState, type RefObject } from 'react'

import { useApi } from '../../api/client'
import type { Bundle, DatasetDescription } from '../../api/types'
import { PathField } from '../../components/PathPicker'
import { Button, Dialog, ErrorBox } from '../../components/common'
import { describedBy } from '../../components/common-utils'
import { FieldProblems } from '../../components/ui'
import { ARRAY_FORM } from '../../lib/arrays'
import {
  ARRAY_FORMS,
  buildArrayScale,
  buildInputs,
  buildOutputOptions,
  buildProcedure,
  EMPTY_OUTPUT,
  EMPTY_PROCEDURE,
  MAX_PROCEDURE_STEPS,
  newInputRow,
  planArrayUnit,
  type ArrayUnit,
  type InputRow,
  type OutputForm,
  type ProcedureForm,
} from '../../lib/bundleForm'
import { stepsText } from '../../lib/outputs'
import { chosenProblem } from '../../lib/bundleScope'
import { formatTime } from '../../lib/format'
import { entryName, formName, originName, roleName, targetKindName } from '../../lib/labels'
import { problemIds } from '../../lib/problems'
import { readDraft, useDraftWriter } from '../../lib/draft'
import { STAGE_NAMES, useStage } from '../../lib/stage'
import { useDebounced } from '../../lib/useDebounced'
import {
  ArrayUnitFields,
  AutoDetails,
  InputFields,
  OutputFields,
  ProcedureFields,
} from './CreateBundleFields'
import { VerdictNote } from './VerdictNote'

const field = 'h-8 rounded-lg border border-line bg-surface px-2 text-sm'

/** 畳んだ欄の名前 (役割と出力の形の欄は, 雑音だけかで名前が変わる) */
const SECTION_PROCEDURE = '繰り返しの手順'
const SECTION_INPUTS = 'モデルの入力ごとの出どころ'

/** 空でなく, 0 以上の整数でない欄か */
function notCount(value: string, positive = false): boolean {
  if (!value.trim()) return false
  const number = Number(value)
  return !Number.isInteger(number) || number < (positive ? 1 : 0)
}

/** ファイルの組のデータセットのバージョン (バージョン 3 はバージョン 2 に項目ごとの中身の手順を足したバージョン) */
const ITEMS_VERSIONS = [2, 3]

/** ファイルの組のデータセットの要約 (役割, 正解, 項目, 中身の手順, 分割, 領域の値の名前) */
function ItemsSummary({ described }: { described: DatasetDescription }) {
  const target = described.target
  const origin = target?.origin?.type
  const splits = Object.entries(described.splits ?? {})
  const classes = described.classes ?? []
  const stepped = (described.entries ?? []).filter((entry) => (entry.steps ?? []).length > 0)
  return (
    <div
      role="note"
      aria-label={`バージョン ${described.format_version} のデータセット`}
      className="rounded-lg border border-line p-2 text-xs text-ink-2"
    >
      <p>
        バージョン {described.format_version} のデータセット (ファイルの組):{' '}
        {described.role ? roleName(described.role) : described.role}、正解{' '}
        {target?.kind ? targetKindName(target.kind) : target?.kind}
        {origin && ` (出どころ: ${originName(origin)})`}
      </p>
      <p>
        項目:{' '}
        {(described.entries ?? [])
          .map(
            (entry) =>
              `${entry.name} (${entryName(entry.kind)}, ${
                entry.role === 'input' ? '入力' : entry.role === 'target' ? '正解' : entry.role
              })`,
          )
          .join(', ')}
      </p>
      {stepped.map((entry) => (
        <p key={entry.name}>
          1 件ごとの前処理 ({entry.name}): {stepsText(entry.steps ?? [])}
        </p>
      ))}
      {splits.length > 0 && (
        <p>件数: {splits.map(([name, count]) => `${name} ${count ?? '-'}`).join(', ')}</p>
      )}
      {classes.length > 0 && (
        <p>
          領域の値の名前:{' '}
          {classes.map((item) => `${item.value}: ${item.name ?? '名前なし'}`).join(', ')}
        </p>
      )}
    </div>
  )
}

/** 欄の書きかけの下書きの種類 */
const DRAFT_KIND = 'create-bundle'

/** 下書きに残す欄の中身 (入力の行の目印は戻すときに付け直す) */
interface CreateDraft {
  name: string
  spec: string
  noData: boolean
  dataset: string
  weights: string
  inputRows: Omit<InputRow, 'id'>[]
  output: string
  center: string
  scale: string
  trainScale: boolean
  /** 選んだ, 数値の配列の予測の値の単位 (ArrayUnit. 空は学習の記録から決めたもの) と, 書いた値の並び */
  arrayUnit: string
  arrayCenters: string
  arrayScales: string
  copyWeights: boolean
  role: string
  form: string
  outputFields: OutputForm
  procedureForm: ProcedureForm
  itemInput: string
  points: string
  targetPoints: string
  seed: string
}

/** 空の欄 (書きかけが無い形) */
const EMPTY_DRAFT: CreateDraft = {
  name: '',
  spec: '',
  noData: false,
  dataset: '',
  weights: '',
  inputRows: [],
  output: '',
  center: '',
  scale: '',
  trainScale: false,
  arrayUnit: '',
  arrayCenters: '',
  arrayScales: '',
  copyWeights: true,
  role: '',
  form: '',
  outputFields: EMPTY_OUTPUT,
  procedureForm: EMPTY_PROCEDURE,
  itemInput: '',
  points: '',
  targetPoints: '',
  seed: '',
}

/** 下書きの単位の決め方 (空と知らない値は, まだ選んでいない null) */
function readUnit(value: string): ArrayUnit | null {
  const units: readonly ArrayUnit[] = ['record', 'train', 'given', 'none']
  return units.find((unit) => unit === value) ?? null
}

/** 値が文字だけの辞書か */
function isTextRecord(value: unknown): value is Record<string, string> {
  return (
    !!value &&
    typeof value === 'object' &&
    !Array.isArray(value) &&
    Object.values(value).every((item) => typeof item === 'string')
  )
}

/** 読んだ下書きを欄の中身にする (形の合わない欄は空の値. 辞書でなければ戻さない) */
function restoreDraft(stored: unknown): CreateDraft | null {
  if (!stored || typeof stored !== 'object' || Array.isArray(stored)) return null
  const value = stored as Record<string, unknown>
  const draft: Record<string, unknown> = { ...EMPTY_DRAFT }
  for (const [key, empty] of Object.entries(EMPTY_DRAFT)) {
    const item = value[key]
    if (typeof empty === 'string' || typeof empty === 'boolean') {
      if (typeof item === typeof empty) draft[key] = item
    }
  }
  // 入力の行は, 出どころを持つものだけ (auto は雑音だけの推論パッケージが足した行の目印)
  if (Array.isArray(value.inputRows)) {
    draft.inputRows = value.inputRows.flatMap((row: unknown) => {
      if (!row || typeof row !== 'object') return []
      const item = row as Record<string, unknown>
      if (typeof item.source !== 'string') return []
      return [
        {
          name: typeof item.name === 'string' ? item.name : '',
          source: item.source,
          prepend: typeof item.prepend === 'string' ? item.prepend : '',
          ...(item.auto === true ? { auto: true } : {}),
        },
      ]
    })
  }
  const fields = value.outputFields
  if (isTextRecord(fields)) draft.outputFields = { ...EMPTY_OUTPUT, ...fields }
  const procedure = value.procedureForm
  if (procedure && typeof procedure === 'object' && !Array.isArray(procedure)) {
    const item = procedure as Record<string, unknown>
    draft.procedureForm = {
      name: typeof item.name === 'string' ? item.name : '',
      steps: typeof item.steps === 'string' ? item.steps : '',
      seed: typeof item.seed === 'string' ? item.seed : '',
      options: isTextRecord(item.options) ? item.options : {},
      extra: typeof item.extra === 'string' ? item.extra : '',
    }
  }
  return draft as unknown as CreateDraft
}

/** 推論パッケージを作る要求の目印 (作っている途中かをダイアログが知るため) */
const CREATE_KEY = ['create-bundle']

/**
 * 学習の結果 (モデルの定義, データセット, 実験) から推論パッケージを作る
 *
 * 欄の書きかけは下書きに残し, 次に開いたときに戻す (ML-Studio の画面の中で段階を移ると部品が外され,
 * 書きかけを確かめずに捨てるため)
 */
export function CreateBundleDialog({
  onClose,
  onCreated,
}: {
  onClose: () => void
  onCreated: (bundle: Bundle) => void
}) {
  // 開いたときの下書き (捨てたら空の欄で作り直す)
  const [restored, setRestored] = useState(() => readDraft(DRAFT_KIND, restoreDraft))
  const [round, setRound] = useState(0)
  // 作っている途中は閉じない (確認の結果を見せるため)
  const busy = useIsMutating({ mutationKey: CREATE_KEY }) > 0
  // 開いたら名前の欄に focus を置く (最初に打つ欄のため)
  const nameInput = useRef<HTMLInputElement>(null)
  return (
    <Dialog
      title="学習の結果から推論パッケージを作る"
      onClose={onClose}
      busy={busy}
      initialFocus={nameInput}
    >
      <CreateBundleForm
        key={round}
        nameInput={nameInput}
        initial={restored?.value ?? EMPTY_DRAFT}
        restoredAt={restored?.time ?? null}
        onDiscard={() => {
          setRestored(null)
          setRound((value) => value + 1)
        }}
        onCreated={onCreated}
      />
    </Dialog>
  )
}

/** 推論パッケージを作る欄 (initial は戻した下書きか空の欄) */
function CreateBundleForm({
  initial,
  nameInput,
  restoredAt,
  onDiscard,
  onCreated,
}: {
  initial: CreateDraft
  /** 名前の欄 (ダイアログの最初の focus) */
  nameInput: RefObject<HTMLInputElement | null>
  restoredAt: string | null
  onDiscard: () => void
  onCreated: (bundle: Bundle) => void
}) {
  const api = useApi()
  const [name, setName] = useState(initial.name)
  const [spec, setSpec] = useState(initial.spec)
  // データセットを使わない雑音だけの推論パッケージ (拡散やフローの生成のモデル)
  const [noData, setNoData] = useState(initial.noData)
  const [dataset, setDataset] = useState(initial.dataset)
  const [weights, setWeights] = useState(initial.weights)
  const [inputRows, setInputRows] = useState<InputRow[]>(() =>
    initial.inputRows.map((row) => ({ ...newInputRow(row.source, row.auto), ...row })),
  )
  const [output, setOutput] = useState(initial.output)
  const [center, setCenter] = useState(initial.center)
  const [scale, setScale] = useState(initial.scale)
  const [trainScale, setTrainScale] = useState(initial.trainScale)
  const [arrayUnit, setArrayUnit] = useState<ArrayUnit | null>(() => readUnit(initial.arrayUnit))
  const [arrayCenters, setArrayCenters] = useState(initial.arrayCenters)
  const [arrayScales, setArrayScales] = useState(initial.arrayScales)
  const [copyWeights, setCopyWeights] = useState(initial.copyWeights)
  // 役割と出力の形 (空はタスクから. 正解の無いデータセットと雑音だけの推論パッケージは出力の形が要る)
  const [role, setRole] = useState(initial.role)
  const [form, setForm] = useState(initial.form)
  const [outputFields, setOutputFields] = useState<OutputForm>(initial.outputFields)
  // 繰り返しの手順 (登録簿から選ぶ)
  const [procedureForm, setProcedureForm] = useState<ProcedureForm>(initial.procedureForm)
  const info = useQuery({ queryKey: ['info'], queryFn: api.info, staleTime: Infinity })
  const procedures = info.data?.procedures ?? []
  const procedureEntry = procedures.find((entry) => entry.name === procedureForm.name)
  // ファイルの組のデータセットは, 選んだときに項目を読み, 1 件の扱いの欄を出す
  const datasetPath = useDebounced(noData ? '' : dataset.trim())
  const described = useQuery({
    queryKey: ['dataset', datasetPath],
    queryFn: () => api.describeDataset(datasetPath),
    enabled: !!datasetPath,
    retry: false,
  })
  const itemsData =
    !noData && described.data && ITEMS_VERSIONS.includes(described.data.format_version)
      ? described.data
      : null
  // 正解が数値の配列のデータセットは, 出力の形を数値の配列にし, 予測の値の単位を選ぶ
  const arrayTarget = (!noData && described.data?.array_target) || null
  const arrayForm = arrayTarget !== null && (!form || form === ARRAY_FORM)
  // 説明で止めたデータセット (読めない, 推論パッケージを作れないバージョン) は作れない
  const describeFailed = !noData && !!described.error && datasetPath === dataset.trim()
  // 説明を読んでいる間と, 欄が読んだ場所と違う間 (打ってから待つ間) は作れない
  // (前のデータセットの説明で欄を決めて送らないため)
  const describing =
    !noData && !!dataset.trim() && (datasetPath !== dataset.trim() || described.isFetching)
  // 選んだ実験 (か重み) の元の実験の判定. 赤は「承知の上で作る」にし, 黄は注意を添える
  // (実験の一覧と同じ). 読んでいる間と欄が読んだ場所と違う間は作れない (打ってすぐ押して,
  // 判定を見ずに作らないため). 判定を読めなければ止めない (判定は補助の情報のため)
  const weightsPath = useDebounced(weights.trim())
  const judged = useQuery({
    queryKey: ['place-verdict', weightsPath],
    queryFn: () => api.placeVerdict(weightsPath),
    enabled: !!weightsPath,
    retry: false,
  })
  const judging = !!weights.trim() && (weightsPath !== weights.trim() || judged.isFetching)
  const verdict = judging ? null : (judged.data?.verdict ?? null)
  const held = verdict?.level === 'bad'
  const itemInputs = (itemsData?.entries ?? []).filter((entry) => entry.role === 'input')
  const [itemInput, setItemInput] = useState(initial.itemInput)
  const chosenInput = itemInputs.find((entry) => entry.name === itemInput) ?? itemInputs[0]
  const needsPoints = !!chosenInput?.points
  const [points, setPoints] = useState(initial.points)
  const [targetPoints, setTargetPoints] = useState(initial.targetPoints)
  const [seed, setSeed] = useState(initial.seed)
  // 列のデータセットと雑音だけの推論パッケージの欄 (ファイルの組のデータセットは 1 件の扱いの欄だけ)
  const built = buildInputs(inputRows, noData, !!procedureForm.name)
  const maxSteps = info.data?.max_procedure_steps ?? MAX_PROCEDURE_STEPS
  const builtProcedure = buildProcedure(procedureForm, procedureEntry, maxSteps)
  const builtOutput = buildOutputOptions(form, outputFields, procedureEntry?.start === 'noise')
  // 予測の値の単位は, 選んだ重みの学習の記録から初めの選び方を決める (重みを選ぶ前と, 記録を初めて
  // 読んでいる間は決めない. 記録を読めなければ, 分からないものとして選んでもらう)
  const channels = arrayTarget?.channels ?? []
  const learned = judged.data?.array_scale ?? null
  const unitReading = !!weights.trim() && (weightsPath !== weights.trim() || judged.isPending)
  const unitPlan =
    weights.trim() && !unitReading ? planArrayUnit(learned, channels, arrayUnit) : null
  const builtUnit = unitPlan
    ? buildArrayScale(unitPlan.unit, arrayCenters, arrayScales, channels, learned)
    : { scale: null, problems: [] }
  const chooseWeights = (value: string) => {
    setWeights(value)
    // 前の重みのために選んだ単位を, 違うモデルに当てない
    setArrayUnit(null)
  }
  const chooseNoData = (checked: boolean) => {
    setNoData(checked)
    if (checked) {
      // 雑音だけの推論パッケージは手順の中身と時刻を渡すことが多いので, 2 つの入力の行を用意する
      if (inputRows.length === 0)
        setInputRows([newInputRow('state', true), newInputRow('time', true)])
      // 候補から外れる手順と出力の形は空にする (欄の表示と送る値を食い違わせない).
      // 入力の出どころは, 書いた名前を消さないように問題として通知する
      if (procedureEntry && procedureEntry.start !== 'noise') setProcedureForm(EMPTY_PROCEDURE)
      if (form && !ARRAY_FORMS.includes(form)) setForm('')
    } else {
      // 列のデータセットに戻すと畳む欄なので, 雑音だけの推論パッケージのために選んだ値を残さない
      setInputRows(inputRows.filter((row) => !row.auto))
      setProcedureForm(EMPTY_PROCEDURE)
      setRole('')
      setForm('')
      setOutputFields(EMPTY_OUTPUT)
    }
  }
  // ML-Studio で選んだ問題を, 作る推論パッケージにつなぐ既定にする. 外したのはそのときの問題だけで,
  // ML-Studio で選び直すとまたつなぐ (一覧の絞りと同じ)
  // 推論に渡せない問題と保存場所に無い問題は, 欄を出さずに理由を添える
  const { project } = useStage()
  const [unlinked, setUnlinked] = useState(false)
  const [unlinkedFor, setUnlinkedFor] = useState(project)
  if (unlinkedFor !== project) {
    // ML-Studio で問題を替えたら外した状態を消す (A → B → A で外したままにしない)
    setUnlinkedFor(project)
    setUnlinked(false)
  }
  const projectProblem = useQuery({
    queryKey: ['project-problem', project],
    queryFn: () => api.projectProblem(project ?? ''),
    enabled: project !== null,
  })
  // 選んだ問題の名前 (推論パッケージの一覧と同じ進みの応答から読む. 識別子は画面に書かない)
  const progress = useQuery({
    queryKey: ['progress', project],
    queryFn: () => api.progress(project ?? ''),
    enabled: project !== null,
  })
  const chosenText = chosenProblem(progress.data?.problem_name)
  // 読み終えるまでは欄も理由も出さない (読む間だけ出て消える見た目にしないため)
  // 欄を外したとき以外は, 読み込み中, エラー, つなげない問題でも渡し, つなげるかは
  // API に任せる (つなげない理由を作った推論パッケージの画面に出すため)
  const usable = projectProblem.data?.usable === true
  const linking = project !== null && !unlinked
  const problem = linking ? project : null
  const create = useMutation({
    mutationKey: CREATE_KEY,
    // 送ったときの欄の目印 (欄を変えたら前のエラーを出さないため)
    mutationFn: (_key: string) => {
      if (itemsData) {
        // 省いた欄 (正解の項目, 扱い方, 領域の値, 戻し方) はデータセットから
        const options: Record<string, number> = {}
        if (needsPoints) {
          options.points = Number(points)
          if (targetPoints.trim()) options.target_points = Number(targetPoints)
          if (seed.trim()) options.seed = Number(seed)
        }
        const items = {
          ...(itemInputs.length > 1 && chosenInput ? { input: chosenInput.name } : {}),
          ...(needsPoints ? { options } : {}),
        }
        return api.createBundle({
          name: name.trim(),
          spec: spec.trim(),
          dataset: dataset.trim(),
          weights: weights.trim(),
          output: output.trim() || null,
          copy_weights: copyWeights,
          items: Object.keys(items).length > 0 ? items : null,
          problem,
        })
      }
      const targetScale = noData
        ? null
        : arrayForm
          ? builtUnit.scale
          : trainScale
            ? ('train' as const)
            : center.trim() && scale.trim()
              ? { center: Number(center), scale: Number(scale) }
              : null
      return api.createBundle({
        name: name.trim(),
        spec: spec.trim(),
        dataset: noData ? null : dataset.trim(),
        weights: weights.trim(),
        inputs: built.inputs,
        output: output.trim() || null,
        target_scale: targetScale,
        copy_weights: copyWeights,
        role: role || null,
        form: form || (arrayForm ? ARRAY_FORM : null),
        output_options: builtOutput.options,
        procedure: builtProcedure.procedure,
        problem,
      })
    },
    onSuccess: (bundle) => {
      // 作り終えた欄の書きかけは要らない
      discardDraft()
      onCreated(bundle)
    },
  })
  // 欄の書きかけを下書きに残す (ML-Studio で選んだ問題が替わるときは待たずに書く)
  const drafted: CreateDraft = {
    name,
    spec,
    noData,
    dataset,
    weights,
    inputRows: inputRows.map(({ id: _id, ...row }) => row),
    output,
    center,
    scale,
    trainScale,
    arrayUnit: arrayUnit ?? '',
    arrayCenters,
    arrayScales,
    copyWeights,
    role,
    form,
    outputFields,
    procedureForm,
    itemInput,
    points,
    targetPoints,
    seed,
  }
  const discardDraft = useDraftWriter(
    DRAFT_KIND,
    JSON.stringify(drafted) !== JSON.stringify(EMPTY_DRAFT),
    drafted,
    project,
  )
  // 畳んだ欄の名前 (見出しとエラーに添える名前を同じにする)
  const sectionOutput = noData ? '出力の形' : '役割と出力の形'
  // 片方だけの欄と数でない値は, 送る前に通知する (ファイルの組のデータセットは点の欄だけ)
  const problems: string[] = []
  if (itemsData) {
    if (needsPoints && (!points.trim() || notCount(points, true)))
      problems.push('入力が撮影か点群なので、選ぶ点の数 (学習と同じ数) を正の整数で書いてください')
    if (needsPoints && notCount(targetPoints, true))
      problems.push('正解から選ぶ点の数は正の整数で書いてください')
    if (needsPoints && notCount(seed))
      problems.push('点を選ぶ乱数の種は 0 以上の整数で書いてください')
  } else {
    // 畳んだ欄のエラーは, どの欄かを添える (欄も開く)
    problems.push(
      ...builtProcedure.problems.map((problem) => `「${SECTION_PROCEDURE}」: ${problem}`),
      ...builtOutput.problems.map((problem) => `「${sectionOutput}」: ${problem}`),
      ...built.problems.map((problem) => `「${SECTION_INPUTS}」: ${problem}`),
    )
    if (noData && !procedureForm.name)
      problems.push(
        'ノイズだけの推論パッケージはノイズから始まる手順 (ddim、euler など) を選んでください',
      )
    if (arrayForm) {
      problems.push(...builtUnit.problems.map((problem) => `「予測の値の単位」: ${problem}`))
    } else {
      if (!noData && !trainScale && !!center.trim() !== !!scale.trim())
        problems.push('目的の値の平均と標準偏差は両方を書いてください')
      if (!noData && !trainScale && scale.trim() && !(Number(scale) > 0))
        problems.push('幅は正の数にしてください')
      // 説明を読み終えてから伝える (データセットを選ぶ前に選んだだけでは, まだ分からないため)
      if (form === ARRAY_FORM && described.data && !describing)
        problems.push(
          `「${sectionOutput}」: ${formName(ARRAY_FORM)}は、正解が数値の配列のデータセットだけで選べます`,
        )
    }
  }
  // 欄の中身の目印 (送った後に欄を変えたら, 前のエラーを消す)
  const formKey = JSON.stringify([
    name,
    spec,
    noData,
    dataset,
    weights,
    inputRows,
    output,
    center,
    scale,
    trainScale,
    arrayUnit,
    arrayCenters,
    arrayScales,
    copyWeights,
    role,
    form,
    outputFields,
    procedureForm,
    itemInput,
    points,
    targetPoints,
    seed,
    problem,
  ])
  const ready =
    name.trim() &&
    spec.trim() &&
    (noData || dataset.trim()) &&
    weights.trim() &&
    problems.length === 0 &&
    !describeFailed &&
    !describing &&
    !judging
  return (
    <>
      {restoredAt && (
        <div
          role="status"
          className="mb-3 flex items-center justify-between gap-2 rounded-lg border border-line p-2 text-xs text-ink-2"
        >
          <span>作っていない下書き ({formatTime(restoredAt)}) を欄に戻しました。</span>
          <Button
            variant="ghost"
            onClick={() => {
              // 待っている書き込みも止めてから, 空の欄で作り直す
              discardDraft()
              onDiscard()
            }}
            disabled={create.isPending}
          >
            下書きを捨てる
          </Button>
        </div>
      )}
      <form
        className="flex flex-col gap-3"
        onSubmit={(event) => {
          event.preventDefault()
          if (ready) create.mutate(formKey)
        }}
      >
        <p className="text-xs text-ink-2">
          モデルの定義、{STAGE_NAMES.data}の段階で書き出したデータセット
          (列のデータセットか、画像と領域、撮影と点群のバージョン 2 かバージョン 3
          のデータセット)、学習の実験 (か重みのファイル) を選びます。ノイズだけから作る生成のモデル
          (拡散やフロー) はデータセットを使いません。学習用の見本
          (ノイズだけの推論パッケージは手順で作った 2 件) を推論できることを確認してから、
          {STAGE_NAMES.infer}の段階の保存先に作ります (元のファイルは変えません)。
        </p>
        <div>
          <label htmlFor="bundle-name" className="mb-1 block text-xs font-medium text-ink-2">
            名前
          </label>
          <input
            ref={nameInput}
            id="bundle-name"
            value={name}
            onChange={(event) => setName(event.target.value)}
            maxLength={80}
            className={`${field} w-full`}
          />
        </div>
        <PathField
          id="bundle-spec"
          label="モデルの定義 (YAML か JSON)"
          value={spec}
          onChange={setSpec}
          pickDirs={false}
        />
        <div className="flex items-start gap-2 text-sm">
          <input
            id="bundle-no-data"
            type="checkbox"
            className="mt-1"
            checked={noData}
            aria-describedby="bundle-no-data-note"
            onChange={(event) => chooseNoData(event.target.checked)}
          />
          <div>
            <label htmlFor="bundle-no-data">ノイズだけから作る (データセットを使わない)</label>
            <p id="bundle-no-data-note" className="text-xs text-ink-3">
              条件の無い生成のモデル (拡散、フロー)
              の推論パッケージです。推論では件数と種から作ります。ノイズから始まる手順、配列の出力の形と
              1 件の形、入力の出どころ (手順の中身と時刻) を下の欄で選びます
            </p>
          </div>
        </div>
        {!noData && (
          <PathField
            id="bundle-dataset"
            label="データセット (dataset.yaml が入ったフォルダ)"
            value={dataset}
            onChange={setDataset}
            pickFiles={false}
          />
        )}
        {itemsData && <ItemsSummary described={itemsData} />}
        {describeFailed && <p className="text-xs text-warning-text">{described.error?.message}</p>}
        {describing && (
          <p role="status" className="text-xs text-ink-2">
            データセットの説明を読み込んでいます
          </p>
        )}
        {itemsData && (itemInputs.length > 1 || needsPoints) && (
          <fieldset className="grid gap-3 rounded-lg border border-line p-3 md:grid-cols-2">
            <legend className="px-1 text-xs font-semibold text-ink-2">
              1 件の扱い (学習のスクリプトと同じ値)
            </legend>
            {itemInputs.length > 1 && (
              <div>
                <label htmlFor="bundle-item-input" className="mb-1 block text-xs text-ink-2">
                  モデルに渡す入力の項目
                </label>
                <select
                  id="bundle-item-input"
                  value={chosenInput?.name ?? ''}
                  onChange={(event) => setItemInput(event.target.value)}
                  className={`${field} w-full`}
                >
                  {itemInputs.map((entry) => (
                    <option key={entry.name} value={entry.name}>
                      {entry.name} ({entryName(entry.kind)})
                    </option>
                  ))}
                </select>
              </div>
            )}
            {needsPoints && (
              <>
                <div>
                  <label htmlFor="bundle-points" className="mb-1 block text-xs text-ink-2">
                    入力から選ぶ点の数 (必須)
                  </label>
                  <input
                    id="bundle-points"
                    type="number"
                    min={1}
                    value={points}
                    placeholder="512"
                    onChange={(event) => setPoints(event.target.value)}
                    className={`${field} w-full`}
                  />
                </div>
                <div>
                  <label htmlFor="bundle-target-points" className="mb-1 block text-xs text-ink-2">
                    確認で正解から選ぶ点の数 (空なら全ての点)
                  </label>
                  <input
                    id="bundle-target-points"
                    type="number"
                    min={1}
                    value={targetPoints}
                    onChange={(event) => setTargetPoints(event.target.value)}
                    className={`${field} w-full`}
                  />
                </div>
                <div>
                  <label htmlFor="bundle-seed" className="mb-1 block text-xs text-ink-2">
                    点を選ぶ乱数の種 (空なら 0)
                  </label>
                  <input
                    id="bundle-seed"
                    type="number"
                    min={0}
                    value={seed}
                    onChange={(event) => setSeed(event.target.value)}
                    className={`${field} w-full`}
                  />
                </div>
                <p className="text-xs text-ink-3 md:col-span-2">
                  雛形の学習のプロジェクトで学習した実験なら、config の data.input_points と
                  data.target_points、種は data.seed + 1 (検証用の分割の種)
                  を書きます。違う数だと黙って違う予測になります
                </p>
              </>
            )}
          </fieldset>
        )}
        <PathField
          id="bundle-weights"
          label="実験のフォルダか重みのファイル"
          value={weights}
          onChange={chooseWeights}
          hint="実験のフォルダなら final_model.pt を使い、状態とベストの値を記録します"
        />
        {arrayTarget && arrayForm && (
          <ArrayUnitFields
            plan={unitPlan}
            reading={unitReading}
            learned={learned}
            onUnit={setArrayUnit}
            centers={arrayCenters}
            onCenters={setArrayCenters}
            scales={arrayScales}
            onScales={setArrayScales}
            channels={channels}
          />
        )}
        {!itemsData && (
          <>
            <AutoDetails
              summary={
                noData
                  ? `${SECTION_PROCEDURE} (必須)`
                  : `${SECTION_PROCEDURE} (生成のモデル。あれば)`
              }
              wantOpen={noData}
              problems={builtProcedure.problems.length}
            >
              {info.error ? (
                <ErrorBox error={info.error} live={false} />
              ) : (
                <ProcedureFields
                  form={procedureForm}
                  onChange={setProcedureForm}
                  procedures={procedures}
                  noData={noData}
                  maxSteps={maxSteps}
                />
              )}
            </AutoDetails>
            <AutoDetails
              summary={noData ? `${sectionOutput} (必須)` : `${sectionOutput} (あれば)`}
              wantOpen={noData}
              problems={builtOutput.problems.length}
            >
              <OutputFields
                role={role}
                onRole={setRole}
                form={form}
                onForm={setForm}
                fields={outputFields}
                onFields={setOutputFields}
                noData={noData}
                arrayTarget={arrayTarget !== null}
              />
            </AutoDetails>
            <AutoDetails
              summary={
                noData ? SECTION_INPUTS : `${SECTION_INPUTS} (入力が複数か、先頭に番号を足した場合)`
              }
              wantOpen={noData}
              problems={built.problems.length}
            >
              <InputFields rows={inputRows} onChange={setInputRows} noData={noData} />
            </AutoDetails>
          </>
        )}
        <details className="rounded-lg border border-line p-3">
          <summary className="cursor-pointer text-xs font-semibold text-ink-2">
            {itemsData || noData || arrayForm
              ? '出力が複数のモデル (あれば)'
              : '学習のスクリプトが前処理の外でしたこと (あれば)'}
          </summary>
          <div className="mt-3 grid gap-3 md:grid-cols-2">
            <div>
              <label htmlFor="bundle-output" className="mb-1 block text-xs text-ink-2">
                使う出力の名前 (出力が複数のモデル)
              </label>
              <input
                id="bundle-output"
                value={output}
                placeholder="logits"
                onChange={(event) => setOutput(event.target.value)}
                className={`${field} w-full font-mono`}
              />
            </div>
            {!itemsData && !noData && !arrayForm && (
              <fieldset className="md:col-span-2">
                <legend className="mb-1 text-xs text-ink-2">
                  目的の値を標準化して学習した場合 (回帰と予測)
                </legend>
                <label className="mb-2 flex items-center gap-2 text-sm">
                  <input
                    type="checkbox"
                    checked={trainScale}
                    onChange={(event) => setTrainScale(event.target.checked)}
                  />
                  学習用の分割の平均と標準偏差で標準化した (平均と標準偏差を求める)
                </label>
                <div className="flex items-center gap-2">
                  <span className="text-xs text-ink-3">または (y - 中心) / 幅 の</span>
                  <input
                    aria-label="中心"
                    type="number"
                    value={center}
                    disabled={trainScale}
                    placeholder="中心"
                    onChange={(event) => setCenter(event.target.value)}
                    className={`${field} w-28`}
                  />
                  <input
                    aria-label="幅"
                    type="number"
                    value={scale}
                    disabled={trainScale}
                    placeholder="幅"
                    onChange={(event) => setScale(event.target.value)}
                    className={`${field} w-28`}
                  />
                </div>
              </fieldset>
            )}
          </div>
        </details>
        <label className="flex items-center gap-2 text-sm">
          <input
            type="checkbox"
            checked={copyWeights}
            onChange={(event) => setCopyWeights(event.target.checked)}
          />
          重みを推論パッケージにコピーする
          (外すと実験の重みを指します。実験を消すと推論できなくなります)
        </label>
        {project !== null && usable && (
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              checked={linking}
              onChange={(event) => setUnlinked(!event.target.checked)}
            />
            {chosenText}をつなぐ (問題を使わない推論パッケージはつながずに作る)
          </label>
        )}
        {project !== null && projectProblem.data?.usable === false && (
          <p className="text-xs text-ink-2">
            {chosenText}はつながずに作ります: {projectProblem.data?.reason}
          </p>
        )}
        {/* エラーは打つたびに変わるので読み上げず, 押せない「作る」の説明として結ぶ */}
        <FieldProblems idBase="bundle" problems={problems} />
        {create.error && create.variables === formKey && <ErrorBox error={create.error} />}
        {verdict && (verdict.level === 'bad' || verdict.level === 'unclear') && (
          <p id="bundle-verdict">
            <VerdictNote verdict={verdict} />
          </p>
        )}
        <div className="flex justify-end">
          <Button
            type="submit"
            variant={held ? 'ghost' : 'primary'}
            disabled={!ready || create.isPending}
            aria-describedby={describedBy(
              ...problemIds('bundle', problems),
              verdict?.level === 'bad' || verdict?.level === 'unclear'
                ? 'bundle-verdict'
                : undefined,
            )}
          >
            {create.isPending ? '確認しています…' : held ? '承知の上で作る' : '作る'}
          </Button>
        </div>
      </form>
    </>
  )
}
