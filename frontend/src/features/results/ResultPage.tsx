import { keepPreviousData, useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import clsx from 'clsx'
import { Download, Printer, RefreshCw } from 'lucide-react'
import { useState } from 'react'
import { useNavigate, useParams } from 'react-router'

import { useApi } from '../../api/client'
import type { Counts, Result, TrialResult } from '../../api/types'
import {
  Button,
  Card,
  ErrorBox,
  Fold,
  MoreMenu,
  PageHeader,
  Spinner,
  StatTile,
} from '../../components/common'
import { describedBy, formatDateTime } from '../../components/common-utils'
import { Crumbs, FieldProblems, PageStatus } from '../../components/ui'
import { copiedRows } from '../../lib/chain'
import { problemIds } from '../../lib/problems'
import { useStage } from '../../lib/stage'
import {
  briefLevel,
  cautionText,
  cutSentences,
  distinctPoints,
  shortCaution,
} from '../../lib/brief'
import { choosableBrief } from '../../lib/arrayChoice'
import { formatNumber, formatPercent, formatTime, formatValue, joinWords } from '../../lib/format'
import {
  clusterStatusNames,
  decisionFieldName,
  evaluationColumnName,
  formName,
  levelBadge,
  metricName,
  reasonsHeading,
  verdictName,
} from '../../lib/labels'
import {
  maskNames,
  TABLE_HEADINGS,
  tableColumnText,
  tableRowColumns,
  tableTitle,
} from '../../lib/outputs'
import { stepsInTable, stepsNote } from '../../lib/formulaValues'
import { FormulaValuesTable } from './FormulaValuesTable'
import { GraphPicturesCard } from './GraphPicturesCard'
import { WrittenTextsCard } from './WrittenTextsCard'
import { SegmentsCard } from './SegmentsCard'
import {
  emptySegmentText,
  SEGMENT_HEADINGS,
  segmentRowColumns,
  SEGMENTS_FORM,
  SEGMENTS_TABLE_NOTE,
} from '../../lib/segments'
import {
  clusterFar,
  clusterHeadings,
  clusterName,
  clusterRepresentatives,
  clusterRowColumns,
  clusterRows,
  clusterUnit,
  clusterUnsupported,
  DEFAULT_REPRESENTATIVES,
  farFilters,
  farMark,
  hasGroupPhotos,
  hasStability,
  ITEM_WORDS,
  quantileText,
  REPRESENTATIVE_COUNTS,
} from '../../lib/clusters'
import {
  metricText,
  RANK_HEADINGS,
  RANK_STATUS_LABELS,
  RANK_UNSUPPORTED,
  rankColumnsText,
  rankRowColumns,
  SEARCH_UNSUPPORTED,
} from '../../lib/ranking'
import { licenseViews, READY_UNSUPPORTED } from '../../lib/ready'
import { anomalySummary, triageSummary } from '../../lib/anomaly'
import { resultK, treatSummary, upliftSummary } from '../../lib/uplift'
import { priceDecisionSummary, priceSummary } from '../../lib/price'
import { demandSummary, orderDecisionSummary } from '../../lib/demand'
import { groupColumns } from '../../lib/remeasure'
import { rowReasonable } from '../../lib/rowReason'
import { fromForm, toForm, type RulesForm } from '../../lib/rules'
import { OutputNotices } from '../bundles/OutputView'
import { WeightLicenses } from '../bundles/WeightLicenses'
import { MetricNotes } from './MetricNotes'
import { InputNotices } from './InputNotices'
import { ChainCard } from '../chains/ChainCard'
import { AheadCheck } from './AheadCheck'
import { ResultTitleField } from './ResultTitleField'
import { AnomalyCards } from './AnomalyCards'
import { ArtifactCard } from './ArtifactCard'
import { ArrayCard } from './ArrayCard'
import { PointAnswersCard } from './PointAnswersCard'
import { AudioCard } from './AudioCard'
import { RecordingCard } from './RecordingCard'
import { UpliftCards, UpliftTerms } from './UpliftCards'
import { PriceCards, PriceTerms } from './PriceCards'
import { DemandCards, DemandTerms } from './DemandCards'
import { SearchCards } from './SearchCards'
import {
  ClusterFarTable,
  ClusterRepresentativesTable,
  ClusterStabilityView,
  ClusterSummaryTable,
} from './ClusterCards'
import { TrialCard } from './TrialCard'
import { TruthChoiceCard } from './TruthChoiceCard'
import { useTruthChoices } from './useTruthChoices'
import { DecisionCard } from './DecisionCard'
import { ExplainCard } from './ExplainCard'
import {
  ConclusionCard,
  GuardPendingCard,
  MoreCard,
  MoreItem,
  PremiseCard,
  ReasonsBody,
  ReasonsCard,
  ResultSide,
} from './ClassSummary'
import { ChosenRowsCard } from './ChosenRowsCard'
import {
  actionCellText,
  actionCountText,
  addedNote,
  conclusionNote,
  conclusionSentence,
  chainCriteriaLines,
  columnTexts,
  criteriaLines,
  LOSS_LINE_HEAD,
  LOSS_POINT_HEAD,
  kindPremiseTiles,
  premiseTiles,
  reasonPoints,
  termsHint,
  triedPoints,
  triedReasonsNote,
} from '../../lib/conclusion'
import {
  ARRAY_FORM,
  arrayHeadings,
  arrayRowColumns,
  errorColumns,
  errorHeading,
  isUnscaled,
  UNSCALED_ROWS_NOTE,
} from '../../lib/arrays'
import { aheadWords } from '../../lib/ahead'
import {
  actionBasis,
  actionColumnsNote,
  bundleLabel,
  classCellText,
  classPhrases,
  inputColumns,
  PREDICTION_STATUS_LABELS,
  predictionHeadings,
  reasonShown,
  resultHeadings,
  rowColumnGroups,
} from '../../lib/headings'
import { buildSheet, openSheet, sheetAim } from '../../lib/sheet'
import { trialFields } from '../../lib/trial'
import type { AskedState } from '../../lib/askedTexts'
import { CUT_COLUMN } from '../../lib/writtenTexts'
import { formatCell, isYearColumn } from '../../lib/years'
import { HeldConclusion, VerdictCaution } from './ExperimentVerdict'
import { RemeasureCard } from './RemeasureCard'
import { RowReasonCard } from './RowReasonCard'
import { SmallColumnsNote } from './SmallColumnsNote'

/** 正解の列が複数の推論パッケージの結果で, 決め直しと理由の操作を隠したことの 1 文 */
const MULTI_NOTE =
  'この推論パッケージは正解の列が複数なので、何をするかの決め直し、結論の決め方、予測誤差の確認、列の重要度、行ごとの理由は使えない。'
import { RulesEditor } from './RulesEditor'
import { useShortPathsIn } from '../../lib/useShortPath'

// 判断が決まらなかったことを表す名前 (ML-Inference と同じ)
const NEUTRAL = new Set(['保留', '予測なし'])

/** 数に単位を付ける (値が無ければ単位を付けずに「-」) */
function withUnit(value: number | null | undefined, unit: string): string {
  return value === null || value === undefined ? '-' : `${value} ${unit}`
}

// 表の 1 ページの行の数
const PAGE = 50

// 予測と判断の表で, クラスの値に言い方を添える列 (予測と判断. 答え合わせの実際は ahead がある結果だけ)
const CLASS_COLUMNS = new Set(['prediction', 'decision'])

// 種類ごとの確率の列 (p:<種類>) を表に出す数の上限 (多ければ CSV だけ. ImageNet は 1000)
const MAX_PROBABILITY_COLUMNS = 20

// 予測と判断の列 (元の列と分けて左に寄せる. 予測誤差を分ける列にもしない. API の OWN_COLUMNS と同じ)
const OWN = new Set([
  'index',
  'status',
  'reason',
  'step',
  'prediction',
  'confidence',
  'decision',
  'action',
  'level',
  'expected_cost',
  'point_expected_cost',
  'gain_if_acted',
  'expected_gain',
  'current_method',
])

/** 判断ごとの件数と割合の横棒 */
function DecisionBars({ counts }: { counts: Counts }) {
  // 件数だけの結論 (列の出力でない推論パッケージ) は判断の内訳を持たない
  if (!counts.decisions || counts.decisions.length === 0) return null
  return (
    <ul aria-label="判断の内訳" className="flex flex-col gap-1.5">
      {counts.decisions.map((item) => (
        <li key={item.decision} className="grid grid-cols-[8rem_1fr_7rem] items-center gap-2">
          <span className="truncate text-sm" title={item.decision}>
            {item.decision}
          </span>
          <span className="h-3 rounded bg-surface-2" aria-hidden>
            <span
              className={clsx(
                'block h-3 rounded',
                NEUTRAL.has(item.decision) ? 'bg-ink-3/50' : 'bg-accent',
              )}
              style={{ width: `${Math.min(100, item.share * 100)}%` }}
            />
          </span>
          <span className="tabular-nums text-right text-sm text-ink-2">
            {item.count.toLocaleString()} ({formatPercent(item.share)})
          </span>
        </li>
      ))}
    </ul>
  )
}

/** まとめる列の値ごとの表 */
function GroupTable({ result }: { result: Result }) {
  const groups = result.summary?.groups
  if (!groups || groups.length === 0) return null
  const regression = result.task !== 'classification'
  const names = [
    ...new Set(groups.flatMap((group) => (group.decisions ?? []).map((d) => d.decision))),
  ]
  return (
    <Card title={`${result.rules?.group_by ?? ''} ごと`} padded={false}>
      <div className="max-h-96 relative overflow-auto">
        <table className="w-full text-sm">
          <caption className="sr-only">まとめる列の値ごとの件数と内訳</caption>
          <thead className="sticky top-0 bg-surface text-xs text-ink-3">
            <tr className="border-b border-line">
              <th scope="col" className="px-4 py-2 text-left font-normal">
                値
              </th>
              <th scope="col" className="px-4 py-2 text-right font-normal">
                予測
              </th>
              {regression && (
                <>
                  <th scope="col" className="px-4 py-2 text-right font-normal">
                    合計
                  </th>
                  <th scope="col" className="px-4 py-2 text-right font-normal">
                    平均
                  </th>
                </>
              )}
              {names.map((name) => (
                <th key={name} scope="col" className="px-4 py-2 text-right font-normal">
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {groups.map((group) => (
              <tr key={group.group} className="border-b border-line last:border-0">
                <th scope="row" className="px-4 py-1.5 text-left font-medium">
                  {group.group}
                </th>
                <td className="tabular-nums px-4 py-1.5 text-right">
                  {group.predicted.toLocaleString()}
                </td>
                {regression && (
                  <>
                    <td className="tabular-nums px-4 py-1.5 text-right">
                      {formatValue(group.values?.sum)}
                    </td>
                    <td className="tabular-nums px-4 py-1.5 text-right">
                      {formatValue(group.values?.mean)}
                    </td>
                  </>
                )}
                {names.map((name) => {
                  const found = group.decisions?.find((d) => d.decision === name)
                  return (
                    <td key={name} className="tabular-nums px-4 py-1.5 text-right">
                      {found ? found.count.toLocaleString() : '-'}
                    </td>
                  )
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}

/** 予測の表 (予測しなかった行と判断で絞り, ページに分ける) */
function RowsTable({
  result,
  onView,
  onReason,
  cluster = '',
  onCluster,
  far = '',
  onFar,
  focus = null,
  onFocus,
  rulesShown = false,
  tried = false,
}: {
  result: Result
  /** 前提を変えて試しているか (表の「行動」は動かす前の前提のままだと表の上の文で言う) */
  tried?: boolean
  /** 「結論の決め方」の欄を出す結果か (表の上の文がその欄を指すので, 無ければ文を出さない) */
  rulesShown?: boolean
  onView?: (row: number) => void
  onReason?: (row: number) => void
  /** 群分けの結果で絞る群の番号 (空は全ての群. 群の要約の「行を見る」と同じ値) */
  cluster?: string
  onCluster?: (group: string) => void
  /** 群の中心から遠い行で絞る値 (true は遠い行, false は遠くない行, 空は絞らない) */
  far?: string
  onFar?: (far: string) => void
  /** 1 行だけを見る行の位置 (群の代表の行の「行を見る」. null は絞らない) */
  focus?: number | null
  onFocus?: (row: number | null) => void
}) {
  const api = useApi()
  const column = result.column_output !== false
  const [page, setPage] = useState(0)
  const [status, setStatus] = useState('')
  const [decision, setDecision] = useState('')
  // 数値の配列の結果は誤差の大きい順に並べ替えられる
  const arrays = result.output_form === ARRAY_FORM
  const [sort, setSort] = useState('')
  const sorts = arrays ? errorColumns(result.columns ?? []) : []
  // 群分けの結果は行ごとの群と距離 (見出しと状態は日本語. 群で絞れる)
  const grouped = result.output_form === 'cluster'
  const unit = clusterUnit(result.grouping?.kind)
  const clusterCount = result.summary?.k ?? result.grouping?.k ?? 0
  // 群の中心から遠い行の上限を持つ推論パッケージ (バージョン 16 と 17) の結果だけ遠さで絞れる
  const farred = clusterFar(result) !== undefined
  const farValue = farred && far !== '' ? far === 'true' : undefined
  // 群の要約から絞る群を変えたら, ページを初めに戻す
  // (代表の行の「行を見る」で 1 行に絞るときと, 遠さで絞るときも同じ)
  const [seenCluster, setSeenCluster] = useState(cluster)
  const [seenFocus, setSeenFocus] = useState(focus)
  const [seenFar, setSeenFar] = useState(far)
  if (seenCluster !== cluster || seenFocus !== focus || seenFar !== far) {
    setSeenCluster(cluster)
    setSeenFocus(focus)
    setSeenFar(far)
    setPage(0)
  }
  const rows = useQuery({
    queryKey: [
      'rows',
      result.id,
      page,
      status,
      decision,
      cluster,
      farValue,
      focus,
      result.rules,
      sort,
    ],
    queryFn: () =>
      api.rows(result.id, {
        offset: page * PAGE,
        limit: PAGE,
        status: status || undefined,
        decision: decision || undefined,
        group: grouped && cluster !== '' ? Number(cluster) : undefined,
        far: farValue,
        row: focus ?? undefined,
        ...(sort ? { sort, descending: true } : {}),
        ...(stepsInTable(result) ? { steps: true } : {}),
      }),
    placeholderData: keepPreviousData,
  })
  const decisions = [
    ...(result.summary?.decisions?.map((item) => item.decision) ?? []),
    ...((result.summary?.skipped ?? 0) > 0 ? ['予測なし'] : []),
  ]
  const probabilities = rows.data?.columns.filter((name) => name.startsWith('p:')) ?? []
  const manyProbabilities = probabilities.length > MAX_PROBABILITY_COLUMNS
  // 表の出力の結果は作った表 (件の番号と種の後に列の符号化の順の列)
  const table = result.output_form === 'table' && !!result.table_columns
  // ランキングの結果はユーザーと順位ごとの品物と点数 (見出しと状態は日本語. 検索の結果は問いと順位ごと
  // の写真の列のまま)
  const ranking = result.output_form === 'ranking' && !result.search
  // 時間の区間の結果は 1 行が 1 つの区間 (件, 始まり, 終わり, ラベル, 確率. 区間の無い件も 1 行)
  const segmented = result.output_form === SEGMENTS_FORM
  // 見出しは日本語の名前 (列のキーと CSV の列名は変えない)
  const headings = ranking
    ? RANK_HEADINGS
    : grouped
      ? clusterHeadings(farred)
      : table
        ? TABLE_HEADINGS
        : segmented
          ? SEGMENT_HEADINGS
          : {
              ...predictionHeadings({
                uplift: Boolean(result.uplift),
                image: result.kind === 'image',
                text: result.kind === 'text',
                decisionType: result.decision?.decision.type ?? null,
              }),
              // 種類ごとの確率, 予測の対象日, 実際の値は結果の言葉で (結論のカードと同じ言葉)
              ...resultHeadings(result, rows.data?.columns ?? []),
              ...(arrays
                ? arrayHeadings(rows.data?.columns ?? [], {
                    input: result.input_dtype,
                    target: result.output_array?.dtype,
                  })
                : {}),
            }
  const statusLabels = ranking
    ? RANK_STATUS_LABELS
    : grouped
      ? clusterStatusNames()
      : PREDICTION_STATUS_LABELS
  // ユーザーが入れたデータの列 (アプリが足す列と同じ名前でも, 見出しと値を書き換えない)
  const inputs = inputColumns(result)
  const heading = (name: string) => (inputs.has(name) ? undefined : headings[name])
  // 前処理で落ちて戻した ID の列 (元のデータセットの分割の結果)
  const idColumns = result.ids?.columns ?? []
  // 予測と判断の表は行を特定する列, 結果の列 (行動, 予測, 判断, 実際など), 入力の列の順
  const groups =
    rows.data && !ranking && !grouped && !table && !segmented
      ? rowColumnGroups(rows.data.columns, {
          inputs,
          inputsKnown: Array.isArray(result.input_columns),
          ids: idColumns,
          own: OWN,
          decision: column,
          probabilities: !manyProbabilities,
          reason: reasonShown(result.summary?.skipped, rows.data.rows),
        })
      : null
  const columns = !rows.data
    ? []
    : ranking
      ? rankRowColumns(rows.data.columns)
      : grouped
        ? clusterRowColumns(rows.data.columns, farred)
        : table
          ? tableRowColumns(rows.data.columns, result.table_columns ?? [])
          : segmented
            ? segmentRowColumns(rows.data.columns)
            : groups
              ? [
                  ...groups.lead,
                  ...(arrays
                    ? arrayRowColumns(groups.result, sort, result.step_values?.columns)
                    : groups.result),
                  ...groups.input,
                ]
              : []
  // 桁を区切らずに出す年の列 (表に出している行の値で見分ける)
  const years = new Set(
    columns.filter((name) => isYearColumn(name, rows.data?.rows.map((row) => row[name]) ?? [])),
  )
  // 見出しのまとまりは結果の列と入力の列が両方あるときだけ出す. 行を特定する列とボタンの列の上は空.
  // input_columns を持たない古い結果は, 後ろの列にアプリの列が混じりうるので, まとまりも線も出さない
  const banded =
    !!groups &&
    Array.isArray(result.input_columns) &&
    groups.result.length > 0 &&
    groups.input.length > 0
  // 入力の列の初めの列 (結果の列との間に線を引く)
  const firstInput = banded ? groups.input[0] : undefined
  const leadSpan = (onView ? 1 : 0) + (onReason ? 1 : 0) + (groups?.lead.length ?? 0)
  // 行動の列は問題の言葉があれば行動の言い方で出す
  const actionText = (value: unknown) =>
    actionCellText(value, result.decision?.decision.type, result.problem_terms)
  // 予測, 判断, 実際の列はクラスの言い方があれば値の後ろに添える (「1 (傘を持っていく必要がある)」).
  // 予測と実際を見比べるので, 実際の列も同じ言い方にする. 実際の列はアプリが足したとき (結果に
  // ahead がある) だけ添える (input_columns の無い古い結果で, 使う人の actual の列に添えないため)
  const phrases = groups ? classPhrases(result) : null
  const classText = (name: string, value: unknown) =>
    (CLASS_COLUMNS.has(name) || (name === 'actual' && !!result.ahead)) && !inputs.has(name)
      ? classCellText(value, phrases)
      : null
  // 言語モデルの結果の, 長さの上限で途中で切れたかの列
  const cutText = (name: string, value: unknown) =>
    name === CUT_COLUMN && result.written?.way && !inputs.has(name) && typeof value === 'boolean'
      ? value
        ? 'はい'
        : 'いいえ'
      : null
  // 意思決定のある結果の「予測」「判断」「行動」の違い (行ごとに食い違って見えるため)
  const actionNote =
    column &&
    rulesShown &&
    rows.data?.columns.includes('action') &&
    rows.data.columns.includes('decision')
      ? actionColumnsNote(result, tried)
      : null
  const total = rows.data?.total ?? 0
  const pages = Math.max(1, Math.ceil(total / PAGE))
  return (
    <Card
      title={
        ranking
          ? '並べたアイテム'
          : grouped
            ? `グループに割り当てた${unit}`
            : table
              ? tableTitle(result)
              : segmented
                ? '時間の区間の表'
                : arrays
                  ? '件の一覧'
                  : '予測の表'
      }
      padded={false}
      actions={
        <>
          <label className="sr-only" htmlFor="rows-status">
            状態で絞る
          </label>
          <select
            id="rows-status"
            value={status}
            onChange={(event) => {
              setStatus(event.target.value)
              setPage(0)
              onFocus?.(null)
            }}
            className="h-8 rounded-lg border border-line bg-surface px-2 text-sm"
          >
            <option value="">全ての{grouped ? unit : '行'}</option>
            <option value="ok">
              {ranking
                ? '並べたユーザーの行'
                : grouped
                  ? `割り当てた${unit}`
                  : column
                    ? '予測した行'
                    : '推論した行'}
            </option>
            <option value="skipped">
              {ranking
                ? '並べ不可のユーザー'
                : grouped
                  ? `割り当て不可の${unit}`
                  : column
                    ? '予測しなかった行'
                    : '推論しなかった行'}
            </option>
          </select>
          {grouped && onCluster && (
            <>
              <label className="sr-only" htmlFor="rows-cluster">
                グループで絞る
              </label>
              <select
                id="rows-cluster"
                value={cluster}
                onChange={(event) => onCluster(event.target.value)}
                className="h-8 rounded-lg border border-line bg-surface px-2 text-sm"
              >
                <option value="">全てのグループ</option>
                {Array.from({ length: clusterCount }, (_, group) => (
                  <option key={group} value={String(group)}>
                    {clusterName(group)}
                  </option>
                ))}
              </select>
            </>
          )}
          {grouped && farred && onFar && (
            <>
              <label className="sr-only" htmlFor="rows-far">
                遠さで絞る
              </label>
              <select
                id="rows-far"
                value={far}
                onChange={(event) => onFar(event.target.value)}
                className="h-8 rounded-lg border border-line bg-surface px-2 text-sm"
              >
                {farFilters(unit).map((option) => (
                  <option key={option.value} value={option.value}>
                    {option.label}
                  </option>
                ))}
              </select>
            </>
          )}
          {sorts.length > 0 && (
            <>
              <label className="sr-only" htmlFor="rows-sort">
                並べ替え
              </label>
              <select
                id="rows-sort"
                value={sort}
                onChange={(event) => {
                  setSort(event.target.value)
                  setPage(0)
                }}
                className="h-8 rounded-lg border border-line bg-surface px-2 text-sm"
              >
                <option value="">件の順</option>
                {sorts.map((name) => (
                  <option key={name} value={name}>
                    {errorHeading(name)} の大きい順
                  </option>
                ))}
              </select>
            </>
          )}
          {column && (
            <>
              <label className="sr-only" htmlFor="rows-decision">
                判断で絞る
              </label>
              <select
                id="rows-decision"
                value={decision}
                onChange={(event) => {
                  setDecision(event.target.value)
                  setPage(0)
                  onFocus?.(null)
                }}
                className="h-8 rounded-lg border border-line bg-surface px-2 text-sm"
              >
                <option value="">全ての判断</option>
                {decisions.map((name) => (
                  <option key={name} value={name}>
                    {name}
                  </option>
                ))}
              </select>
            </>
          )}
        </>
      }
    >
      {result.ids?.note && (
        <p className="border-b border-line px-4 py-2 text-xs text-ink-3">{result.ids.note}</p>
      )}
      {rows.error && <ErrorBox error={rows.error} live={false} />}
      {rows.isPending && <Spinner />}
      {rows.data && (
        <>
          {table && (
            <p className="border-b border-line px-4 py-2 text-xs text-ink-3">
              1 件が 1 行で、列は学習のときの列の並び (
              {(result.table_columns ?? [])
                .map((entry) => `${entry.name}: ${tableColumnText(entry)}`)
                .join(', ')}
              )。推論しなかった行の値は空。表の全ての行は CSV で書き出せる。
            </p>
          )}
          {segmented && (
            <p className="border-b border-line px-4 py-2 text-xs text-ink-3">
              {SEGMENTS_TABLE_NOTE}
            </p>
          )}
          {ranking && (
            <p className="border-b border-line px-4 py-2 text-xs text-ink-3">
              各ユーザーについて、点数の高い順のアイテムが 1 行ずつ並びます
              (同じ点数なら番号の表で先のアイテム)。並べ不可のユーザーは 1
              行で、理由を出す。表の全ての行は CSV で書き出せる。
            </p>
          )}
          {grouped && (
            <p className="border-b border-line px-4 py-2 text-xs text-ink-3">
              1 {unit}ごとに、最も近いグループの中心の番号 (グループ) と、
              {result.grouping?.kind
                ? '特徴の空間で測ったその中心までの距離'
                : 'その中心までの埋め込みの空間の距離'}{' '}
              (小さいほどグループの中心に近い) を出す。
              {farred &&
                ` 距離が学習のときのグループの距離の上限を超えた${unit}は「中心から遠い」の列に「遠い」と出す。`}{' '}
              割り当て不可の{unit}は理由を出す。表の全ての{unit}は CSV で書き出せる。
            </p>
          )}
          {focus !== null && (
            <p
              role="status"
              className="flex flex-wrap items-center gap-2 border-b border-line bg-surface-2 px-4 py-2 text-xs text-ink-2"
            >
              グループの代表の行 #{focus} だけを見ています
              {onFocus && (
                <button
                  type="button"
                  className="text-accent-text underline"
                  onClick={() => onFocus(null)}
                >
                  1 行の絞りを外す
                </button>
              )}
            </p>
          )}
          {arrays && isUnscaled(result.value_unit) && !!result.truth_metric?.rows && (
            <p className="border-b border-line px-4 py-2 text-xs text-ink-3">
              {UNSCALED_ROWS_NOTE}
            </p>
          )}
          {!ranking && !grouped && !table && !segmented && actionNote && (
            <p className="border-b border-line px-4 py-2 text-xs text-ink-3">{actionNote}</p>
          )}
          {manyProbabilities && (
            <p className="border-b border-line px-4 py-2 text-xs text-ink-3">
              種類が {probabilities.length.toLocaleString()} あるので、種類ごとの確率の列 (p:種類)
              は表に出さず、CSV に入れる。
            </p>
          )}
          {result.step_values && !stepsInTable(result) && (
            <p className="border-b border-line px-4 py-2 text-xs text-ink-3">
              {stepsNote(result.step_values)}
            </p>
          )}
          <div className="max-h-[32rem] relative overflow-auto">
            <table className="w-full text-xs">
              <caption className="sr-only">
                {ranking
                  ? '並べたアイテム (ユーザーごとの上位のアイテムと点数)'
                  : grouped
                    ? `グループに割り当てた${unit} (${unit}ごとのグループと距離)`
                    : table
                      ? `${tableTitle(result)} (件ごとの列の値)`
                      : segmented
                        ? '時間の区間の表 (件ごとの区間の始まり、終わり、ラベル、確率)'
                        : arrays
                          ? '件の一覧 (件ごとの正解との誤差と値の範囲)'
                          : '予測と判断の表'}
              </caption>
              <thead className="sticky top-0 bg-surface text-ink-3">
                {banded && groups && (
                  // 見た目だけのまとまり. 読み上げは各列の見出しで足りる. 列の位置を数えるテストの
                  // 見出しの数も変えない
                  <tr aria-hidden="true" className="border-b border-line">
                    {leadSpan > 0 && <th colSpan={leadSpan} />}
                    <th
                      colSpan={groups.result.length}
                      className="bg-surface-2 px-3 py-1 text-left font-medium whitespace-nowrap text-ink-2"
                    >
                      {/* 横にスクロールしても, まとまりの列が見えている間は名前を左の端に留める */}
                      <span className="sticky left-3">
                        {groups.result.includes('actual') ? '予測、判断、実際' : '予測と判断'}
                      </span>
                    </th>
                    <th
                      colSpan={groups.input.length}
                      className="border-l-2 border-line px-3 py-1 text-left font-medium whitespace-nowrap"
                    >
                      <span className="sticky left-3">入れたデータ</span>
                    </th>
                  </tr>
                )}
                <tr className="border-b border-line">
                  {onView && (
                    <th scope="col" className="px-3 py-2 text-left font-normal">
                      <span className="sr-only">出力を見る</span>
                    </th>
                  )}
                  {onReason && (
                    <th scope="col" className="px-3 py-2 text-left font-normal">
                      <span className="sr-only">予測の理由</span>
                    </th>
                  )}
                  {columns.map((name) => (
                    <th
                      key={name}
                      scope="col"
                      title={heading(name) ? name : undefined}
                      className={clsx(
                        'px-3 py-2 text-left font-normal whitespace-nowrap',
                        name === firstInput && 'border-l-2 border-line',
                      )}
                    >
                      {heading(name) ?? name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.data.rows.map((row) => (
                  <tr
                    key={String(row.index)}
                    className={clsx(
                      'border-b border-line last:border-0',
                      row.status === 'skipped' && 'text-ink-3',
                    )}
                  >
                    {onView && (
                      <td className="px-3 py-1 whitespace-nowrap">
                        {row.artifact ? (
                          <button
                            type="button"
                            className="text-accent-text underline"
                            aria-label={`${String(row.index)} 行目の出力を見る`}
                            onClick={() => onView(Number(row.index))}
                          >
                            見る
                          </button>
                        ) : null}
                      </td>
                    )}
                    {onReason && (
                      <td className="px-3 py-1 whitespace-nowrap">
                        {row.status === 'ok' ? (
                          <button
                            type="button"
                            className="text-accent-text underline"
                            aria-label={`${String(row.index)} 行目の予測の理由`}
                            onClick={() => {
                              onReason(Number(row.index))
                              // 表の上にある理由のカードへ移る
                              document.getElementById('reason-row')?.focus()
                            }}
                          >
                            理由
                          </button>
                        ) : null}
                      </td>
                    )}
                    {columns.map((name) => (
                      <td
                        key={name}
                        className={clsx(
                          'max-w-72 truncate px-3 py-1.5',
                          name === firstInput && 'border-l-2 border-line',
                        )}
                        title={String(row[name] ?? '')}
                      >
                        {name === 'status' && !inputs.has(name)
                          ? (statusLabels[String(row[name])] ?? String(row[name] ?? ''))
                          : grouped && name === 'group' && typeof row[name] === 'number'
                            ? clusterName(row[name])
                            : grouped && farred && name === 'far'
                              ? farMark(row[name])
                              : segmented && name === 'label' && emptySegmentText(row) !== null
                                ? emptySegmentText(row)
                                : name === 'action' &&
                                    !inputs.has(name) &&
                                    actionText(row[name]) !== null
                                  ? actionText(row[name])
                                  : (cutText(name, row[name]) ??
                                    classText(name, row[name]) ??
                                    (years.has(name)
                                      ? formatCell(row[name], true)
                                      : formatValue(
                                          row[name],
                                          name === 'confidence' ||
                                            name.startsWith('p:') ||
                                            name === 'distance' ||
                                            (segmented && name === 'score'),
                                        )))}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="flex items-center justify-between border-t border-line px-4 py-2 text-xs text-ink-3">
            <span>
              {total.toLocaleString()} {grouped ? unit : '行'}中 {total === 0 ? 0 : page * PAGE + 1}
              –{Math.min(total, (page + 1) * PAGE)}
            </span>
            <span className="flex gap-2">
              <Button disabled={page === 0} onClick={() => setPage(page - 1)}>
                前へ
              </Button>
              <Button disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>
                次へ
              </Button>
            </span>
          </div>
        </>
      )}
    </Card>
  )
}

/** ランキングの結果の件数, 使った表と, 正解の反応の表から数えた Recall@K と NDCG */
function RankingCard({ result }: { result: Result }) {
  const ranking = result.ranking
  if (!ranking) return null
  const metrics = ranking.metrics
  return (
    <Card title="並べ方と評価">
      <dl className="text-sm">
        <div className="grid grid-cols-[11rem_1fr] gap-2 py-1">
          <dt className="text-ink-3">並べた件数</dt>
          <dd>1 人あたり上位 {ranking.k} 件</dd>
        </div>
        <div className="grid grid-cols-[11rem_1fr] gap-2 py-1">
          <dt className="text-ink-3">前に反応したアイテム</dt>
          <dd className="min-w-0 break-words">
            {ranking.seen ? (
              <>
                除いた (<span className="font-mono text-xs">{ranking.seen}</span>)
              </>
            ) : (
              <>
                -
                <span className="block text-xs text-ink-3">
                  前に反応したアイテムも除かずに並べた
                </span>
              </>
            )}
          </dd>
        </div>
        <div className="grid grid-cols-[11rem_1fr] gap-2 py-1">
          <dt className="text-ink-3">正解の反応の表</dt>
          <dd className="min-w-0 break-words">
            {ranking.truth ? (
              <span className="font-mono text-xs">{ranking.truth}</span>
            ) : (
              <>
                -
                <span className="block text-xs text-ink-3">
                  推論の画面で正解の反応の表を選ぶと、{metricName('recall_at_k')} と{' '}
                  {metricName('ndcg')} を数える。
                </span>
              </>
            )}
          </dd>
        </div>
        <div className="grid grid-cols-[11rem_1fr] gap-2 py-1">
          <dt className="text-ink-3">反応の表の列</dt>
          <dd className="font-mono text-xs">{rankColumnsText(ranking.columns)}</dd>
        </div>
      </dl>
      {metrics && (
        <>
          <div className="mt-3 grid grid-cols-2 gap-3 md:grid-cols-3">
            <StatTile
              label={`${metricName('recall_at_k')} (上位 ${metrics.k} 件)`}
              value={metricText(metrics.recall_at_k)}
            />
            <StatTile
              label={`${metricName('ndcg')} (上位 ${metrics.k} 件)`}
              value={metricText(metrics.ndcg)}
            />
            <StatTile label="数えたユーザー" value={metrics.users.toLocaleString()} />
          </div>
          <MetricNotes metrics={['recall_at_k', 'ndcg']} />
          <p className="mt-2 text-xs text-ink-3">
            どちらもユーザー 1 人ずつ上位 {metrics.k} 件で数えて、全員で平均した値
            {ranking.seen ? '。前に反応したアイテムは正解から除いている' : ''}
            {metrics.users === 0 ? '。正解のあるユーザーがいないので 0' : ''}。
          </p>
        </>
      )}
    </Card>
  )
}

/**
 * 群分けの結果の群の代表の行. 件数は既定が結論の 3 件で, 他の件数 (と結論に代表の行の
 * 無い結果) は API で求める. onPick を渡すと, 行に「行を見る」を出す
 */
function RepresentativesCard({
  result,
  onPick,
}: {
  result: Result
  onPick?: (row: number, group: number) => void
}) {
  const api = useApi()
  const [count, setCount] = useState(DEFAULT_REPRESENTATIVES)
  const kept = clusterRepresentatives(result)
  const useKept = count === DEFAULT_REPRESENTATIVES && kept !== undefined
  const asked = useQuery({
    queryKey: ['representatives', result.id, count],
    queryFn: () => api.representatives(result.id, count),
    enabled: !useKept,
  })
  // 結論の 3 件は件数が 3 のときだけ使い, 他の件数は求め終わるまで読み込み中を出す
  // (選んだ件数と違う件数の表を出さないため)
  const groups = useKept ? kept : asked.data?.groups
  const columns = result.grouping?.columns ?? []
  const photos = hasGroupPhotos(result)
  const kind = result.grouping?.kind
  const words = kind && ITEM_WORDS[kind]
  const item = words?.name ?? '行'
  return (
    <Card
      title={`グループの代表の${item}`}
      padded={false}
      actions={
        <>
          <label className="sr-only" htmlFor="representatives-count">
            代表の{item}の件数
          </label>
          <select
            id="representatives-count"
            value={count}
            onChange={(event) => setCount(Number(event.target.value))}
            className="h-8 rounded-lg border border-line bg-surface px-2 text-sm"
          >
            {REPRESENTATIVE_COUNTS.map((value) => (
              <option key={value} value={value}>
                グループごとに {value} 件
              </option>
            ))}
          </select>
        </>
      }
    >
      {words ? (
        <p className="border-b border-line px-4 py-2 text-xs text-ink-3">
          {`グループごとに、グループの中心に近い順の${words.name}を並べる (距離は、特徴の空間で測ったグループの中心までの距離。小さいほどグループらしい${words.name})。${words.compare}と、どんなグループかを言葉にできる。`}
          {kind === 'audio' && '1 つを再生すると、ほかの音声は止まる。'}
        </p>
      ) : (
        <p className="border-b border-line px-4 py-2 text-xs text-ink-3">
          グループごとに、グループの中心に近い順の割り当てた行と、グループの要約の列の値
          (距離はグループの中心までの埋め込みの空間の距離。小さいほどグループらしい行)。グループの平均や最も多い値と並べて、グループを具体的な行で解釈できる。「行を見る」で、割り当てた行の表をその行だけにする
          {photos && '。写真の縮小画像で、グループらしい写真を見て何のグループかを解釈できる'}。
        </p>
      )}
      {!useKept && asked.error && <ErrorBox error={asked.error} live={false} />}
      {groups ? (
        groups.length > 0 ? (
          <ClusterRepresentativesTable
            groups={groups}
            columns={columns}
            summary={clusterRows(result)}
            onPick={onPick}
            photoUrl={photos ? (path) => api.groupPhotoUrl(result.id, path) : undefined}
            soundUrl={kind === 'audio' ? (row) => api.inputUrl(result.id, row) : undefined}
            kind={kind}
            textColumn={kind === 'text' ? result.grouping?.id : undefined}
            caption={
              words
                ? `グループの代表の${words.name} (グループごとに中心に近い順の${words.name}、距離、件ごとの情報)`
                : 'グループの代表の行 (グループごとに中心に近い順の行、距離、グループの要約の列の値)'
            }
          />
        ) : (
          <p className="p-4 text-sm text-ink-2">
            {`グループに割り当てた${item}が無いので、代表の${item}はない。`}
          </p>
        )
      ) : (
        !asked.error && <Spinner label={`代表の${item}を求めています`} />
      )}
    </Card>
  )
}

/**
 * 群分けの結果の群の中心から遠い行 (バージョン 16 と 17 の推論パッケージの結果だけ). 群ごとの件数と
 * 距離の上限, 上限の決め方と読み方
 */
function FarCard({ result, onPick }: { result: Result; onPick: (group: number) => void }) {
  const far = clusterFar(result)
  if (!far) return null
  const learned = result.grouping?.far?.rows
  const unit = clusterUnit(result.grouping?.kind)
  return (
    <Card title={`グループの中心から遠い${unit}`} padded={false}>
      <p className="border-b border-line px-4 py-2 text-xs text-ink-3">
        グループごとに、
        {result.grouping?.kind
          ? `学習の${learned !== undefined ? ` ${learned.toLocaleString()} ` : ''}件について、`
          : `学習の行${learned !== undefined ? ` ${learned.toLocaleString()} 行` : ''}の`}
        グループの中心までの距離の {quantileText(far.quantile)}
        {`を上限にし、上限より遠い割り当てた${unit}を数える。遠い${unit}は学習のときに無かった種類の${unit}かもしれないので、割り当てたグループの特徴で判断する前に確認する。「${unit}を見る」で、割り当てた${unit}の表をそのグループの遠い${unit}だけにする。`}
      </p>
      {far.rows === 0 && (
        <p className="border-b border-line px-4 py-2 text-sm text-ink-2">
          グループの中心から学習のときより遠い{unit}はない。
        </p>
      )}
      <ClusterFarTable
        far={far}
        onPick={onPick}
        unit={unit}
        caption={`グループの中心から遠い${unit} (グループごとの遠い${unit}の件数と距離の上限、全体)`}
      />
    </Card>
  )
}

/**
 * 群分けの結果の群の要約 (新しいデータの群ごとの件数と特徴) と学習の群の安定性. 公開モデルの特徴で
 * 分けた結果の代表は, 結論のすぐ下に出すので, ここには出さない
 */
function ClusterCards({
  result,
  onPick,
  onPickRow,
  onPickFar,
}: {
  result: Result
  onPick: (group: number) => void
  onPickRow: (row: number, group: number) => void
  onPickFar: (group: number) => void
}) {
  const rows = clusterRows(result)
  const stability = result.summary?.stability
  const columns = result.grouping?.columns ?? []
  const featured = result.grouping?.kind !== undefined
  return (
    <>
      <Card title="グループの要約" padded={false}>
        {rows.length > 0 ? (
          <>
            {featured ? (
              <p className="border-b border-line px-4 py-2 text-xs text-ink-3">
                グループごとの件数と割合
                {columns.length > 0 &&
                  'と、件ごとの情報をまとめた値 (数の列は平均、種類の列は最も多い値とグループの中の割合)'}
                。学習のときの割合と比べると、新しいデータで増えたグループと減ったグループが分かる。1
                件も入らなかったグループも 0 件で並べる。
              </p>
            ) : (
              <p className="border-b border-line px-4 py-2 text-xs text-ink-3">
                割り当てた行のグループごとの件数と割合、グループを作る列ごとの特徴
                (数の列は平均、種類の列は最も多い値とグループの中の割合)
                。学習のときの割合と比べると、新しいデータで増えたグループと減ったグループが分かる。安定性は学習のときに作り直したグループとの
                Jaccard 係数の平均 (1 に近いほど作り直しても同じ行が集まるグループ)
                。行の無いグループも 0 件で並べる。
              </p>
            )}
            <ClusterSummaryTable
              rows={rows}
              columns={columns}
              learned={result.grouping?.learned}
              onPick={onPick}
              unit={clusterUnit(result.grouping?.kind)}
              caption={`グループの要約 (グループごとの件数、割合、${hasStability(rows) ? '安定性、' : ''}列の特徴と全体)`}
            />
          </>
        ) : (
          <p className="p-4 text-sm text-ink-2">
            グループに割り当てた{clusterUnit(result.grouping?.kind)}
            が無いので、グループの要約はない。
          </p>
        )}
      </Card>
      {!featured && <RepresentativesCard result={result} onPick={onPickRow} />}
      <FarCard result={result} onPick={onPickFar} />
      {stability && (
        <Card title="グループの安定性 (学習のとき)">
          <ClusterStabilityView stability={stability} />
        </Card>
      )}
    </>
  )
}

/** 決め方を変えて結論を出し直す */
function ConcludeCard({ result }: { result: Result }) {
  const api = useApi()
  const client = useQueryClient()
  const task = result.task ?? ''
  const [form, setForm] = useState<RulesForm>(() => toForm(result.rules))
  const { rules, problems } = fromForm(form, task, result.classes ?? [])
  const conclude = useMutation({
    mutationFn: () => api.conclude(result.id, rules),
    onSuccess: (next) => {
      // この結果は返った値に置き換え, 表と一覧 (この結果を除く) を読み直す
      client.setQueryData(['results', 'one', result.id], next)
      client.invalidateQueries({ queryKey: ['rows', result.id] })
      client.invalidateQueries({
        queryKey: ['results'],
        predicate: (query) => query.queryKey[1] !== 'one',
      })
    },
  })
  const columns = (result.columns ?? []).filter((name) => !OWN.has(name) && !name.startsWith('p:'))
  // 意思決定 (振り分けと選ぶ型) のある結果は, 結論が行動から決まり, 決め方を変えても結論は変わらない
  const decidedByAction = ['triage', 'select'].includes(String(result.decision?.decision.type))
  // 行動が何を比べて決めたか (効果を確率の差で渡した選ぶ型は意思決定の前提とだけ言う)
  const basis = actionBasis(result) ?? '意思決定の前提'
  return (
    <Card
      title="結論の決め方"
      actions={
        <Button
          icon={RefreshCw}
          disabled={problems.length > 0 || conclude.isPending}
          aria-describedby={describedBy(...problemIds('conclude', problems))}
          onClick={() => conclude.mutate()}
        >
          {conclude.isPending ? '出し直しています…' : '出し直す'}
        </Button>
      }
    >
      <RulesEditor
        form={form}
        onChange={setForm}
        task={task}
        classes={result.classes ?? []}
        classPhrases={classPhrases(result)}
        columns={columns}
        idBase="conclude"
      />
      {decidedByAction && (
        <p className="mt-2 text-xs text-ink-3">
          {`ここで変わるのは下の「予測と判断の表」の「判断」の列だけ。結論と「行動」の列は、${basis}で決めているので変わらない。`}
        </p>
      )}
      <FieldProblems idBase="conclude" problems={problems} />
      {conclude.error && (
        <div className="mt-2">
          <ErrorBox error={conclude.error} />
        </div>
      )}
    </Card>
  )
}

/** 推論の結果 (結論の文, 内訳, まとめ, 予測の表) */
export function ResultPage() {
  const shortIn = useShortPathsIn()
  const api = useApi()
  const { id = '' } = useParams()
  // 配列の出力で見る行 (選ぶまでは推論した最初の行. 別の結果に移ったら戻す)
  const [artifactRow, setArtifactRow] = useState<number | null>(null)
  // 理由を求める行 (押すまでは無し)
  const [reasonRow, setReasonRow] = useState<number | null>(null)
  // 群分けの結果の表で絞る群 (群の要約の「行を見る」と表の欄で選ぶ. 空は全ての群)
  const [cluster, setCluster] = useState('')
  // 1 行だけを見る行の位置 (群の代表の行の「行を見る」. null は絞らない)
  const [focusRow, setFocusRow] = useState<number | null>(null)
  // 群分けの結果の表で絞る遠さ (群の中心から遠い行の「行を見る」と表の欄で選ぶ. 空は絞らない)
  const [far, setFar] = useState('')
  // 元の実験の判定が赤でも, 承知の上で結論を見ることにした結果 (別の結果に移ったら戻す)
  const [shown, setShown] = useState(false)
  // 前提を変えて試した結論 (どの決め方に対する試しなのかを添える. 決め直して決め方が替われば捨てる)
  const [trial, setTrial] = useState<{ base: string; tried: TrialResult } | null>(null)
  // 1 枚の書き出しを開けなかったか (ポップアップの阻止)
  const [sheetBlocked, setSheetBlocked] = useState(false)
  const [artifactOf, setArtifactOf] = useState(id)
  if (artifactOf !== id) {
    setArtifactOf(id)
    setShown(false)
    setTrial(null)
    setSheetBlocked(false)
    setArtifactRow(null)
    setReasonRow(null)
    setCluster('')
    setFocusRow(null)
    setFar('')
  }
  const navigate = useNavigate()
  const client = useQueryClient()
  const { onProgressChange, onProjectChange, onStageChange } = useStage()
  const result = useQuery({ queryKey: ['results', 'one', id], queryFn: () => api.result(id) })
  // 推論パッケージを消しても結果は残るので, パッケージがあるときだけパッケージへ戻る
  const bundleId = result.data?.bundle_id ?? ''
  const bundle = useQuery({
    queryKey: ['bundles', bundleId],
    queryFn: () => api.bundle(bundleId),
    enabled: !!bundleId,
    retry: false,
  })
  const bundleAlive = bundle.isSuccess
  // 正解と比べていない数値の配列の結果で, 正解に選べる配列 (推論し直すので, パッケージが残るときだけ)
  const truthChoices = useTruthChoices(bundleAlive ? result.data : undefined)
  const remove = useMutation({
    mutationFn: () => api.deleteResult(id),
    onSuccess: () => {
      // 消した結果は取り直さずに外し, 一覧だけを読み直す
      client.removeQueries({ queryKey: ['results', 'one', id] })
      client.invalidateQueries({
        queryKey: ['results'],
        predicate: (query) => query.queryKey[1] !== 'one',
      })
      // 結果の有無は推論の段階の次の 1 手を変えるので, ML-Studio に進みを読み直してもらう
      onProgressChange()
      navigate(bundleAlive ? `/bundles/${result.data?.bundle_id}` : '/results')
    },
  })
  if (result.isPending || result.error) {
    return (
      <PageStatus
        id={id}
        thing="結果"
        error={result.error}
        crumbs={[{ to: '/results', label: '結果' }]}
      />
    )
  }
  const data = result.data
  const summary = data.summary
  const values = summary?.values
  // まとめる列ごとの文 (ML-Inference は先頭の 10 個まで) の前までが全体の文
  // (API が数えた数. 無い前の API では文の数から)
  const overall =
    data.overall_count ?? data.sentences.length - Math.min(summary?.groups?.length ?? 0, 10)
  // 列の出力でない推論パッケージの結果は件数だけ (決め方, 意思決定, 列の重要度は使えない)
  const column = data.column_output !== false
  // 学習済みのモデルの推論パッケージの結果は, 意思決定, たどり直し, 予測誤差の確認を使えない
  const readyModel = data.kind === 'ready'
  // 検索の結果は問いの写真ごとの近い写真 (数えるのは問いの数)
  const search = data.search ?? null
  // ランキングの結果はユーザーごとの上位の品物 (数えるのはユーザーの人数)
  const ranking = data.output_form === 'ranking' && !search
  // 群分けの結果は行ごとの群 (結論は群の要約と学習の群の安定性)
  const grouped = data.output_form === 'cluster'
  // 公開モデルの特徴で音声, 画像, 文を分けた結果の, 件の種類
  const itemKind = data.grouping?.kind
  // 時間の区間の結果は区間ごとの行 (数えるのは件. 結論は区間の数とクラスごとの秒の合計)
  const segmented = data.output_form === SEGMENTS_FORM
  // 音声の結果は 1 件ごとに wav を書く (1 件の出力は配列でなく, 入力と並べて聞く)
  const audio = data.artifacts?.format === 'wav'
  // 数値の配列の結果は 1 件ごとの入力, 正解, 予測, 差を並べて見る
  const arrays = data.output_form === ARRAY_FORM
  // 異常の度合いの結果は行ごとの度合い (結論は度合いの分布と上位の行, 意思決定は人の確認への振り分け)
  const anomaly = anomalySummary(data)
  const triage = triageSummary(data)
  // 効果の結果は行ごとの効果 (結論は効果の分布と上位の行, 意思決定は効果の上位から配る判断)
  const uplift = upliftSummary(data)
  const treat = treatSummary(data)
  // 値段の結果は行ごとの売れた数と弾力性 (結論は弾力性と実験の評価, 意思決定は上限の中で利益が最も大きい値段)
  const priced = priceSummary(data)
  const chosen = priceDecisionSummary(data)
  // 需要の結果は商品ごとの先の期間の需要の分位点 (結論は分位点と実験の評価, 意思決定は水準 τ の分位点から在庫を引いた発注)
  const demand = demandSummary(data)
  const ordered = orderDecisionSummary(data)
  // 頭の 3 行の要約 (判定はバックエンドが決める. 効果の結果は専門の語と表を「くわしく見る」に畳む)
  const brief =
    data.brief && truthChoices
      ? choosableBrief(data.brief, data.truth_metric?.reason)
      : (data.brief ?? null)
  const form = data.artifacts?.form ?? data.output_form ?? ''
  // 予測誤差を種類ごとに分けられる列 (回帰と予測の推論パッケージの, 予測と判断と目的の列を除いた列)
  const target = bundle.data?.description?.target
  const groups = groupColumns(data.task, data.columns ?? [], target, OWN)
  // 1 行の予測の理由 (表と時系列の, 書いた文でないファイルを 1 つ先まで予測した結果)
  // 正解の列が複数の推論パッケージの結果は, 決め直しと理由の操作を使えない (押すとエラーになるので隠す)
  const multi = (bundle.data?.description?.targets?.length ?? 0) > 1
  // 段をつないだ結果は入力のファイルを最後の段の推論パッケージで読み直す操作 (予測誤差の確認, 列の重要度,
  // 行ごとの理由) を使わない (前の段の予測でなく観測の値で計算してしまうため)
  const chain = data.chain ?? null
  const reasonable = rowReasonable(data, bundleAlive) && !multi && !chain
  // 推論パッケージの元の実験の判定. 赤は結論を既定で出さない. 結論の先頭には, この結果の判定と
  // 学習の評価の判定のうち悪い方を 1 行添える
  const verdict = data.experiment_verdict ?? null
  const held = verdict?.level === 'bad' && !shown
  // 結果の画面は結論, 理由, 前提, 詳しくの順 (何を決めたかを先に読み, 細かい数字は開いて見る)
  const amount = data.task === 'regression' || data.task === 'forecasting'
  // 推論のときに決める意思決定 (配る, 値段, 発注, 人の確認に回す) の結果
  const decideKind = !!uplift || !!priced || !!demand || !!anomaly
  // 見出しの下の, この結果で何を決めたかの 1 行
  const lead = uplift
    ? treat
      ? '効果を見積もり、配る相手を決めました。'
      : '行ごとの効果を見積もりました。'
    : priced
      ? chosen
        ? '売れる数の予測をもとに、値段を決めました。'
        : '今の値段で売れる数を予測しました。'
      : demand
        ? ordered
          ? '需要の予測をもとに、発注の数を決めました。'
          : '商品ごとの需要を予測しました。'
        : anomaly
          ? triage
            ? '異常スコアをもとに、人の確認に回す行を決めました。'
            : '行ごとの異常スコアを出しました。'
          : grouped
            ? `${itemKind ? ITEM_WORDS[itemKind].name : '行'}ごとに、最も近いグループを決めました。`
            : ranking
              ? '各ユーザーに、上位のアイテムを並べました。'
              : search
                ? 'クエリの写真ごとに、似た写真を探しました。'
                : segmented
                  ? '音声ごとに、時間の区間を探しました。'
                  : audio
                    ? data.formula
                      ? `「${data.formula.name}」を計算し、音声を書き出しました。`
                      : '音声ごとに、出力の音声を書き出しました。'
                    : arrays
                      ? data.point_shape
                        ? '点群の点ごとに、値を求めました。'
                        : '件ごとに、数値の配列を予測しました。'
                      : !column
                        ? '推論して、行ごとの出力を出しました。'
                        : data.decision
                          ? amount
                            ? '予測をもとに、行ごとの量を決めました。'
                            : '予測をもとに、手を打つ行を決めました。'
                          : amount
                            ? '予測から、行ごとの値を出しました。'
                            : '予測から、行ごとの答えを出しました。'
  const bundleName = bundleLabel(data.bundle?.name, {
    problem: data.problem_info?.name,
    target: data.bundle?.target,
    task: data.task,
  })
  const header = (
    <PageHeader
      // 見出しは結果の名前. 名前が無ければ時刻と「の推論の結果」にする (推論パッケージの名前は
      // パンくずにあり, 結果どうしを見分けるのは名前か時刻のため. 狭い幅で見出しが切れても
      // 時刻が残るよう, 時刻を先に置く)
      title={data.title || `${formatDateTime(data.created_at)} の推論の結果`}
      subtitle={
        !held ? (
          <span className="text-[15px] text-ink-2">{lead}</span>
        ) : (
          <span>
            {data.forecast && '何期も先の予測 · '}
            {/* 名前が無い結果は見出しに時刻があるので, ここには出さない */}
            {data.title && `${formatDateTime(data.created_at)} · `}
            <span className="font-mono" title={data.source ?? undefined}>
              {shortIn(data.source)}
            </span>
          </span>
        )
      }
      breadcrumb={
        <Crumbs
          items={[
            chain
              ? { to: `/chains/${chain.problem_id}`, label: chain.problem }
              : bundleAlive
                ? {
                    to: `/bundles/${data.bundle_id}`,
                    label: bundleName || '推論パッケージ',
                    title: data.bundle?.name ?? undefined,
                  }
                : { to: '/results', label: '結果' },
          ]}
          // 推論パッケージがパンくずに出ないとき (消した後, 段をつないだ結果) は, 名前を小さく添える
          note={!chain && bundleAlive ? undefined : bundleName || undefined}
        />
      }
      actions={
        <>
          <a
            href={api.downloadUrl(id)}
            className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-line bg-surface px-3 text-sm font-medium hover:bg-surface-2"
          >
            <Download className="size-4" aria-hidden />
            CSV
          </a>
          <MoreMenu
            actions={[
              {
                label: '消す',
                danger: true,
                disabled: remove.isPending,
                onSelect: () => window.confirm('この結果を消しますか') && remove.mutate(),
              },
            ]}
          />
        </>
      }
    />
  )
  // 件数のタイル (数える物と, 種類ごとの 4 つ目のタイル)
  const statTiles = summary && (
    <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
      <StatTile
        label={
          search
            ? 'クエリの写真'
            : ranking
              ? 'ユーザー'
              : demand
                ? '商品'
                : segmented || itemKind
                  ? '件'
                  : '行'
        }
        value={summary.rows.toLocaleString()}
      />
      <StatTile
        label={
          search
            ? '並べたクエリ'
            : ranking
              ? '並べたユーザー'
              : grouped
                ? `割り当てた${clusterUnit(itemKind)}の数`
                : anomaly
                  ? '異常スコアを出した行の数'
                  : uplift
                    ? '効果を見積もった行の数'
                    : priced
                      ? '販売数を予測した行の数'
                      : demand
                        ? '需要を予測した商品の数'
                        : segmented
                          ? '推論した件の数'
                          : column
                            ? '予測した行の数'
                            : '推論した行の数'
        }
        value={summary.predicted.toLocaleString()}
      />
      <StatTile
        label={
          search
            ? '並べ不可のクエリ'
            : ranking
              ? '並べ不可のユーザー'
              : grouped
                ? `割り当て不可の${clusterUnit(itemKind)}の数`
                : anomaly
                  ? '異常スコアを出せなかった行の数'
                  : uplift
                    ? '効果を出せなかった行の数'
                    : priced
                      ? '予測できなかった行の数'
                      : demand
                        ? '需要を予測できなかった商品の数'
                        : segmented
                          ? '推論しなかった件の数'
                          : column
                            ? '予測しなかった行の数'
                            : '推論しなかった行の数'
        }
        value={summary.skipped.toLocaleString()}
      />
      {search ? (
        <StatTile
          label="返した件数"
          value={`${search.k} 件`}
          hint={
            search.over_latency === null
              ? '待ち時間の上限なし'
              : `上限を超えたクエリ ${search.over_latency} 枚`
          }
        />
      ) : ranking ? (
        <StatTile label="並べた件数" value={withUnit(summary.k ?? data.ranking?.k, '件')} />
      ) : grouped ? (
        <StatTile
          label={evaluationColumnName('group_stability', 'k')}
          value={withUnit(summary.k ?? data.grouping?.k, '個')}
          hint={
            summary.far
              ? `中心から遠い${clusterUnit(itemKind)} ${summary.far.rows.toLocaleString()} ${clusterUnit(itemKind)}`
              : undefined
          }
        />
      ) : anomaly ? (
        <StatTile
          label="人の確認に回す"
          value={`${triage?.acted ?? 0} 件`}
          hint={triage ? `上限 ${triage.capacity} 件` : '振り分けなし'}
        />
      ) : uplift ? (
        <StatTile
          label="配る"
          value={`${treat?.acted ?? 0} 件`}
          hint={treat ? `上限 ${treat.budget} 件` : '配らない'}
        />
      ) : priced ? (
        <StatTile
          label="値段を変える"
          value={`${chosen?.changed ?? 0} 行`}
          hint={
            chosen ? `上げる ${chosen.raised} 行、下げる ${chosen.lowered} 行` : '値段を決めない'
          }
        />
      ) : demand ? (
        <StatTile
          label="発注する"
          value={`${ordered?.ordered ?? 0} 商品`}
          hint={
            ordered
              ? `発注の数の和 ${formatNumber(ordered.total)}、上限に到達 ${ordered.capped} 商品`
              : '発注の数を決めない'
          }
        />
      ) : segmented ? (
        <StatTile
          label="見つけた区間"
          value={`${(summary.segments ?? 0).toLocaleString()} 個`}
          hint={
            summary.empty == null
              ? undefined
              : `区間が無かった件 ${summary.empty.toLocaleString()} 件`
          }
        />
      ) : audio ? (
        <StatTile
          label="出力の音声"
          value={typeof summary.seconds === 'number' ? `${summary.seconds.toFixed(2)} 秒` : '-'}
          hint={`書き出した wav ${(data.artifacts?.count ?? 0).toLocaleString()} 件`}
        />
      ) : !column ? (
        <StatTile label="出力の形" value={formName(form)} />
      ) : values ? (
        <StatTile
          label="予測の平均"
          value={formatValue(values.mean)}
          hint={`合計 ${formatValue(values.sum)}`}
        />
      ) : (
        <StatTile label="判断の種類" value={(summary.decisions?.length ?? 0).toLocaleString()} />
      )}
    </div>
  )
  // 推論に渡したデータの注意 (何期先の予測か, 推論に使わなかった列) は, どの並びの結果にも出す. 結論を
  // 出す並びでは, 結果に関わらない「推論に使わなかった列」を前提の下の補足に畳む
  const noticeProps = {
    horizon: data.horizon,
    freq: data.ahead?.freq,
    unused: data.unused_columns,
    checked: data.unused_checked,
    chained: data.chain != null,
    copied: copiedRows(data),
    columns: data.columns ?? [],
  }
  const inputNotices = <InputNotices {...noticeProps} />
  if (held) {
    return (
      <>
        {header}
        <ResultTitleField key={data.id} result={data} />
        {remove.error && <ErrorBox error={remove.error} />}
        <div className="flex flex-col gap-4">
          <OutputNotices
            target={data.target_info}
            warnings={data.pretrained_warnings}
            unit={data.unit_note}
          />
          <WeightLicenses licenses={data.licenses} />
          {inputNotices}
          <HeldConclusion verdict={verdict} onShow={() => setShown(true)} />
        </div>
      </>
    )
  }
  // 前提を変えて試した結論 (今の決め方に対する試しだけ使う)
  const baseKey = JSON.stringify(data.decision?.decision ?? null)
  const trialOf = trial && trial.base === baseKey ? trial.tried : null
  const tried = trialOf?.decision ?? null
  // 結論の型が最新の答えなら, 結論の頭は最新の行の答え (試している間は試した決め方での答え)
  const latest = trialOf ? (trialOf.latest ?? null) : (brief?.latest ?? null)
  // 正解の列が複数の結果は予測した列を並べる (要約の平均は最初の列だけの値のため)
  const targets = bundle.data?.description?.targets ?? []
  // (最新の答えの結論は正解の列が複数でも列ごとの予測を並べた答えになる)
  const sentence = latest
    ? latest.text
    : multi
      ? `${(summary?.predicted ?? 0).toLocaleString()} 件で、${joinWords(targets.join('、'), 'を予測した')}`
      : (conclusionSentence(tried ?? data.decision, brief, data.problem_terms) ??
        data.sentences[0] ??
        null)
  // 理由の箇条 (試している間は, 推論した全体の集計を試した決め方で数え直す)
  const basePoints = brief ? reasonPoints(brief) : []
  const reasons = brief
    ? triedPoints(
        basePoints,
        tried && latest ? conclusionSentence(tried, null, data.problem_terms) : null,
      )
    : []
  // 試している間は, 判定の印と箇条がどの前提の数かを箇条の上で断る (先頭の集計だけは数え直している)
  // triedPoints は数え直したときだけ先頭の箇条を替えるので, 先頭が元と違えば数え直している
  const replacedFirst = reasons[0] !== basePoints[0]
  const reasonsNote = triedReasonsNote(
    tried !== null,
    replacedFirst,
    false,
    brief ? verdictName(briefLevel(brief)) : null,
    reasons[0],
  )
  // 推論のときに先の行を足したら, 件数が渡したファイルより多い理由を添える
  const added = data.ahead?.added ?? 0
  // 音の一部だけから答えたことや, 学習した値の範囲の外の行があることは答えを信じてよいかに関わるので,
  // 補足の先頭で伝える
  const given = data.given_note ?? ''
  const note = latest
    ? `${given}${latest.note}`
    : multi
      ? `${given}${addedNote(added)}列ごとの予測は「詳しく見る」の表にある。`
      : conclusionNote(
          tried ?? data.decision,
          brief,
          tried !== null,
          data.problem_terms,
          added,
          given,
        )
  // 正解の列と比べた行動の数 (試している間は試した決め方で数え直した数. 最新の答えの結論は,
  // 結論の頭が全体の数でないので出さない)
  const actions = tried ? (trialOf?.actions ?? null) : (data.check?.actions ?? null)
  const counted =
    multi || latest ? null : actionCountText(tried ?? data.decision, actions, data.problem_terms)
  // 理由のカードの先頭の, 問題の設定の成功の基準と比べる相手. 段をつないだ結果は基準の文と答え合わせの
  // 損を並べる (比べる相手は 1 つ目の段のものなので出さない). 正解の列が複数の結果は比べる相手が列ごとに
  // あり, 結論の全体と並べられないので出さない
  const criteria = multi
    ? []
    : chain
      ? chainCriteriaLines({
          success: data.problem_info?.success,
          // 試している間の損は動かす前の前提の数なので, 基準の文だけを出す (損は断りの下の箇条に残す)
          tally: tried ? null : data.ahead_tally,
          words: aheadWords(data),
          lossUnit: data.problem_terms?.loss_unit,
        })
      : criteriaLines({
          success: data.problem_info?.success,
          baseline: data.problem_info?.baseline,
          decided: latest ? null : (tried ?? data.decision),
          actions: latest ? null : actions,
          check: data.check,
          loss: data.ahead_tally?.loss ?? null,
          terms: data.problem_terms,
        })
  // 前提のカードは意思決定を選べる結果 (2 つの種類の分類と, 量) か, 意思決定のある結果だけ
  const openDecision = () => {
    // 決め直しの欄は前提のカードと同じ ② 調整する欄の中にあるので, 移るだけ
    const card = document.getElementById('result-decision')
    if (!card) return
    card.scrollIntoView({ block: 'start' })
    card.focus()
  }
  // 行の表の「見る」で, 選んだ件のカードへ移る. カードは表よりずっと上の結論の下にあるので, 件の番号の
  // 欄だけでなくカードの頭から見せる (件の番号の欄に focus を置き, 続けてほかの件も選べるようにする)
  const viewMade = (row: number) => {
    setArtifactRow(row)
    document.getElementById('result-made')?.scrollIntoView({ block: 'start' })
    document.getElementById('artifact-row')?.focus({ preventScroll: true })
  }
  // 「この結果: 失敗」の結論は弱めて見せる (枠を赤にし, 理由をカードに入れ, 結論の文は参考として小さく).
  // 学習の評価が赤 (下回る) の結果は承知の上で結論を見ると決めた後なので, 今の並びで出す
  const weak = brief?.verdict === 'unreliable' && verdict?.level !== 'bad'
  // 比べる数に答え合わせの損を出したときは, 同じ数を言う箇条を外す (2 回出さないため)
  const lossShown = criteria.some((line) => line.startsWith(LOSS_LINE_HEAD))
  const lossless = reasons.filter((point) => !(lossShown && point.startsWith(LOSS_POINT_HEAD)))
  // 「この結果: 注意」と「この結果: 判定できない」の印の下の, 何に注意するかの文. 続きの文が全て下の理由の欄に出る箇条に
  // あれば, 頭の 1 文だけを出し, 続きは理由の欄で読む (同じ説明を 2 か所に出さないため).
  // 箇条は損の箇条を外し, 箇条どうしの重なりを除いた後のもので見る (続きの文を消さないため)
  const caution = shortCaution(cautionText(brief), distinctPoints(lossless), cutSentences(lossless))
  // 注意の文と同じ文と, 箇条どうしで重なる文も外す. 注意の文は頭の 1 文に削っても, 頭の文しか
  // 外さないので, 続きの文は箇条に残る
  // 上の注意の欄に出している, 予測の値の単位の断りも外す
  const shownReasons = distinctPoints(lossless, caution ? [caution.text] : []).filter(
    (point) => point !== data.unit_note?.text,
  )
  // 理由の欄を出すか (失敗の結論は理由を結論のカードの中に出す)
  const reasonsShown = !!brief && !weak && (shownReasons.length > 0 || criteria.length > 0)
  // 「詳しく」の行の表の項目の名前
  const rowsHeading = ranking
    ? '並べたアイテム'
    : grouped
      ? `グループに割り当てた${clusterUnit(itemKind)}`
      : data.output_form === 'table' && data.table_columns
        ? tableTitle(data)
        : segmented
          ? '時間の区間の表'
          : audio
            ? '1 件ごとの音声と予測の表'
            : column
              ? '予測と判断の表'
              : arrays
                ? '件の一覧'
                : '予測の表'
  // 行の表の項目の件数 (ランキングはユーザー, 検索はクエリの写真を数える)
  const rowsTotal = (summary?.rows ?? 0).toLocaleString()
  // (時間の区間は 1 行が 1 つの区間なので, 件の数と区間の数を並べる)
  const rowsCount = ranking
    ? `ユーザー ${rowsTotal} 人`
    : search
      ? `クエリ ${rowsTotal} 枚`
      : segmented
        ? `${rowsTotal} 件、区間 ${(summary?.segments ?? 0).toLocaleString()} 個`
        : `${rowsTotal} 件`
  // 「詳しく」の行の表を開いてそこへ移る (グループの要約の「行を見る」)
  const openRows = () => {
    const more = document.getElementById('more-rows')
    if (more instanceof HTMLDetailsElement) more.open = true
    document.getElementById('result-rows')?.scrollIntoView({ block: 'start' })
  }
  const decidable = decideKind
    ? !!data.decision || bundleAlive
    : column &&
      !readyModel &&
      (!!data.decision || (!multi && (amount || (data.classes?.length ?? 0) === 2)))
  // 先頭だけに書かせた言語モデルの結果から, 全ての件に書かせるときのファイルと文の列
  const askedState: AskedState = {
    source: data.source ?? '',
    column: data.options?.text_column ?? null,
  }
  // 前提を変えて試せるのは決めた意思決定を持つ列の出力の結果 (推論のときに決める型は推論パッケージの画面で)
  const trialRows = Number(data.summary?.rows ?? 0)
  const trialSet =
    !decideKind && decidable && bundleAlive && data.decision
      ? trialFields(data.decision.decision, trialRows, data.problem_terms)
      : []
  // 問題の設定で意思決定しないと答えたか損得を聞かない課題で, この結果にも意思決定が無い
  const noDecision = data.problem_info?.decision === 'none' && !data.decision
  // 作る課題と知る課題には損得を聞いていないので, 「しないと答えました」とは出さない
  const unasked = ['build', 'learn'].includes(data.problem_info?.kind ?? '')
  const noDecisionProblem = data.problem_info?.id
  // 推論のときに決める意思決定は推論パッケージの画面で前提を変えて推論し直す
  const premise = decideKind
    ? {
        tiles: kindPremiseTiles(data.decision),
        // 判断の欄は推論パッケージの画面の ② 調整する欄にあるので, 開いて移る
        onTry: bundleAlive
          ? () => navigate(`/bundles/${data.bundle_id}`, { state: { open: 'adjust' } })
          : undefined,
        idle: uplift
          ? `まだ決めていません。${decisionFieldName('treat', 'budget')}を書いて推論すると、配る相手を選びます。`
          : priced
            ? `まだ決めていません。${decisionFieldName('price', 'candidates')}を書いて推論すると、値段を選びます。`
            : anomaly
              ? `まだ決めていません。${decisionFieldName('triage', 'capacity')}を書いて推論すると、回す行を選びます。`
              : 'まだ決めていません。足りない時と余った時の損を書いて推論すると、発注の数を決めます。',
      }
    : {
        tiles: data.decision ? premiseTiles(data.decision.decision, data.problem_terms) : null,
        // 意思決定しないと答えた問題は前提を決めて試すボタンを出さない (損を書くよう勧めないため)
        onTry: noDecision ? undefined : openDecision,
        // 問題の設定で意思決定しないと答えた問題は, 損を書くよう勧めずに答えのとおりに出す
        idle: noDecision
          ? unasked
            ? 'この課題では行動を決めません。予測をそのまま使います。'
            : '問題の設定で、意思決定はしないと答えました。予測を見て人が決めます。'
          : amount
            ? 'まだ決めていません。足りない時と余った時の損を書くと、行ごとの量を決めます。'
            : undefined,
        // 損得で決めたいときは問題の設定で型か課題の種類を選び直す. 問題の設定の段階へは,
        // 右の補足の欄の「この問題」と同じく ML-Studio の下で保存場所の問題なら移れる
        reselect: noDecision
          ? {
              unasked,
              onOpen:
                onStageChange !== undefined && noDecisionProblem
                  ? () => {
                      onProjectChange(noDecisionProblem)
                      onStageChange('problem')
                    }
                  : undefined,
            }
          : null,
      }
  // 結論と根拠と前提を, 印刷用の 1 枚の HTML にして新しいタブで開く (開けなければ通知する)
  const writeSheet = () => {
    const red = verdict?.level === 'bad' || brief?.verdict === 'unreliable'
    const opened = openSheet(
      buildSheet({
        // 題に問題の名前を書き, その下に決めること, 作りたいもの, 知りたいことのどれかを書く
        // (人に見せる 1 枚で, 何の結論かが分かるように)
        name: data.problem_info?.name ?? data.bundle?.name ?? '結果',
        aim: sheetAim(data.problem_info),
        createdAt: formatTime(data.created_at),
        // 学習の評価が赤なのに「この結果: 良い」と出ると食い違うため, 学習の評価の名前でラベルを付ける
        verdictLabel:
          verdict?.level === 'bad' && brief?.verdict !== 'unreliable'
            ? `学習の評価: ${levelBadge('bad')}`
            : brief
              ? `${verdictName(briefLevel(brief))}${brief.title ? ` (${brief.title})` : ''}`
              : null,
        red,
        trainingLines:
          verdict?.level === 'bad'
            ? [`学習の評価: ${verdict.title}`, ...(verdict.text ? [verdict.text] : [])]
            : [],
        sentence,
        note,
        tried: tried !== null,
        reasons: distinctPoints(reasons),
        reasonsNote: triedReasonsNote(tried !== null, replacedFirst, true, null, reasons[0]),
        premise: premise.tiles ?? [],
        triedPremise: tried ? premiseTiles(tried.decision, data.problem_terms) : null,
        // 学習済みの重みのライセンスとクレジット (結論を渡された人が, 使ってよいかを決められるように)
        licenses: licenseViews(data.licenses),
      }),
    )
    setSheetBlocked(!opened)
  }
  // 結論のカード (段をつないだ結果で失敗のときは, 「最終の答え」より上に置く)
  const conclusionCard = sentence && (
    <ConclusionCard
      verdict={brief?.verdict ?? null}
      level={brief ? briefLevel(brief) : null}
      sentence={sentence}
      note={note}
      counted={counted}
      tried={tried !== null}
      caution={
        // 頭の 1 文に削ったのに理由の欄が無ければ, 削らずに全文を出す
        caution && (caution.short && !reasonsShown ? cautionText(brief) : caution.text)
      }
      cautionMore={
        caution?.short && reasonsShown && brief
          ? `詳しい理由は下の「${reasonsHeading(briefLevel(brief))}」にあります。`
          : null
      }
      hint={
        multi || latest || !data.problem_info?.id
          ? null
          : termsHint(tried ?? data.decision, data.problem_terms, tried !== null)
      }
      weak={weak}
      title={brief?.title ?? null}
    >
      {weak && <ReasonsBody points={shownReasons} criteria={criteria} note={reasonsNote} />}
    </ConclusionCard>
  )
  // 作ったもの (画像, 音声, 塗り分け, 点群) は, 見るか聞くかして使えるかを決めるので, 結論のすぐ下に
  // たたまずに出す. ベクトルは数の並びで, 見て決めるものではないので, 行の表と一緒にたたむ
  const looked = data.artifacts?.form !== 'vector'
  // 1 件も推論できなければ, 選べる件が無いのでカードを出さない
  const nothing = summary?.predicted === 0
  const made = nothing ? null : audio ? (
    <div className="flex min-w-0 flex-col gap-4">
      <RecordingCard key={data.id} result={data} />
      <AudioCard result={data} row={artifactRow} onRow={setArtifactRow} />
    </div>
  ) : (
    data.artifacts &&
    !arrays && (
      <ArtifactCard
        result={data}
        row={artifactRow}
        onRow={setArtifactRow}
        names={maskNames(bundle.data?.description)}
        note={
          bundle.data?.description?.items?.restore === 'shift'
            ? '点は元の座標 (正規化の平行移動を戻した、撮影の世界の座標)'
            : null
        }
      />
    )
  )
  const madeCard = made && (
    <div id="result-made" className="scroll-mt-4">
      {made}
    </div>
  )
  // 結論が選んだ行の一覧は結論のカード (と差が小さい列の 1 行) のすぐ下に開かずに出す
  // (誰に何をするかが一番知りたいことのため).
  // 当てにできない結論 (失敗) は一覧を先に読ませないよう ③ 詳しく見る欄に置く
  const chosenShown = !!sentence && !tried && !latest
  // 差が小さい列の 1 行は幅によらず結論のカードの次にも出す (補足の欄は ③ 詳しく見る欄にたたむため)
  const conclusionBlock = conclusionCard && (
    <>
      {conclusionCard}
      <SmallColumnsNote verdict={verdict} />
      {chosenShown && !weak && <ChosenRowsCard result={data} />}
    </>
  )
  // ② 調整する欄で変えた項目の数 (名前を付けたか, 前提を変えて試しているか)
  const changed = [!!data.title, tried !== null].filter(Boolean).length
  return (
    <>
      {header}
      {remove.error && <ErrorBox error={remove.error} />}
      {/* ① 決める欄: 結論と理由. 結論の決め方と前提は ② 調整する欄に, 表と補足の欄は ③ 詳しく見る欄に
          たたむ (何を決めたかを先に読み, 細かい数字と道具は要るときに開く) */}
      <div className="flex min-w-0 flex-col gap-4">
        <OutputNotices
          target={data.target_info}
          warnings={data.pretrained_warnings}
          unit={data.unit_note}
        />
        <WeightLicenses licenses={data.licenses} />
        <InputNotices {...noticeProps} part="top" />
        {/* 段をつないだ結果の失敗の結論は「最終の答え」より上に出す (当てにならない答えを先に読ませないため) */}
        {weak && chain && conclusionBlock}
        {chain && <ChainCard result={data} chain={chain} />}
        {/* 要約が無い結果は判定の注意を今の 1 行で */}
        {!brief && <VerdictCaution brief={brief} verdict={verdict} />}
        {!(weak && chain) && conclusionBlock}
        {looked && madeCard}
        {/* グループの代表の音声, 画像, 文も, 聞くか見るか読むかしてどんなグループかを決めるので, 同じ所に出す */}
        {itemKind && !nothing && <RepresentativesCard key={`items:${data.id}`} result={data} />}
        {(data.formula || data.step_values) && !nothing && (
          <FormulaValuesTable result={data} all={rowsHeading} />
        )}
        {data.graph_pictures && !nothing && (
          <GraphPicturesCard key={`graphs:${data.id}`} result={data} />
        )}
        <WrittenTextsCard
          key={data.id}
          result={data}
          onAll={
            bundleAlive
              ? () => navigate(`/bundles/${data.bundle_id}`, { state: { asked: askedState } })
              : undefined
          }
        />
        {reasonsShown && brief && (
          <ReasonsCard
            heading={reasonsHeading(briefLevel(brief))}
            points={shownReasons}
            criteria={criteria}
            note={reasonsNote}
          />
        )}
        {truthChoices && (
          <TruthChoiceCard key={`truth:${data.id}`} result={data} choices={truthChoices} />
        )}
        {/* 数値の配列はどこがどれだけ外れたかを図で見て決めるので, 理由のすぐ下にたたまずに出す */}
        {arrays && !nothing && (
          <div id="result-made" className="scroll-mt-4">
            {data.point_shape ? (
              <PointAnswersCard
                key={data.id}
                result={data}
                row={artifactRow}
                onRow={setArtifactRow}
              />
            ) : (
              <ArrayCard
                key={data.id}
                result={data}
                row={artifactRow}
                onRow={setArtifactRow}
                explained={
                  !!truthChoices ||
                  shownReasons.some((point) => point.startsWith(data.truth_metric?.reason ?? '\n'))
                }
              />
            )}
          </div>
        )}
        {/* 答え合わせの数は結論と理由の後に置く (狭い幅でも, 最初の画面で結論を読めるようにするため) */}
        {!chain && <AheadCheck result={data} framed />}
        {/* 書き出しは理由を読んだ後に置く (理由より先に, 書き出す操作が目に入らないように) */}
        {sentence && (
          <div>
            <Button icon={Printer} onClick={writeSheet}>
              1 枚に書き出す
            </Button>
            {sheetBlocked && (
              <p role="alert" className="mt-2 text-[15px] text-critical-text">
                新しいタブを開けませんでした。ブラウザーのポップアップの設定を確認してください。
              </p>
            )}
          </div>
        )}
        {!data.decision && data.problem_guard && <GuardPendingCard guard={data.problem_guard} />}
        {/* ② 調整する欄 */}
        <Fold title="調整する" summary={changed > 0 ? `${changed} 項目を変えた` : '既定のまま'}>
          <div className="flex min-w-0 flex-col gap-4">
            <ResultTitleField key={data.id} result={data} />
            {decidable && (
              <PremiseCard
                tiles={premise.tiles}
                onTry={premise.onTry}
                idle={premise.idle}
                reselect={'reselect' in premise ? premise.reselect : null}
              />
            )}
            {data.decision && trialSet.length > 0 && (
              <TrialCard
                key={`trial:${data.id}:${baseKey}`}
                resultId={data.id}
                decision={data.decision.decision}
                fields={trialSet}
                problemId={data.problem_info?.id}
                before={{
                  tally: data.ahead_tally ?? null,
                  acting: data.decision.summary.acting,
                  words: aheadWords(data),
                }}
                onTrial={(tried) => setTrial(tried ? { base: baseKey, tried } : null)}
              />
            )}
            {column && !readyModel && !multi && (
              <div id="result-decision" tabIndex={-1} className="scroll-mt-4 outline-none">
                <DecisionCard
                  key={`decision:${JSON.stringify(data.decision?.decision ?? null)}`}
                  result={data}
                  bundleAlive={bundleAlive}
                />
              </div>
            )}
            {column && !multi && (
              <ConcludeCard key={`conclude:${JSON.stringify(data.rules ?? {})}`} result={data} />
            )}
          </div>
        </Fold>
        {/* ③ 詳しく見る欄. 本文の幅が広ければ, 表の欄と補足の欄を 2 列に並べる (ML-Studio の中では本文が狭いため,
            画面の幅でなく本文の幅で決める). 補足の欄は, 折り返さない札 (学習の評価の判定など) が収まるまで広げる */}
        <Fold title="詳しく見る">
          <div className="@container">
            <div className="grid items-start gap-x-6 gap-y-4 @min-[52.75rem]:grid-cols-[minmax(0,1fr)_minmax(16.25rem,min-content)]">
              <div className="flex min-w-0 flex-col gap-4">
                {chosenShown && weak && <ChosenRowsCard result={data} />}
                <InputNotices {...noticeProps} part="unused" />
                <MoreCard>
                  <MoreItem
                    summary={uplift ? '効果の内訳' : grouped ? 'グループの内訳' : '予測の内訳'}
                  >
                    <ul className="flex flex-col gap-1 text-[15px]">
                      {data.sentences.slice(0, overall).map((sentence) => (
                        <li key={sentence}>{sentence}</li>
                      ))}
                    </ul>
                    {overall < data.sentences.length && (
                      <details className="text-sm text-ink-2">
                        <summary className="cursor-pointer">
                          {data.rules?.group_by} ごとの文
                        </summary>
                        <ul className="mt-1 flex flex-col gap-0.5">
                          {data.sentences.slice(overall).map((sentence) => (
                            <li key={sentence}>{sentence}</li>
                          ))}
                        </ul>
                      </details>
                    )}
                    {uplift && (
                      <UpliftTerms
                        outcome={uplift.outcome}
                        k={resultK(data, uplift)}
                        learner={data.uplift?.learner}
                      />
                    )}
                    {priced && <PriceTerms cost={priced.cost} step={data.price?.step} />}
                    {demand && <DemandTerms horizon={demand.horizon} stock={demand.stock} />}
                    {summary && <DecisionBars counts={summary} />}
                    {readyModel && <p className="text-sm text-ink-2">{READY_UNSUPPORTED}</p>}
                  </MoreItem>
                  {uplift && (
                    <MoreItem summary="効果の分布と配る行">
                      <UpliftCards result={data} summary={uplift} />
                    </MoreItem>
                  )}
                  {priced && (
                    <MoreItem summary="選んだ値段と評価">
                      <PriceCards result={data} summary={priced} />
                    </MoreItem>
                  )}
                  {demand && (
                    <MoreItem summary="発注の数と評価">
                      <DemandCards result={data} summary={demand} />
                    </MoreItem>
                  )}
                  {anomaly && (
                    <MoreItem summary="異常スコアと人の確認">
                      <AnomalyCards result={data} summary={anomaly} />
                    </MoreItem>
                  )}
                  {ranking && (
                    <MoreItem summary="並べ方と評価">
                      <p className="text-sm text-ink-2">{RANK_UNSUPPORTED}</p>
                      <RankingCard result={data} />
                    </MoreItem>
                  )}
                  {search && (
                    <MoreItem summary="似た写真と評価">
                      <p className="text-sm text-ink-2">{SEARCH_UNSUPPORTED}</p>
                      <SearchCards result={data} search={search} />
                    </MoreItem>
                  )}
                  {segmented && (
                    <MoreItem summary="クラスごとの区間">
                      <SegmentsCard result={data} />
                    </MoreItem>
                  )}
                  {grouped && (
                    <MoreItem summary={itemKind ? 'グループの要約' : 'グループの要約と代表の行'}>
                      <p className="text-sm text-ink-2">
                        {clusterUnsupported(clusterUnit(itemKind))}
                      </p>
                      <ClusterCards
                        result={data}
                        onPick={(group) => {
                          // グループの全ての行を見るので, 遠さの絞りも外す
                          setCluster(String(group))
                          setFar('')
                          setFocusRow(null)
                          openRows()
                        }}
                        onPickRow={(row, group) => {
                          // 代表の行は遠い行とは限らないので, 遠さの絞りも外す
                          setCluster(String(group))
                          setFar('')
                          setFocusRow(row)
                          openRows()
                        }}
                        onPickFar={(group) => {
                          setCluster(String(group))
                          setFar('true')
                          setFocusRow(null)
                          openRows()
                        }}
                      />
                    </MoreItem>
                  )}
                  <MoreItem id="more-rows" summary={`${rowsHeading} (${rowsCount})`}>
                    {multi && <p className="text-[15px] text-ink-2">{MULTI_NOTE}</p>}
                    {!looked && madeCard}
                    {reasonable && (
                      <RowReasonCard result={data} row={reasonRow} onRow={setReasonRow} />
                    )}
                    <div id="result-rows" className="scroll-mt-4">
                      <RowsTable
                        key={`rows:${JSON.stringify(data.rules ?? {})}:${JSON.stringify(data.decision?.decision ?? null)}`}
                        result={data}
                        rulesShown={column && !multi}
                        tried={tried !== null}
                        onView={data.artifacts ? viewMade : undefined}
                        onReason={reasonable ? setReasonRow : undefined}
                        cluster={cluster}
                        onCluster={
                          grouped
                            ? (group) => {
                                setCluster(group)
                                setFocusRow(null)
                              }
                            : undefined
                        }
                        far={far}
                        onFar={
                          grouped
                            ? (value) => {
                                setFar(value)
                                setFocusRow(null)
                              }
                            : undefined
                        }
                        focus={grouped ? focusRow : null}
                        onFocus={grouped ? setFocusRow : undefined}
                      />
                    </div>
                  </MoreItem>
                  {brief?.measures && brief.measures.length > 0 ? (
                    <MoreItem summary="測った数">
                      {/* どの数も, 何件のどのデータで測ったかを添える. 判定に使った数を先に */}
                      <ul className="flex flex-col gap-2 text-[15px]">
                        {brief.measures.map((measure) => (
                          <li key={measure.text} data-role={measure.role}>
                            {measure.role === 'basis' && (
                              <span className="mr-2 font-medium">判定に使った数:</span>
                            )}
                            {measure.text}
                          </li>
                        ))}
                      </ul>
                      {verdict?.chance && <p className="text-sm text-ink-2">{verdict.chance}</p>}
                      {verdict?.reason && <p className="text-sm text-ink-2">{verdict.reason}</p>}
                      <p className="text-sm text-ink-2">{brief.next}</p>
                    </MoreItem>
                  ) : (
                    (verdict || brief) && (
                      <MoreItem summary="学習の評価の数字">
                        {verdict && (
                          <div className="flex flex-col gap-1 text-[15px]">
                            <p className="font-medium">学習の評価: {verdict.title}</p>
                            {verdict.text && <p>{verdict.text}</p>}
                            {columnTexts(verdict).map((text) => (
                              <p key={text} className="text-sm">
                                {text}
                              </p>
                            ))}
                            {verdict.chance && (
                              <p className="text-sm text-ink-2">{verdict.chance}</p>
                            )}
                            {verdict.reason && (
                              <p className="text-sm text-ink-2">{verdict.reason}</p>
                            )}
                          </div>
                        )}
                        {brief && <p className="text-[15px]">{brief.reason}</p>}
                        {brief && <p className="text-sm text-ink-2">{brief.next}</p>}
                      </MoreItem>
                    )
                  )}
                  {column && !readyModel && !multi && !chain && (
                    <MoreItem summary="予測誤差の確認">
                      <RemeasureCard
                        key={`remeasure:${data.id}`}
                        result={data}
                        bundleAlive={bundleAlive}
                        forecastable={!!bundle.data?.description?.forecastable}
                        groupColumns={groups}
                      />
                    </MoreItem>
                  )}
                  <MoreItem summary={column ? '件数と列ごとの数字' : '件数'}>
                    {statTiles}
                    {column && <GroupTable result={data} />}
                    {column && !data.split && !multi && !chain && (
                      <ExplainCard result={data} bundleAlive={bundleAlive} />
                    )}
                  </MoreItem>
                </MoreCard>
              </div>
              <div className="min-w-0">
                <ResultSide
                  data={data}
                  verdict={verdict}
                  bundleAlive={bundleAlive}
                  source={shortIn(data.source)}
                />
              </div>
            </div>
          </div>
        </Fold>
      </div>
    </>
  )
}
