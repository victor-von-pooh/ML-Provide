import { bundleLabel, monitorLabel } from '../../lib/headings'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Play, Undo2 } from 'lucide-react'
import { type ReactNode, useCallback, useEffect, useState } from 'react'
import { useLocation, useNavigate, useParams } from 'react-router'

import { useApi } from '../../api/client'
import type {
  Bundle,
  Description,
  GroupExtract,
  LinkedProblem,
  ShapeOptions,
  UncertaintySummary,
} from '../../api/types'
import { PathField } from '../../components/PathPicker'
import {
  Button,
  Card,
  ErrorBox,
  FieldError,
  Fold,
  MoreMenu,
  PageHeader,
} from '../../components/common'
import { describedBy } from '../../components/common-utils'
import { Crumbs, FieldProblems, PageStatus } from '../../components/ui'
import { SEED_RANGE_PROBLEM, SHORT_SOURCE_LABELS } from '../../lib/bundleForm'
import { ANOMALY_UNSUPPORTED, capacityProblem, MAX_CAPACITY, normalText } from '../../lib/anomaly'
import {
  CLUSTER_NO_PROBLEM,
  clusterName,
  clusterUnit,
  clusterUnsupported,
  FEATURE_CLUSTER_NO_PROBLEM,
  groupInput,
  hasStability,
  ITEM_WORDS,
  quantileText,
  READY_CLUSTER_NO_PROBLEM,
} from '../../lib/clusters'
import {
  budgetProblem,
  MAX_BUDGET,
  distributionText,
  effectText,
  GROUPS_TEXT,
  learnerText,
  modelText,
  outcomeText,
  PREMISE_TEXT,
  topText,
  UPLIFT_UNSUPPORTED,
} from '../../lib/uplift'
import {
  candidatesInput,
  candidatesText,
  CHANGE_TEXT,
  changeText,
  costText,
  CURRENT_LABELS,
  elasticityText,
  limitText,
  MAX_CANDIDATES,
  maxChangeText,
  outsideCandidates,
  parseCandidates,
  parseMaxChange,
  PRICE_TEXT,
  priceUnsupportedText,
  UNITS_TEXT,
} from '../../lib/price'
import {
  baselineText,
  DEMAND_UNSUPPORTED,
  demandText,
  HOLDING_TEXT,
  levelsText,
  levelText,
  MAX_ORDER_TEXT,
  outsideLevel,
  parseCost,
  parseMaxOrder,
  QUANTILE_TEXT,
  SHORTAGE_TEXT,
  stockText,
  tauOf,
} from '../../lib/demand'
import { formatNumber, formatValue } from '../../lib/format'
import {
  decisionFieldName,
  entryName,
  evaluationColumnName,
  formName,
  kindName,
  metricName,
  optionName,
  plainDecisionFieldName,
  scoreName,
  splitName,
  taskName,
} from '../../lib/labels'
import { fromDecisionForm, toDecisionForm, type DecisionForm } from '../../lib/decision'
import { isColumnOutput, optionsText, PREPARE_LABELS, sourceLabel } from '../../lib/outputs'
import {
  MAX_RANK_K,
  RANK_NO_PROBLEM,
  RANK_UNSUPPORTED,
  rankColumnsText,
  rankKProblem,
  rankUsers,
  reactionRuleText,
} from '../../lib/ranking'
import { decisionSourceText, linkedDecision } from '../../lib/problemDecision'
import { classesText, licenseAlert, preprocessText, READY_UNSUPPORTED } from '../../lib/ready'
import { WeightLicenses } from './WeightLicenses'
import { fromForm, toForm, withCleared, type RulesForm } from '../../lib/rules'
import { pointOptions, pointRange } from '../../lib/points'
import {
  columnsProblem,
  isArrayFile,
  takeOptions,
  takeText,
  takenValues,
  takesHint,
  takesLabel,
} from '../../lib/takes'
import type { AskedState } from '../../lib/askedTexts'
import { besideHint, besideLabel } from '../../lib/beside'
import { pairHint, pairLabel, sideHint, sideLabel } from '../../lib/given-side'
import { givenHint, givenLabel } from '../../lib/given-table'
import { graphHint, graphLabel, graphTables } from '../../lib/graph-tables'
import { filesHint, filesLabel, fileText, takenFiles } from '../../lib/takeFiles'
import { problemIds } from '../../lib/problems'
import { SEGMENTS_FORM, SEGMENTS_UNSUPPORTED } from '../../lib/segments'
import { ARRAY_FORM, arraySourceHint, arrayUnsupported, isUncompared } from '../../lib/arrays'
import { AUDIO_FORM, audioUnsupported } from '../../lib/audio'
import { sideKind } from '../../lib/sideBySide'
import { AnomalyEvaluationsTable } from '../results/AnomalyCards'
import { UpliftEvaluationsView } from '../results/UpliftCards'
import { PriceEvaluationsView, PriceTerms } from '../results/PriceCards'
import { DemandEvaluationsView, DemandTerms } from '../results/DemandCards'
import {
  ClusterStabilityView,
  ClusterSummaryTable,
  ComparedSetsView,
} from '../results/ClusterCards'
import { CompareResultsCard, MAX_COMPARE } from '../results/CompareResultsCard'
import { DecisionEditor } from '../results/DecisionEditor'
import { RulesEditor } from '../results/RulesEditor'
import { SideBySideCard } from '../sideBySide/SideBySideCard'
import { ArrayPicks } from './ArrayPicks'
import { AskCard } from './AskCard'
import { FormulaValuesCard } from './FormulaValuesCard'
import { GivenExample } from './GivenExample'
import { GraphTables } from './GraphTables'
import { OutputNotices, OutputView } from './OutputView'
import { PointsFields } from './PointsFields'
import { TakesFields } from './TakesFields'
import { STAGE_NAMES, useStage } from '../../lib/stage'
import { ReadingPanel } from '../reading/ReadingPanel'
import { belongsToProject, chosenProblem } from '../../lib/bundleScope'
import { ProblemCard } from './ProblemCard'
import { useShortPath } from '../../lib/useShortPath'

/** 推論パッケージでの評価の指標の名前 (IoU は背景を除くクラスの平均で数えるので添える) */
function checkMetricName(metric: string): string {
  return metric === 'iou' ? `${metricName(metric)} (背景を除くクラスの平均)` : metricName(metric)
}

/** 説明の 1 行 */
function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid grid-cols-[9rem_1fr] gap-2 py-1">
      <dt className="text-ink-3">{label}</dt>
      <dd className="min-w-0 break-words">{children}</dd>
    </div>
  )
}

/** バージョン 2 のデータセットの推論パッケージ (バージョン 4) の 1 件の扱い */
function ItemsRows({ items }: { items: NonNullable<Description['items']> }) {
  const kind = items.input_kind ?? ''
  const options = Object.entries(items.options)
  return (
    <>
      <Row label="データ">バージョン 2 のデータセット (ファイルの組)</Row>
      <Row label="1 件の扱い">
        <span className="font-mono text-xs">{items.input}</span> ({entryName(kind)}) →{' '}
        {PREPARE_LABELS[items.prepare] ?? items.prepare}
        {options.length > 0 && (
          <span className="font-mono text-xs">
            {' '}
            ({options.map(([key, value]) => `${key}: ${String(value)}`).join(', ')})
          </span>
        )}
      </Row>
      {items.target && (
        <Row label="正解の項目">
          <span className="font-mono text-xs">{items.target}</span>
        </Row>
      )}
      {items.restore === 'shift' && (
        <Row label="出力の座標">元の座標 (正規化の平行移動を戻した、撮影の世界の座標)</Row>
      )}
    </>
  )
}

/** 学習済みのモデルの推論パッケージ (バージョン 6) の出どころ, 前処理, 重みの保存場所 */
function ReadyRows({ ready }: { ready: NonNullable<Description['ready']> }) {
  const short = useShortPath()
  return (
    <>
      <Row label="データ">画像 (学習済みのモデル。データセットも学習の結果も無い)</Row>
      <Row label="出どころ">
        {ready.library} の <span className="font-mono text-xs">{ready.model}</span> (重み{' '}
        <span className="font-mono text-xs">{ready.weights}</span>)
      </Row>
      <Row label="前処理">{preprocessText(ready.preprocess)}</Row>
      <Row label="重みのファイル">
        <span className="font-mono text-xs break-all" title={ready.weights_file}>
          {short(ready.weights_file)}
        </span>
        <span className="block text-xs text-ink-2">
          {ready.weights_cached
            ? '出どころから読んで保存場所にある (次からはこれを読み、ハッシュ値で確認する)。'
            : '保存場所にない。推論のときに出どころから取りに行く (ネットワークを使えない場所では、このファイルを置く)。'}
        </span>
      </Row>
    </>
  )
}

/** ランキングの推論パッケージ (バージョン 8) の番号の表と索引, 件数の既定, 反応の表の列 */
function RankRows({ rank }: { rank: NonNullable<Description['rank']> }) {
  return (
    <>
      <Row label="データ">
        ユーザーとアイテムの番号の表と、アイテムの埋め込みの索引
        (データセットなし。推論はユーザーから並べる)
      </Row>
      <Row label="ユーザーとアイテム">
        学習用の反応にいたユーザー {rank.users.toLocaleString()} 人とアイテム{' '}
        {rank.items.toLocaleString()} 件 (埋め込みの幅 {rank.width})
      </Row>
      <Row label="並べる件数の既定">{rank.k} 件 (問題の件数)</Row>
      <Row label="反応の表の列">
        <span className="font-mono text-xs">{rankColumnsText(rank.columns)}</span>
        <span className="block text-xs text-ink-2">
          前に反応したアイテムの表と正解の反応の表の列。{reactionRuleText(rank.columns)}
        </span>
      </Row>
    </>
  )
}

/** 検索の推論パッケージ (バージョン 15) の索引, 返す件数の既定, 待ち時間の上限, 骨組みの評価 */
function SearchRows({ search }: { search: NonNullable<Description['search']> }) {
  const evaluation = search.evaluation
  return (
    <>
      <Row label="索引">
        登録した写真 {search.items.toLocaleString()} 枚の埋め込み (幅 {search.width}
        。推論はクエリの写真から近い写真を返す)
        <span className="block text-xs text-ink-2">
          {search.labeled
            ? '写真に種類 (<種類>/<写真> のフォルダ) があり、テンプレートが種類を正解にして評価している。'
            : '写真に種類が無いので、評価はない。並んだ写真と近さを見て確認する。'}
        </span>
      </Row>
      <Row label="返す件数の既定">{search.k} 件 (問題の件数)</Row>
      <Row label={plainDecisionFieldName('max_latency_ms')}>
        {search.max_latency_ms === null
          ? '決めていない'
          : `${search.max_latency_ms.toLocaleString()} ms (ガードレール指標。1 件のクエリあたり)`}
      </Row>
      {evaluation && (
        <Row label="テンプレートの評価">
          検証用のクエリ {evaluation.queries.toLocaleString()} 枚、上位 {evaluation.k} 件:{' '}
          {metricName('recall_at_k')} {evaluation.recall_at_k.toFixed(3)}、{metricName('ndcg_at_k')}{' '}
          {evaluation.ndcg_at_k.toFixed(3)}
          <span className="block text-xs text-ink-2">
            {evaluation.baseline ?? evaluationColumnName('trivial', 'trivial_name')}は{' '}
            {evaluation.recall_at_k_baseline.toFixed(3)}、{evaluation.ndcg_at_k_baseline.toFixed(3)}{' '}
            (差 {signed(evaluation.recall_at_k_diff)}、{signed(evaluation.ndcg_at_k_diff)})
          </span>
        </Row>
      )}
    </>
  )
}

/** 符号付きの小数 (評価の差) */
function signed(value: number): string {
  return `${value >= 0 ? '+' : ''}${value.toFixed(3)}`
}

/** 群分けの推論パッケージの, 群の中心から遠いとみなす距離の上限 */
function FarRow({ group, unit }: { group: NonNullable<Description['group']>; unit: string }) {
  if (!group.far) return null
  return (
    <Row label={`遠い${unit}の上限`}>
      学習の {group.far.rows.toLocaleString()} {unit}のグループの中心までの距離の{' '}
      {quantileText(group.far.quantile)} (
      {group.far.thresholds
        .map(
          (threshold, index) =>
            `${clusterName(index)} ${threshold === null ? '-' : formatValue(threshold, true)}`,
        )
        .join(', ')}
      )
      <span className="block text-xs text-ink-2">
        推論で、割り当てたグループの上限より遠い{unit}に「遠い」の目印を付ける
        (学習のときに無かった種類の
        {unit}を見落とさないため)。
      </span>
    </Row>
  )
}

/** 公開モデルの特徴で分けた推論パッケージ (バージョン 32) の, 特徴の取り出し方, 群の数, 件ごとの情報の列 */
function FeatureGroupRows({
  group,
  extract,
}: {
  group: NonNullable<Description['group']>
  extract: GroupExtract
}) {
  const { name } = ITEM_WORDS[extract.kind]
  return (
    <>
      <Row label="データ">
        {name} (データセットなし。推論は{name}を最も近いグループに割り当てる)
      </Row>
      <Row label="特徴">
        公開モデル <span className="font-mono text-xs break-all">{extract.name}</span> の層{' '}
        {extract.layer} の出力 ({group.width.toLocaleString()} 個の数)
        {extract.seconds !== null && `。1 件の真ん中の ${formatNumber(extract.seconds)} 秒を使う`}
      </Row>
      <Row label={evaluationColumnName('group_stability', 'k')}>
        {group.k} 個 (学習で {group.rows.toLocaleString()} 件を分けた)
      </Row>
      {group.columns.length > 0 && (
        <Row label={`グループの要約の列 (${group.columns.length})`}>
          <span className="font-mono text-xs">{group.columns.join(', ')}</span>
          <span className="block text-xs text-ink-2">
            件ごとの情報の列。グループごとの特徴を見るためのもので、グループを分けるのには使わない。
          </span>
        </Row>
      )}
      {group.check && (
        <Row label="割り当て直しの一致">
          学習の {group.check.rows.toLocaleString()} 件から特徴を取り出し直し、
          {(group.check.agreement * 100).toFixed(1)} % が学習のときと同じグループ
        </Row>
      )}
      <FarRow group={group} unit="件" />
    </>
  )
}

/**
 * 群分けの推論パッケージ (バージョン 9, 10, 16, 17) の列の符号化と群の中心, 群を作る列 (バージョン 10 と 17 は群の要約の
 * 列), 群の数, 割り当て直しの一致と, 遠い行の上限 (バージョン 16 と 17). 公開モデルの特徴で分けたものは
 * FeatureGroupRows
 */
function GroupRows({ group }: { group: NonNullable<Description['group']> }) {
  if (group.extract) return <FeatureGroupRows group={group} extract={group.extract} />
  // 学習済みの埋め込みの群分けの推論パッケージ (バージョン 10) は列を符号化しないので, 列は群の要約の列だけ
  const ready = group.features === null
  return (
    <>
      {/* バージョン 10 のデータの行は学習済みのモデルの行 (ReadyRows) */}
      {!ready && (
        <Row label="データ">
          列のエンコードとグループの中心
          (データセットなし。推論は表の行を最も近いグループに割り当てる)
        </Row>
      )}
      <Row label={`${ready ? 'グループの要約の列' : 'グループを作る列'} (${group.columns.length})`}>
        <span className="font-mono text-xs">{group.columns.join(', ')}</span>
        <span className="block text-xs text-ink-2">
          {ready
            ? 'グループの要約でグループごとの特徴を見る写真の列。グループは学習済みのモデルの埋め込みで分け、この列はエンコードしない。'
            : '推論する表にはこの列がある。数の列は学習のときの平均と標準偏差で、種類の列は学習のときの値ごとにエンコードする (学習のときに無かった値はどの値にも当たらないものとして扱う)。'}
        </span>
      </Row>
      <Row label={evaluationColumnName('group_stability', 'k')}>
        {group.k} 個 (学習で {group.rows.toLocaleString()} 行を分けた。
        {group.features !== null && `エンコード後の列数 ${group.features}、`}埋め込みの幅{' '}
        {group.width})
      </Row>
      {group.check && (
        <Row label="割り当て直しの一致">
          学習の表 {group.check.rows.toLocaleString()} 行をこの推論パッケージで割り当て直し、
          {(group.check.agreement * 100).toFixed(1)} % が実験と同じグループ
        </Row>
      )}
      <FarRow group={group} unit="行" />
    </>
  )
}

/** 異常の度合いの推論パッケージ (バージョン 11) の度合いの決め方, 列, 前処理, 件数の上限, 正常の行の分布, 確認 */
function AnomalyRows({
  anomaly,
  steps,
}: {
  anomaly: NonNullable<Description['anomaly']>
  steps: string[]
}) {
  return (
    <>
      <Row label="データ">
        異常スコアの決め方と前処理のレシピ (データセットなし。推論は表の行ごとに異常スコアを出す)
      </Row>
      <Row label="異常スコアの決め方">
        {scoreName(anomaly.score)}
        <span className="block text-xs text-ink-2">大きいほど異常で、確率ではない。</span>
      </Row>
      <Row label={`異常スコアに使う列 (${anomaly.features.length})`}>
        <span className="font-mono text-xs">{anomaly.features.join(', ')}</span>
        <span className="block text-xs text-ink-2">
          推論する表に学習のときと同じ前処理をかけた後の列。
        </span>
      </Row>
      <Row label="行の id の列">
        <span className="font-mono text-xs">{anomaly.id}</span>
        <span className="block text-xs text-ink-2">人の確認の記録が行を指す列。</span>
      </Row>
      <Row label="前処理">
        <span className="font-mono text-xs">{steps.join(' → ') || '-'}</span>
      </Row>
      <Row label={decisionFieldName('triage', 'capacity')}>
        1 回に {anomaly.capacity.toLocaleString()} 件 (実験の評価の上位 K 件は{' '}
        {anomaly.k.toLocaleString()} 件)
      </Row>
      <Row label="正常の行の異常スコア">{normalText(anomaly.normal)}</Row>
      {anomaly.check && (
        <Row label="元の表での確認">
          学習の元の表 {anomaly.check.rows.toLocaleString()}{' '}
          行の異常スコアをこの推論パッケージで出し直し、{(anomaly.check.agreement * 100).toFixed(1)}{' '}
          % が実験の異常スコアと合う (差の最大 {formatNumber(anomaly.check.max_diff)})。
        </Row>
      )}
    </>
  )
}

/** 効果の推論パッケージ (バージョン 12 と 18) の効果の決め方, 結果の種類, 列, 入力の幅と出力, 前処理, 配る数の上限, 学習用の行の効果の分布, 確認 */
function UpliftRows({
  uplift,
  steps,
}: {
  uplift: NonNullable<Description['uplift']>
  steps: string[]
}) {
  return (
    <>
      <Row label="データ">
        効果の決め方と前処理のレシピ (データセットなし。推論は表の行ごとに効果を見積もる)
      </Row>
      <Row label="効果の決め方">
        {learnerText(uplift.learner)}
        <span className="block text-xs text-ink-2">{effectText(uplift.outcome)}</span>
        <span className="block text-xs text-ink-2">{GROUPS_TEXT}</span>
        <span className="block text-xs text-ink-2">{PREMISE_TEXT}</span>
      </Row>
      <Row label="結果の種類">{outcomeText(uplift.outcome)}</Row>
      <Row label={`見積もりに使う列 (${uplift.features.length})`}>
        <span className="font-mono text-xs">{uplift.features.join(', ')}</span>
        <span className="block text-xs text-ink-2">
          推論する表に学習のときと同じ前処理をかけた後の列。
        </span>
      </Row>
      <Row label="入力の幅と出力">{modelText(uplift)}</Row>
      <Row label="行の id の列">
        <span className="font-mono text-xs">{uplift.id}</span>
      </Row>
      <Row label="処置の列">
        <span className="font-mono text-xs">{uplift.treatment}</span>
        <span className="block text-xs text-ink-2">
          推論する表には必要ない。あれば結果の列と合わせて評価を数え直す。
        </span>
      </Row>
      <Row label="前処理">
        <span className="font-mono text-xs">{steps.join(' → ') || '-'}</span>
      </Row>
      <Row label={decisionFieldName('treat', 'budget')}>
        {uplift.budget === null ? '-' : `${uplift.budget.toLocaleString()} 件`} (実験の評価は
        {topText(uplift.k)})
        {uplift.budget === null && (
          <span className="block text-xs text-ink-2">
            この推論パッケージに既定が無い。配る相手を選ぶときは、推論の欄に書く。
          </span>
        )}
      </Row>
      <Row label="学習用の行の効果">{distributionText(uplift.train)}</Row>
      {uplift.check && (
        <Row label="元の表での確認">
          学習の元の表 {uplift.check.rows.toLocaleString()} 行の効果をこの推論パッケージで出し直し、
          {(uplift.check.agreement * 100).toFixed(1)} % が実験の効果と合う (差の最大{' '}
          {formatNumber(uplift.check.max_diff)})。
        </Row>
      )}
    </>
  )
}

/** 値段の推論パッケージ (バージョン 13) の列, 前処理, 値段の候補と変える幅の上限, 学習用の分割の要約, 確認 */
function PriceRows({
  price,
  steps,
}: {
  price: NonNullable<Description['price']>
  steps: string[]
}) {
  return (
    <>
      <Row label="データ">
        値段の決め方と前処理のレシピ
        (データセットなし。推論は表の行ごとに候補の値段で販売数を予測し、値段を選ぶ)
      </Row>
      <Row label={`予測に使う列 (${price.features.length})`}>
        <span className="font-mono text-xs">{price.features.join(', ')}</span>
        <span className="block text-xs text-ink-2">
          推論する表に学習のときと同じ前処理をかけた後の列。最後が値段の列。
        </span>
      </Row>
      <Row label="値段の列">
        <span className="font-mono text-xs">{price.price}</span>
        <span className="block text-xs text-ink-2">{PRICE_TEXT}</span>
      </Row>
      <Row label="販売数の列">
        <span className="font-mono text-xs">{price.units}</span>
        <span className="block text-xs text-ink-2">
          {UNITS_TEXT}推論する表には必要ない。あれば記録の値段での予測の誤差を数え直す。
        </span>
      </Row>
      <Row label="原価の列">
        <span className="font-mono text-xs">{price.cost ?? '-'}</span>
        <span className="block text-xs text-ink-2">{costText(price.cost)}</span>
      </Row>
      {price.product && (
        <Row label="商品の id の列">
          <span className="font-mono text-xs">{price.product}</span>
        </Row>
      )}
      <Row label="行の id の列">
        <span className="font-mono text-xs">{price.id}</span>
      </Row>
      <Row label="前処理">
        <span className="font-mono text-xs">{steps.join(' → ') || '-'}</span>
      </Row>
      <Row label={`${decisionFieldName('price', 'candidates')} (変える割合)`}>
        <span className="tabular-nums">{candidatesText(price.candidates)}</span>
        <span className="block text-xs text-ink-2">{CHANGE_TEXT}</span>
      </Row>
      <Row label={decisionFieldName('price', 'max_change')}>
        <span className="tabular-nums">{limitText(price.max_change)}</span>
        <span className="block text-xs text-ink-2">{maxChangeText()}</span>
      </Row>
      <Row label="実験の今の値段">
        {CURRENT_LABELS[price.current] ?? price.current}
        <span className="block text-xs text-ink-2">
          実験で弾力性と利益を数えるときの今の値段 (商品ごとの記録の値段の中央値、または行の値段)。
        </span>
      </Row>
      <Row label="学習用の分割">
        商品 {formatNumber(price.train.products)}、値段を変える商品{' '}
        {formatNumber(price.train.changed)}、弾力性の平均{' '}
        {price.train.elasticity === null ? '-' : `${formatNumber(price.train.elasticity)} %`}
        <span className="block text-xs text-ink-2">{elasticityText(price.elasticity_step)}</span>
      </Row>
      {price.check && (
        <Row label="元の表での確認">
          学習の元の表の {price.check.rows.toLocaleString()}{' '}
          {price.product ? '商品 (商品の id の列で照らした)' : '行 (行の id の列で照らした)'}{' '}
          でこの推論パッケージが値段を選び直し、{(price.check.agreement * 100).toFixed(1)} %
          が実験の選んだ割合と合う (1 行あたりの見込みの利益の差の最大{' '}
          {formatNumber(price.check.max_diff)})。
        </Row>
      )}
    </>
  )
}

/** 需要の推論パッケージ (バージョン 14) の列, 前処理, 先の期間と学んだ水準, 発注の損と上限, 学習用の分割の要約, 確認 */
function DemandRows({
  demand,
  steps,
}: {
  demand: NonNullable<Description['demand']>
  steps: string[]
}) {
  return (
    <>
      <Row label="データ">
        需要の決め方と前処理のレシピ
        (データセットなし。推論は日ごとの記録の表の商品ごとに予測期間の需要の分位点を予測し、発注の数を決める)
      </Row>
      <Row label={`予測に使う列 (${demand.features.length})`}>
        <span className="font-mono text-xs">{demand.features.join(', ')}</span>
        <span className="block text-xs text-ink-2">
          推論する表に学習のときと同じ前処理 (過去の販売数の列を日ごとにずらすなど) をかけた後の列。
        </span>
      </Row>
      <Row label="商品の id の列">
        <span className="font-mono text-xs">{demand.product}</span>
      </Row>
      <Row label="日付の列">
        <span className="font-mono text-xs">{demand.date}</span>
        <span className="block text-xs text-ink-2">
          日ごとの記録。商品ごとに最も遅い日を発注を決める日とする。
        </span>
      </Row>
      <Row label="販売数の列">
        <span className="font-mono text-xs">{demand.units}</span>
        <span className="block text-xs text-ink-2">
          日ごとの販売数。過去の販売数の列と前の期間の合計に使う (発注を決める日の値は必要ない)。
        </span>
      </Row>
      <Row label="在庫の数の列">
        <span className="font-mono text-xs">{demand.stock ?? '-'}</span>
        <span className="block text-xs text-ink-2">{stockText(demand.stock)}</span>
      </Row>
      <Row label="行の id の列">
        <span className="font-mono text-xs">{demand.id}</span>
      </Row>
      <Row label="前処理">
        <span className="font-mono text-xs">{steps.join(' → ') || '-'}</span>
      </Row>
      <Row label="予測期間">
        <span className="tabular-nums">{demand.horizon} 日</span>
        <span className="block text-xs text-ink-2">{demandText(demand.horizon)}</span>
      </Row>
      <Row label={`学んだ水準 (${demand.levels.length})`}>
        <span className="tabular-nums">{levelsText(demand.levels)}</span>
        <span className="block text-xs text-ink-2">{QUANTILE_TEXT}</span>
      </Row>
      <Row label="品切れの損と売れ残りの損">
        <span className="tabular-nums">
          {formatNumber(demand.shortage_cost)} と {formatNumber(demand.holding_cost)} (水準 τ{' '}
          {levelText(tauOf(demand.shortage_cost, demand.holding_cost))})
        </span>
        <span className="block text-xs text-ink-2">
          {SHORTAGE_TEXT}
          {HOLDING_TEXT}
        </span>
      </Row>
      <Row label={decisionFieldName('order', 'max_order')}>
        <span className="tabular-nums">{formatNumber(demand.max_order)}</span>
        <span className="block text-xs text-ink-2">{MAX_ORDER_TEXT}</span>
      </Row>
      {demand.train && (
        <Row label="学習用の分割">
          行 {formatNumber(demand.train.rows)}、商品 {formatNumber(demand.train.products)}
          、予測期間の需要の平均{' '}
          {demand.train.demand_mean === null ? '-' : formatNumber(demand.train.demand_mean)}
        </Row>
      )}
      {demand.check && (
        <Row label="元の表での確認">
          学習の元の表の {demand.check.rows.toLocaleString()} 行 (商品と発注を決める日で照らした)
          でこの推論パッケージが発注の数を決め直し、
          {(demand.check.agreement * 100).toFixed(1)} % が実験の発注の数と合う (水準 τ
          の分位点の差の最大 {formatNumber(demand.check.max_diff)}
          {demand.check.pinball_loss !== null &&
            `。pinball loss は ${formatNumber(demand.check.pinball_loss)}`}
          )
        </Row>
      )}
    </>
  )
}

/** 群分けの推論パッケージの, 学習のときの群の要約と群の安定性, 挙げた 2 組を比べた結果 (あれば) */
function GroupLearnedCard({ group }: { group: NonNullable<Description['group']> }) {
  const unit = clusterUnit(group.extract?.kind)
  return (
    <Card title="学習のときのグループ">
      <div className="flex flex-col gap-4">
        <section aria-label="学習のグループの安定性">
          <h3 className="mb-2 text-xs font-semibold text-ink-2">グループの安定性</h3>
          <ClusterStabilityView stability={group.stability} />
        </section>
        {group.compared && (
          <section aria-label="挙げた 2 組の比較">
            <h3 className="mb-2 text-xs font-semibold text-ink-2">挙げた 2 組の比較</h3>
            <ComparedSetsView compared={group.compared} />
          </section>
        )}
        <section aria-label="学習のときのグループの要約">
          <h3 className="mb-2 text-xs font-semibold text-ink-2">
            グループの要約 (学習で分けた {group.rows.toLocaleString()} {unit})
          </h3>
          <ClusterSummaryTable
            rows={group.summary}
            columns={group.columns}
            caption={`学習のときのグループの要約 (グループごとの件数、割合、${hasStability(group.summary) ? '安定性、' : ''}列の特徴と全体)`}
          />
        </section>
      </div>
    </Card>
  )
}

/** 学習済みのモデルの推論パッケージの注意 (ライセンスの警告は推論の前に気付けるように上に出す) */
function ReadyNotices({ ready }: { ready: NonNullable<Description['ready']> }) {
  const alert = licenseAlert(ready.license)
  if (!alert) return null
  return (
    <div role="note" aria-label="ライセンスの警告">
      <Card tone="warning" landmark={false}>
        <p className="text-sm text-warning-text">ライセンスの警告: {alert}</p>
      </Card>
    </div>
  )
}

/** 推論パッケージの説明 (何を入れると何が出るか, どの学習の結果か) */
function DescriptionView({ description }: { description: Description }) {
  const run = description.run
  const inputs = Object.entries(description.model.inputs)
  const items = description.items
  // 雑音だけの推論パッケージはデータセットを持たず, 件数と種から作る
  const noise = description.kind === 'noise'
  // 学習済みのモデルの推論パッケージは読み込みと前処理の代わりに出どころと重みの前処理
  const ready = description.ready
  // ランキングの推論パッケージは番号の表と索引 (モデルの入力はユーザーと品物の番号で, 列の出どころを持たない)
  const rank = description.rank
  // 群分けの推論パッケージは列の符号化と群の中心 (モデルの入力は群を作る列をパッケージの式で符号化したもの)
  const group = description.group
  // 異常の度合いの推論パッケージは度合いの決め方と前処理のレシピ (入力は度合いに使う列を前処理したもの)
  const anomaly = description.anomaly
  // 効果の推論パッケージは効果の決め方と前処理のレシピ (入力は見積もりに使う列を前処理したもの)
  const uplift = description.uplift
  // 値段の推論パッケージは値段の決め方と前処理のレシピ (入力は予測に使う列を前処理したもの)
  const price = description.price
  // 需要の推論パッケージは需要の決め方と前処理のレシピ (入力は予測に使う列を前処理したもの)
  const demand = description.demand
  // 座標の式の推論パッケージはデータセットを持たず, 座標の表から計算する
  const points = description.formula?.points
  // 途中の値を測ったデータで受け取る式の推論パッケージも, データセットを持たない
  const takes = takenValues(description)
  // 音声や画像のファイルで受け取る式は, 学習のデータの読み方で読む
  const files = takenFiles(description)
  // 頂点の表と辺の表などから計算する式の, 渡す表
  const tables = graphTables(description)
  const unit = items ? '件' : '行'
  return (
    <dl className="text-sm">
      {items ? (
        <ItemsRows items={items} />
      ) : ready ? (
        <>
          <ReadyRows ready={ready} />
          {/* 学習済みの埋め込みの群分けの推論パッケージ (バージョン 10) は群の行も, 検索のパッケージ (バージョン 15) は索引の行も */}
          {group && <GroupRows group={group} />}
          {description.search && <SearchRows search={description.search} />}
        </>
      ) : rank ? (
        <RankRows rank={rank} />
      ) : group ? (
        <GroupRows group={group} />
      ) : anomaly ? (
        <AnomalyRows anomaly={anomaly} steps={description.steps} />
      ) : uplift ? (
        <UpliftRows uplift={uplift} steps={description.steps} />
      ) : price ? (
        <PriceRows price={price} steps={description.steps} />
      ) : demand ? (
        <DemandRows demand={demand} steps={description.steps} />
      ) : noise ? (
        <Row label="データ">
          {description.formula
            ? '使わない (件数と乱数の種から作る)'
            : 'ノイズだけ (データセットなし。推論は件数と種から作る)'}
        </Row>
      ) : points ? (
        <Row label="渡す座標">
          {points
            .filter((point) => point.columns.length > 0)
            .map((point) => `${point.name} (学習した範囲 ${pointRange(point)})`)
            .join('、') || '無し (どの座標でも同じ値になる)'}
        </Row>
      ) : takes.length > 0 ? (
        <Row label="渡すデータ">
          {takes.map((take) => `${take.name} (${takeText(take)})`).join('、')}
        </Row>
      ) : tables.length > 0 ? (
        <Row label="渡すデータ">
          {tables
            .map(
              ({ label, values }) =>
                `${label}の表${values.length > 0 ? ` (値の列 ${values.join('、')})` : ''}`,
            )
            .join('、')}
        </Row>
      ) : (
        <Row label="データとタスク">
          {kindName(description.kind)}
          {description.task ? ` / ${taskName(description.task)}` : ''}
          {description.target && ` (目的変数の列 ${description.target})`}
        </Row>
      )}
      {files.length > 0 && (
        <Row label="渡すデータ">{files.map((file) => fileText(file, description)).join('、')}</Row>
      )}
      {description.classes.length > 0 && (
        <Row label={`クラス (${description.classes.length.toLocaleString()})`}>
          {classesText(description.classes)}
        </Row>
      )}
      {description.features.length > 0 && !anomaly && !uplift && !price && !demand && (
        <Row label={`学習に使う列 (${description.features.length})`}>
          <span className="font-mono text-xs">{description.features.join(', ')}</span>
        </Row>
      )}
      {description.text_column && (
        <Row label={optionName('text_column')}>{description.text_column}</Row>
      )}
      {!items &&
        !noise &&
        !ready &&
        !rank &&
        !group &&
        !anomaly &&
        !uplift &&
        !price &&
        !demand &&
        !points &&
        takes.length === 0 && (
          <>
            <Row label="読み込み">
              <span className="font-mono text-xs">
                {description.reading.loader ?? '自動'}{' '}
                {Object.keys(description.reading.options).length > 0 &&
                  `(${optionsText(description.reading.options)})`}
              </span>
            </Row>
            <Row label="前処理">
              <span className="font-mono text-xs">
                {[...description.steps, ...description.item_steps].join(' → ') || '-'}
              </span>
            </Row>
          </>
        )}
      {/* 測ったデータか頂点と辺の表を渡す式の入力は, 渡すデータの行と同じ */}
      {!rank &&
        !group &&
        !anomaly &&
        !uplift &&
        !price &&
        !demand &&
        takes.length === 0 &&
        tables.length === 0 &&
        inputs.length > 0 && (
          <Row label="モデルの入力">
            <span className="font-mono text-xs">
              {inputs
                .map(
                  ([name, plan]) =>
                    `${name} ← ${SHORT_SOURCE_LABELS[plan.source] ?? plan.source}${
                      plan.prepend.length > 0 ? ` (先頭に ${plan.prepend.join(', ')})` : ''
                    }`,
                )
                .join(', ')}
            </span>
          </Row>
        )}
      {run && (
        <Row label="学習の結果">
          {run.status ?? '状態不明'}
          {run.monitor && run.best_value != null && (
            <>
              、<span title={run.monitor}>{monitorLabel(run.monitor)}</span>{' '}
              {formatNumber(run.best_value)} (エポック {run.best_epoch ?? '-'})
            </>
          )}
        </Row>
      )}
      {description.check && (
        <Row label="この推論パッケージでの評価">
          {description.check.split} の {description.check.rows.toLocaleString()} {unit}で{' '}
          {checkMetricName(description.check.metric)} {formatNumber(description.check.value)}
          {description.check.recorded != null && (
            <>
              {' '}
              (実験の記録 {formatNumber(description.check.recorded)}。
              {description.check.matches ? (
                <span className="text-good-text">一致</span>
              ) : (
                <span className="text-critical-text">不一致</span>
              )}
              )
            </>
          )}
          {description.check.scaled && (
            <>
              {' '}
              (目的変数に前処理をかけた後の単位では {formatNumber(description.check.scaled.value)}
              、実験の記録 {formatNumber(description.check.scaled.recorded)}。
              {description.check.matches ? (
                <span className="text-good-text">一致</span>
              ) : (
                <span className="text-critical-text">不一致</span>
              )}
              )
            </>
          )}
        </Row>
      )}
      {description.uncertainty && (
        <Row label="予測誤差の記録">
          <UncertaintyText summary={description.uncertainty} />
        </Row>
      )}
      {description.notes.map((note) => (
        <p key={note} className="mt-1 text-xs text-warning-text">
          {note}
        </p>
      ))}
    </dl>
  )
}

/**
 * 推論するデータと結論の決め方を選んで推論する.
 * 問題の設定をつないだ推論パッケージは, 意思決定と結論の決め方の既定を問題の設定の値にする
 */
/** 1 つの欄だけのエラー (欄の下に置き, 欄の aria-describedby から `${id}-problem` で結ぶ) */
function ProblemBelow({ id, problem }: { id: string; problem: string | null | undefined }) {
  return problem ? <FieldError id={`${id}-problem`}>{problem}</FieldError> : null
}

/** 雑音だけの推論パッケージの作る件数のエラー */
function countProblem(count: string, maxSamples: number): string | null {
  const number = Number(count)
  return !/^\d+$/.test(count.trim()) || number < 1 || number > maxSamples
    ? `件数は 1 から ${maxSamples} の整数で書く。`
    : null
}

/** 雑音だけの推論パッケージの乱数の種のエラー (空ならパッケージの種) */
function seedProblem(seed: string): string | null {
  if (!seed.trim()) return null
  if (!/^-?\d+$/.test(seed.trim())) return '種は整数で書く。'
  return Number.isSafeInteger(Number(seed)) ? null : SEED_RANGE_PROBLEM
}

function PredictCard({
  bundle,
  description,
  linked,
  adjustTop,
  adjustNote,
  adjustOpen = false,
}: {
  bundle: Bundle
  description: Description
  linked: LinkedProblem | null
  /** ② 調整する欄の頭に置くもの (問題のカード) */
  adjustTop?: ReactNode
  /** ② 調整する欄のたたんだ行の要約に足す文 (問題との食い違いの件数など) */
  adjustNote?: string | null
  /** ② 調整する欄を開いて始めるか (結果の画面の「前提を直す」から来たとき) */
  adjustOpen?: boolean
}) {
  const short = useShortPath()
  const api = useApi()
  const navigate = useNavigate()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  const textual = description.kind === 'text' && !!description.text_column
  // 雑音だけの推論パッケージはファイルと文の代わりに件数と種 (種は空ならパッケージの手順の種)
  const noise = description.kind === 'noise'
  // 学習済みのモデルの推論パッケージは画像だけで, 意思決定を使えない (結論の決め方は使える)
  const readyModel = description.kind === 'ready'
  // 正解の列が複数の推論パッケージは結論の決め方と意思決定を使えない (列ごとの予測だけ)
  const targets = description.targets ?? []
  const multi = targets.length > 1
  // 群分けの推論パッケージは群を作る列を持つ表のファイル (学習済みの埋め込みの群分けのパッケージ (バージョン 10.
  // 列を符号化しない) は写真) だけで, 結論は群の要約
  const group = description.group
  // 異常の度合いの推論パッケージは行の表のファイルと, 回せる件数の上限 (振り分けだけ)
  const anomaly = description.anomaly
  // 異常スコア, 効果, 値段, 需要の推論パッケージはつないだ問題の型の合う判断を欄の既定にする
  // (無ければ推論パッケージの既定)
  const kindDecision = (type: string) =>
    linkedDecision(linked, type) ??
    (String(description.decision?.type) === type ? description.decision : null)
  const triage = kindDecision('triage')
  const [capacity, setCapacity] = useState(() =>
    String(triage?.capacity ?? anomaly?.capacity ?? ''),
  )
  // 効果の推論パッケージは行の表のファイルと, 配る数の上限 (効果の上位から配る判断だけ)
  const uplift = description.uplift
  const treat = kindDecision('treat')
  const [budget, setBudget] = useState(() => String(treat?.budget ?? uplift?.budget ?? ''))
  // 上限を聞かない課題では, 上限が空なら配る相手を選ばずに効果だけを出す
  const estimatesOnly = Boolean(uplift && linked?.unasked)
  const noBudget = estimatesOnly && budget.trim() === ''
  // 値段の推論パッケージは行の表のファイルと, 値段の候補と変える幅の上限 (値段の判断だけ. 欄は割合の小数)
  const price = description.price
  const priceDefaults = kindDecision('price')
  const [candidates, setCandidates] = useState(() =>
    candidatesInput((priceDefaults?.candidates as number[] | undefined) ?? price?.candidates ?? []),
  )
  const [maxChange, setMaxChange] = useState(() =>
    String(priceDefaults?.max_change ?? price?.max_change ?? ''),
  )
  const parsedCandidates = parseCandidates(candidates)
  const parsedMaxChange = parseMaxChange(maxChange)
  // 需要の推論パッケージは日ごとの記録の表のファイルと, 品切れの損, 売れ残りの損, 発注の数の上限 (発注の判断だけ)
  const demand = description.demand
  const orderDefaults = kindDecision('order')
  const [shortage, setShortage] = useState(() =>
    String(orderDefaults?.shortage_cost ?? demand?.shortage_cost ?? ''),
  )
  const [holding, setHolding] = useState(() =>
    String(orderDefaults?.holding_cost ?? demand?.holding_cost ?? ''),
  )
  const [maxOrder, setMaxOrder] = useState(() =>
    String(orderDefaults?.max_order ?? demand?.max_order ?? ''),
  )
  const parsedShortage = parseCost(shortage, decisionFieldName('order', 'shortage_cost'))
  const parsedHolding = parseCost(holding, decisionFieldName('order', 'holding_cost'))
  const parsedMaxOrder = parseMaxOrder(maxOrder)
  const tau = tauOf(parsedShortage.value, parsedHolding.value)
  const edge = outsideLevel(tau, demand?.levels ?? [])
  const info = useQuery({ queryKey: ['info'], queryFn: api.info, staleTime: Infinity })
  const maxSamples = info.data?.max_samples ?? 1000
  const [count, setCount] = useState('4')
  const [noiseSeed, setNoiseSeed] = useState('')
  // 座標の式の推論パッケージは座標ごとに表のどの列を使うかを選べる
  const points = (description.formula?.points ?? []).filter((point) => point.columns.length > 0)
  const [pointColumns, setPointColumns] = useState<Record<string, string>>({})
  // 測ったデータを受け取る式の推論パッケージは, 表で渡すときだけ, 名前ごとに使う列を選べる
  const takes = takenValues(description)
  // 画像などと表の列の両方を使う式は表を置いたフォルダを, 画像などで学習して表の列だけを使う式は表のファ
  // イルだけを, グラフの頂点の表と辺の表から計算する式は表を入れたフォルダを, 組で学習して片方だけを使う式
  // はその側のファイルだけを, どちらも使う式は 2 つを組にして置いたフォルダを渡す
  const tables = graphTables(description)
  const givenText =
    besideHint(description, bundle.given_side) ??
    givenHint(bundle.given_table) ??
    graphHint(tables) ??
    sideHint(bundle.given_side) ??
    pairHint(bundle.given_pair)
  const listed = takes.filter((take) => take.columns.length > 0)
  const byTable = listed.length > 0 && listed.length === takes.length
  const [takeColumns, setTakeColumns] = useState<Record<string, string>>({})
  // 列の出力でない推論パッケージ (領域, 点群, ベクトル, 画像, 文) は結論が件数だけ
  const column = isColumnOutput(description)
  const outputForm = description.output?.form ?? ''
  const [picked, setMode] = useState<'file' | 'texts' | 'split' | null>(null)
  const [source, setSource] = useState('')
  // 数値の配列は名前が学習のときと違って推論が止まったデータだけ, 使う配列を選べる
  const picksArrays = description.kind === 'array' && !description.formula
  const [stopped, setStopped] = useState<string | null>(null)
  const [arrayOptions, setArrayOptions] = useState<Record<string, string>>()
  const selects = byTable && !isArrayFile(source)
  const picking = picksArrays && stopped !== null && stopped === source.trim()
  const chosenColumns =
    (picking ? arrayOptions : undefined) ??
    pointOptions(points, pointColumns) ??
    (selects ? takeOptions(listed, takeColumns) : undefined)
  const [texts, setTexts] = useState('')
  // 表と時系列の列の予測の推論パッケージは, 学習の結果 (実験) から登録していれば, 元のデータセットの
  // テスト用の分割も選べる (場所はサーバが推論パッケージの実験から見つけ, 画面は名前だけを送る)
  const splittable =
    (description.kind === 'table' || description.kind === 'timeseries') &&
    column &&
    !group &&
    !anomaly &&
    !uplift &&
    !price &&
    !demand
  const testSplit = useQuery({
    queryKey: ['bundles', bundle.id, 'test-split'],
    queryFn: () => api.testSplit(bundle.id),
    enabled: splittable,
    // 実験の記録は推論の間に変わらないので, ウィンドウに戻るたびにたどり直さない
    staleTime: 60_000,
  })
  // ファイルの読み方を画面で決められる推論パッケージか (サーバが説明の readable で決める. 確認の
  // API が受け付ける範囲と同じ. 気象庁の CSV のように先頭に説明の行があるファイルを, そのまま
  // 推論するため)
  const readable = description.readable === true
  // 画面で決めた読み方 (欄を閉じていれば undefined で, 学習のときの読み方のまま)
  const [reading, setReading] = useState<{ options?: ShapeOptions; ready: boolean }>({
    ready: true,
  })
  const onOptions = useCallback(
    (options: ShapeOptions | undefined, ready: boolean) => setReading({ options, ready }),
    [],
  )
  const splitName = (splittable && testSplit.data?.split) || null
  const split = splitName ? (testSplit.data ?? null) : null
  // 分割を選んだ後に候補が消えたら, ファイルの欄に戻す (隠れた欄の値を送らないため. 選んだ
  // 状態もファイルにし, 候補が戻っても自動で分割へ戻らないように)
  if (picked === 'split' && !split) setMode('file')
  // 選ぶ前の既定はテスト用の分割を見つければそれ, 無ければファイル. 学習に使わなかった
  // 行で確認できるよう, 何回目に開いても同じ既定にする (選び直せる). 学習の後に書き出し
  // 直した分割は学習に使った行が混ざっているかもしれないので既定にしない
  const chosen = picked ?? (split && split.state !== 'changed' ? 'split' : 'file')
  const mode = chosen === 'split' && !split ? 'file' : chosen
  const useSplit = mode === 'split' && splitName !== null
  // 読み方の欄を出すのはファイルを推論するときだけ
  const reads = readable && mode === 'file'
  // 目的の列の過去の値を使う回帰と予測の推論パッケージは, 何期も先まで予測できる
  const canForecast = column && !!description.forecastable
  // 問題が何期も先を答えるなら, 何期も先まで予測するのが既定 (② をたたんだまま推論しても,
  // 問題の答える期まで予測するため)
  const aheadDefault = canForecast && (linked?.horizon ?? 0) > 1
  const [ahead, setAhead] = useState(aheadDefault)
  // 推論の結論を扱わない役割の問題の設定は, 推論パッケージの既定値のまま
  const defaults =
    linked && linked.handled
      ? { conclusion: linked.conclusion, decision: linked.decision }
      : { conclusion: description.conclusion, decision: description.decision }
  const [form, setForm] = useState<RulesForm>(() => toForm(defaults.conclusion))
  const { rules, problems: ruleProblems } = fromForm(form, description.task, description.classes)
  const [decisionForm, setDecisionForm] = useState<DecisionForm>(() =>
    toDecisionForm(defaults.decision),
  )
  // つないだ問題の設定が変わったら (つなぐ, 外す, 中身を直す), 既定を読み直す
  const defaultsKey = linked ? linked.version : 'bundle'
  const [seenKey, setSeenKey] = useState(defaultsKey)
  if (seenKey !== defaultsKey) {
    setSeenKey(defaultsKey)
    setForm(toForm(defaults.conclusion))
    setDecisionForm(toDecisionForm(defaults.decision))
    setCapacity(String(triage?.capacity ?? anomaly?.capacity ?? ''))
    setBudget(String(treat?.budget ?? uplift?.budget ?? ''))
    setCandidates(
      candidatesInput(
        (priceDefaults?.candidates as number[] | undefined) ?? price?.candidates ?? [],
      ),
    )
    setMaxChange(String(priceDefaults?.max_change ?? price?.max_change ?? ''))
    setShortage(String(orderDefaults?.shortage_cost ?? demand?.shortage_cost ?? ''))
    setHolding(String(orderDefaults?.holding_cost ?? demand?.holding_cost ?? ''))
    setMaxOrder(String(orderDefaults?.max_order ?? demand?.max_order ?? ''))
    setAhead(aheadDefault)
  }
  const { decision, problems: decisionProblems } = fromDecisionForm(
    decisionForm,
    description.classes,
  )
  // 欄にまたがるエラー (結論の決め方と意思決定の組み合わせなど) は欄の並びの下にまとめ,
  // 1 つの欄だけのエラーは欄ごとに (欄の id で引く) 欄の下に出す
  const formProblems =
    column && !multi ? [...ruleProblems, ...(readyModel ? [] : decisionProblems)] : []
  const fieldErrors: Record<string, string | null> = {
    'predict-capacity': anomaly ? capacityProblem(capacity) : null,
    'predict-budget': uplift && !noBudget ? budgetProblem(budget) : null,
    'predict-candidates': price ? parsedCandidates.problem : null,
    'predict-max-change': price ? parsedMaxChange.problem : null,
    'predict-shortage': demand ? parsedShortage.problem : null,
    'predict-holding': demand ? parsedHolding.problem : null,
    'predict-max-order': demand ? parsedMaxOrder.problem : null,
    'predict-count': noise ? countProblem(count, maxSamples) : null,
    'predict-seed': noise ? seedProblem(noiseSeed) : null,
  }
  const problems = [
    ...formProblems,
    ...Object.values(fieldErrors).filter((problem): problem is string => !!problem),
    ...(selects ? listed : [])
      .map((take) => columnsProblem(take, takeColumns[take.name] ?? ''))
      .filter((problem): problem is string => !!problem),
  ]
  // 欄にエラーを結ぶ属性 (欄の説明があれば説明と合わせる)
  const invalid = (id: string, note?: string) => ({
    'aria-invalid': fieldErrors[id] ? true : undefined,
    'aria-describedby': describedBy(note, fieldErrors[id] && `${id}-problem`),
  })
  const predict = useMutation({
    // 送ったときの欄の目印 (欄を変えたら前のエラーを出さないため)
    mutationFn: (_key: string) =>
      api.predict(
        bundle.id,
        noise
          ? {
              count: Number(count),
              ...(noiseSeed.trim() ? { seed: Number(noiseSeed) } : {}),
            }
          : anomaly
            ? { source: source.trim(), decision: { type: 'triage', capacity: Number(capacity) } }
            : uplift
              ? {
                  source: source.trim(),
                  decision: noBudget ? {} : { type: 'treat', budget: Number(budget) },
                }
              : price
                ? {
                    source: source.trim(),
                    decision: {
                      type: 'price',
                      candidates: parsedCandidates.values,
                      max_change: parsedMaxChange.value ?? 0,
                    },
                  }
                : demand
                  ? {
                      source: source.trim(),
                      decision: {
                        type: 'order',
                        shortage_cost: parsedShortage.value ?? 0,
                        holding_cost: parsedHolding.value ?? 0,
                        max_order: parsedMaxOrder.value ?? 0,
                      },
                    }
                  : !column
                    ? mode === 'texts'
                      ? { texts: texts.split('\n') }
                      : {
                          source: source.trim(),
                          ...(chosenColumns ? { options: chosenColumns } : {}),
                        }
                    : readyModel
                      ? { source: source.trim(), rules: withCleared(rules) }
                      : mode === 'texts'
                        ? {
                            texts: texts.split('\n'),
                            rules: withCleared(rules),
                            decision: decision ?? {},
                          }
                        : useSplit
                          ? {
                              split: splitName,
                              rules: withCleared(rules),
                              decision: decision ?? {},
                            }
                          : {
                              source: source.trim(),
                              rules: withCleared(rules),
                              forecast: canForecast && ahead,
                              // 意思決定しない場合は空 (省くと推論パッケージの既定値になる)
                              decision: decision ?? {},
                              ...(reads && reading.options ? { options: reading.options } : {}),
                              ...(picking && arrayOptions ? { options: arrayOptions } : {}),
                            },
      ),
    onSuccess: (result) => {
      client.invalidateQueries({ queryKey: ['results'] })
      // 結果の有無は推論の段階の次の 1 手を変えるので, ML-Studio に進みを読み直してもらう
      onProgressChange()
      navigate(`/results/${result.id}`)
    },
    onError: () => {
      if (!picksArrays || stopped === source.trim()) return
      setStopped(source.trim())
      setArrayOptions(undefined)
    },
  })
  // 欄の中身の目印 (送った後に欄を変えたら, 前のエラーを消す)
  const formKey = JSON.stringify([
    mode,
    useSplit,
    source,
    texts,
    count,
    noiseSeed,
    pointColumns,
    takeColumns,
    picking ? (arrayOptions ?? null) : null,
    ahead,
    form,
    decisionForm,
    capacity,
    budget,
    candidates,
    maxChange,
    shortage,
    holding,
    maxOrder,
    reads ? (reading.options ?? null) : null,
  ])
  // 読み方を確認している間と, 決めた読み方で読めない間は押せない
  const ready =
    (noise || useSplit || (mode === 'texts' ? texts.trim() : source.trim())) &&
    problems.length === 0 &&
    (!reads || reading.ready)
  // 判断の欄の既定 (つないだ問題の値か, 推論パッケージの値)
  const kindDefaults = {
    capacity: String(triage?.capacity ?? anomaly?.capacity ?? ''),
    budget: String(treat?.budget ?? uplift?.budget ?? ''),
    candidates: candidatesInput(
      (priceDefaults?.candidates as number[] | undefined) ?? price?.candidates ?? [],
    ),
    maxChange: String(priceDefaults?.max_change ?? price?.max_change ?? ''),
    shortage: String(orderDefaults?.shortage_cost ?? demand?.shortage_cost ?? ''),
    holding: String(orderDefaults?.holding_cost ?? demand?.holding_cost ?? ''),
    maxOrder: String(orderDefaults?.max_order ?? demand?.max_order ?? ''),
  }
  // 判断の欄を ① 決める欄に出すか. 既定の値のままでは推論できないときだけ ① に出し, 済むときは
  // ② 調整する欄に置く. 打っている間に欄が移らないよう, 今の値でなく既定の値で決める
  const kindFirst = Boolean(
    (anomaly && capacityProblem(kindDefaults.capacity) !== null) ||
    (uplift && !estimatesOnly && budgetProblem(kindDefaults.budget) !== null) ||
    (price &&
      (parseCandidates(kindDefaults.candidates).problem !== null ||
        parseMaxChange(kindDefaults.maxChange).problem !== null)) ||
    (demand &&
      (parseCost(kindDefaults.shortage, decisionFieldName('order', 'shortage_cost')).problem !==
        null ||
        parseCost(kindDefaults.holding, decisionFieldName('order', 'holding_cost')).problem !==
          null ||
        parseMaxOrder(kindDefaults.maxOrder).problem !== null)),
  )
  // 結論の決め方と意思決定を使える推論パッケージか
  const rulesShown = column && !multi
  const decisionShown = column && !readyModel && !multi
  // ② 調整する欄で既定から変えた項目の数 (たたんだ行に出す)
  const changed = [
    canForecast && mode === 'file' && ahead !== aheadDefault,
    rulesShown && JSON.stringify(form) !== JSON.stringify(toForm(defaults.conclusion)),
    decisionShown &&
      JSON.stringify(decisionForm) !== JSON.stringify(toDecisionForm(defaults.decision)),
    ...(kindFirst
      ? []
      : [
          anomaly && capacity !== kindDefaults.capacity,
          uplift && budget !== kindDefaults.budget,
          price && candidates !== kindDefaults.candidates,
          price && maxChange !== kindDefaults.maxChange,
          demand && shortage !== kindDefaults.shortage,
          demand && holding !== kindDefaults.holding,
          demand && maxOrder !== kindDefaults.maxOrder,
        ]),
  ].filter(Boolean).length
  // ② 調整する欄の中の直すところ (たたんでいても, ① のボタンの下で気付けるようにする)
  const kindIds = [
    'predict-capacity',
    'predict-budget',
    'predict-candidates',
    'predict-max-change',
    'predict-shortage',
    'predict-holding',
    'predict-max-order',
  ]
  const adjustProblems = [
    ...formProblems,
    ...(kindFirst ? [] : kindIds.map((key) => fieldErrors[key]).filter((text) => !!text)),
  ]
  // 判断の欄 (異常スコア, 効果, 値段, 需要の推論パッケージ)
  const kindFields = (
    <>
      {/* 値段の推論パッケージは推論の欄が値段の言葉の初めて出る所なので, 欄の上に言葉の説明と前提 */}
      {price && <PriceTerms cost={price.cost} step={price.elasticity_step} />}
      {/* 需要の推論パッケージも同じく, 欄の上に言葉の説明と前提 */}
      {demand && <DemandTerms horizon={demand.horizon} stock={demand.stock} />}
      {anomaly && (
        <section aria-label="人の確認">
          <div className="max-w-xs">
            <label htmlFor="predict-capacity" className="mb-1 block text-xs font-medium text-ink-2">
              {decisionFieldName('triage', 'capacity')} (人が 1
              回に確認する件数。この推論パッケージの既定は {anomaly.capacity} 件。
              {MAX_CAPACITY} 件まで)
            </label>
            <input
              id="predict-capacity"
              type="number"
              min={1}
              max={MAX_CAPACITY}
              value={capacity}
              onChange={(event) => setCapacity(event.target.value)}
              {...invalid('predict-capacity')}
              className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
            />
            <ProblemBelow id="predict-capacity" problem={fieldErrors['predict-capacity']} />
          </div>
          <p className="mt-2 text-xs text-ink-2">
            {ANOMALY_UNSUPPORTED}
            {decisionSourceText(linked)}
          </p>
        </section>
      )}
      {uplift && (
        <section aria-label="配る判断">
          <div className="max-w-xs">
            <label htmlFor="predict-budget" className="mb-1 block text-xs font-medium text-ink-2">
              配る数の上限 (
              {uplift.budget === null
                ? 'この推論パッケージに既定なし'
                : `この推論パッケージの既定は ${uplift.budget} 件`}
              。{MAX_BUDGET.toLocaleString()} 件まで)
            </label>
            <input
              id="predict-budget"
              type="number"
              min={1}
              max={MAX_BUDGET}
              value={budget}
              onChange={(event) => setBudget(event.target.value)}
              {...invalid('predict-budget')}
              className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
            />
            <ProblemBelow id="predict-budget" problem={fieldErrors['predict-budget']} />
          </div>
          <p className="mt-2 text-xs text-ink-2">
            {UPLIFT_UNSUPPORTED}
            {decisionSourceText(linked)}
          </p>
          <p className="mt-1 text-xs text-ink-3">{PREMISE_TEXT}</p>
        </section>
      )}
      {price && (
        <section aria-label="値段の判断">
          <div className="grid gap-3 md:grid-cols-2">
            <div>
              <label
                htmlFor="predict-candidates"
                className="mb-1 block text-xs font-medium text-ink-2"
              >
                {decisionFieldName('price', 'candidates')}{' '}
                (今の値段に対する変える割合の小数をカンマで区切る。0 を含む。
                {MAX_CANDIDATES} 個まで)
              </label>
              <input
                id="predict-candidates"
                value={candidates}
                onChange={(event) => setCandidates(event.target.value)}
                {...invalid('predict-candidates', 'predict-candidates-note')}
                className="h-8 w-full rounded-lg border border-line bg-surface px-2 font-mono text-sm"
              />
              <p id="predict-candidates-note" className="mt-1 text-xs text-ink-3">
                {parsedCandidates.problem
                  ? `この推論パッケージの既定は ${candidatesText(price.candidates)}。`
                  : `% では ${candidatesText(parsedCandidates.values)} (既定はこの推論パッケージの ${candidatesText(price.candidates)})。`}
              </p>
              <ProblemBelow id="predict-candidates" problem={fieldErrors['predict-candidates']} />
            </div>
            <div>
              <label
                htmlFor="predict-max-change"
                className="mb-1 block text-xs font-medium text-ink-2"
              >
                {decisionFieldName('price', 'max_change')} (割合の小数。省けない)
              </label>
              <input
                id="predict-max-change"
                type="number"
                min={0}
                step="any"
                value={maxChange}
                onChange={(event) => setMaxChange(event.target.value)}
                {...invalid('predict-max-change', 'predict-max-change-note')}
                className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
              />
              <p id="predict-max-change-note" className="mt-1 text-xs text-ink-3">
                {parsedMaxChange.value === null
                  ? `この推論パッケージの既定は ${limitText(price.max_change)} (省けない)。`
                  : `% では ${limitText(parsedMaxChange.value)} (既定はこの推論パッケージの ${limitText(price.max_change)})。`}
              </p>
              <ProblemBelow id="predict-max-change" problem={fieldErrors['predict-max-change']} />
            </div>
          </div>
          {!parsedCandidates.problem &&
            outsideCandidates(parsedCandidates.values, parsedMaxChange.value).length > 0 && (
              <p className="mt-2 text-xs text-warning-text">
                上限を超える候補{' '}
                {outsideCandidates(parsedCandidates.values, parsedMaxChange.value)
                  .map(changeText)
                  .join(', ')}{' '}
                は選ばない
                (利益が大きければ、結果の画面に上限を超える候補の方が利益の大きい行として数える)。
              </p>
            )}
          <p className="mt-2 text-xs text-ink-2">
            {priceUnsupportedText()}
            {decisionSourceText(linked)}
          </p>
        </section>
      )}
      {demand && (
        <section aria-label="発注の判断">
          <div className="grid gap-3 md:grid-cols-3">
            <div>
              <label
                htmlFor="predict-shortage"
                className="mb-1 block text-xs font-medium text-ink-2"
              >
                品切れの損 (1 つ足りないときの損。正の数)
              </label>
              <input
                id="predict-shortage"
                type="number"
                min={0}
                step="any"
                value={shortage}
                onChange={(event) => setShortage(event.target.value)}
                {...invalid('predict-shortage', 'predict-shortage-note')}
                className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
              />
              <p id="predict-shortage-note" className="mt-1 text-xs text-ink-3">
                この推論パッケージの既定は {formatNumber(demand.shortage_cost)}
              </p>
              <ProblemBelow id="predict-shortage" problem={fieldErrors['predict-shortage']} />
            </div>
            <div>
              <label
                htmlFor="predict-holding"
                className="mb-1 block text-xs font-medium text-ink-2"
              >
                売れ残りの損 (1 つ余ったときの損。正の数)
              </label>
              <input
                id="predict-holding"
                type="number"
                min={0}
                step="any"
                value={holding}
                onChange={(event) => setHolding(event.target.value)}
                {...invalid('predict-holding', 'predict-holding-note')}
                className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
              />
              <p id="predict-holding-note" className="mt-1 text-xs text-ink-3">
                この推論パッケージの既定は {formatNumber(demand.holding_cost)}
              </p>
              <ProblemBelow id="predict-holding" problem={fieldErrors['predict-holding']} />
            </div>
            <div>
              <label
                htmlFor="predict-max-order"
                className="mb-1 block text-xs font-medium text-ink-2"
              >
                発注の数の上限 (0 以上の整数。省けない)
              </label>
              <input
                id="predict-max-order"
                type="number"
                min={0}
                step={1}
                value={maxOrder}
                onChange={(event) => setMaxOrder(event.target.value)}
                {...invalid('predict-max-order', 'predict-max-order-note')}
                className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
              />
              <p id="predict-max-order-note" className="mt-1 text-xs text-ink-3">
                この推論パッケージの既定は {formatNumber(demand.max_order)}。
              </p>
              <ProblemBelow id="predict-max-order" problem={fieldErrors['predict-max-order']} />
            </div>
          </div>
          <p className="mt-2 text-xs text-ink-2" role="status">
            {tau === null
              ? '損を 2 つとも書くと、水準 τ が決まる。'
              : `水準 τ = ${levelText(tau)} (品切れの損 / (品切れの損 + 売れ残りの損))。学んだ水準は ${levelsText(demand.levels)}。`}
          </p>
          {edge !== null && (
            <p className="mt-1 text-xs text-warning-text">
              水準 τ が学んだ水準の範囲の外なので、端の水準 {levelText(edge)} の分位点を使う
              (分布の端は学んでいないので、見込みの損は少なめに出る)。
            </p>
          )}
          {parsedMaxOrder.value === 0 && (
            <p className="mt-1 text-xs text-warning-text">
              上限が 0 なので、どの商品も発注しない。
            </p>
          )}
          <p className="mt-2 text-xs text-ink-2">
            {baselineText(demand.horizon)}
            {DEMAND_UNSUPPORTED}
            {decisionSourceText(linked)}
          </p>
        </section>
      )}
    </>
  )
  return (
    <>
      <Card title="推論する">
        <form
          className="flex flex-col gap-4"
          onSubmit={(event) => {
            event.preventDefault()
            if (ready) predict.mutate(formKey)
          }}
        >
          {(textual || split) && (
            <div
              role="radiogroup"
              aria-label="推論するデータ"
              className="flex flex-wrap gap-4 text-sm"
            >
              <label className="flex items-center gap-1">
                <input
                  type="radio"
                  name="predict-data"
                  checked={mode === 'file'}
                  onChange={() => setMode('file')}
                />
                ファイル
              </label>
              {textual && (
                <label className="flex items-center gap-1">
                  <input
                    type="radio"
                    name="predict-data"
                    checked={mode === 'texts'}
                    onChange={() => setMode('texts')}
                  />
                  文を書く
                </label>
              )}
              {split && (
                <label className="flex items-center gap-1">
                  <input
                    type="radio"
                    name="predict-data"
                    checked={mode === 'split'}
                    onChange={() => setMode('split')}
                  />
                  元のデータセットのテスト用の分割
                </label>
              )}
            </div>
          )}
          {noise ? (
            <fieldset className="grid gap-3 md:grid-cols-2">
              <legend className="sr-only">作る件数と種</legend>
              <div>
                <label
                  htmlFor="predict-count"
                  className="mb-1 block text-xs font-medium text-ink-2"
                >
                  作る件数 ({maxSamples} 件まで)
                </label>
                <input
                  id="predict-count"
                  type="number"
                  min={1}
                  max={maxSamples}
                  value={count}
                  onChange={(event) => setCount(event.target.value)}
                  {...invalid('predict-count')}
                  className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
                />
                <ProblemBelow id="predict-count" problem={fieldErrors['predict-count']} />
              </div>
              <div>
                <label htmlFor="predict-seed" className="mb-1 block text-xs font-medium text-ink-2">
                  乱数の種 (空なら推論パッケージの種{' '}
                  {description.procedure?.seed ?? description.formula?.seed ?? 0})
                </label>
                <input
                  id="predict-seed"
                  type="number"
                  value={noiseSeed}
                  onChange={(event) => setNoiseSeed(event.target.value)}
                  {...invalid('predict-seed')}
                  className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
                />
                <ProblemBelow id="predict-seed" problem={fieldErrors['predict-seed']} />
              </div>
              <p className="text-xs text-ink-3 md:col-span-2">
                同じ件数と種なら、同じ出力になる。
                {!description.formula && '始まりのノイズは全ての件の分を一度に作るので、'}1
                件の形が大きいと受け付ける件数が減る。
              </p>
            </fieldset>
          ) : useSplit && split ? (
            <section aria-label="テスト用の分割" className="text-sm">
              <p>
                学習に使ったデータセットのテスト用の分割
                {split.rows !== null && ` (${split.rows.toLocaleString()} 行) `}を推論する。
              </p>
              <p
                className="mt-1 break-all font-mono text-xs text-ink-2"
                title={split.dataset ?? undefined}
              >
                {short(split.dataset)}
              </p>
              {split.state === 'changed' && (
                <p className="mt-1 text-xs">
                  学習の後にデータセットが書き出し直されている。学習に使った行が混ざっているかもしれないので、この分割で良い結果が出ても結論は変えない。
                  確かめるには、今のデータセットで学習し直す。
                </p>
              )}
              <p className="mt-1 text-xs text-ink-3">
                {split.state === 'same' ? '学習に使わなかった行' : 'テスト用に分けた行'}
                を、前処理を済ませた列のまま推論する。目的変数の列があるので、結果からバックテストと予測誤差の測り直しもできる
                (前処理の前の列が無いので、何期も先の予測はせず、列の重要度と行ごとの理由も求めない)。
              </p>
            </section>
          ) : mode !== 'texts' ? (
            <div>
              <PathField
                id="predict-source"
                label={
                  readyModel
                    ? '推論する画像 (画像のファイルか、画像を並べたフォルダ)'
                    : group
                      ? groupInput(group).label
                      : anomaly
                        ? `異常スコアを出す行の表 (前処理に必要な元の列と行の id の列 ${anomaly.id} があるファイル)`
                        : uplift
                          ? `効果を見積もる行の表 (前処理に必要な元の列と行の id の列 ${uplift.id} があるファイル)`
                          : price
                            ? `値段を選ぶ商品の表 (前処理に必要な元の列、値段の列 ${price.price}、行の id の列 ${price.id} があるファイル)`
                            : demand
                              ? `発注の数を決める日ごとの記録の表 (商品の id の列 ${demand.product}、日付の列 ${demand.date}、販売数の列 ${demand.units}、行の id の列 ${demand.id} があるファイル)`
                              : points.length > 0
                                ? '値を知りたい座標の表 (1 行に 1 つの座標を書いたファイル)'
                                : takes.length > 0
                                  ? takesLabel(takes, byTable)
                                  : (filesLabel(description) ??
                                    besideLabel(description, bundle.given_side) ??
                                    givenLabel(bundle.given_table) ??
                                    graphLabel(tables) ??
                                    sideLabel(bundle.given_side) ??
                                    pairLabel(bundle.given_pair) ??
                                    sourceLabel(description.items?.input_kind, description.kind))
                }
                value={source}
                onChange={(value) => {
                  setSource(value)
                  // 分割を見つける前に書き始めたら, 見つけた後もファイルのままにする
                  // (書いている欄を分割に替えて隠さないため)
                  if (picked === null) setMode('file')
                }}
                hint={
                  readyModel
                    ? '重みの説明の前処理 (大きさ、切り出し、正規化) をかけ、種類の名前と信頼度を出す。読めない画像は理由を付けて飛ばす。'
                    : group
                      ? groupInput(group).hint
                      : anomaly
                        ? '学習のときと同じ前処理をかけ、行ごとに異常スコアを出す。前処理の後に欠損値のある行は理由を付けて飛ばす。'
                        : uplift
                          ? `学習のときと同じ前処理をかけ、行ごとに効果を見積もる。処置の列 ${uplift.treatment} と結果の列は必要ない (あれば評価を数え直す)。前処理の後に欠損値のある行は理由を付けて飛ばす。`
                          : price
                            ? `1 行を 1 つの商品の今の状態とし、値段の列を今の値段にして、候補の値段ごとに販売数を予測する。販売数の列 ${price.units} は必要ない (あれば誤差を数え直す)。前処理の後に欠損値のある行と、値段か原価の読めない行は理由を付けて飛ばす。`
                            : demand
                              ? `学習のときと同じ形の日ごとの記録 (前処理に必要な元の列${demand.stock ? `、在庫の数の列 ${demand.stock}` : ''})。商品ごとに最も遅い日を発注を決める日とし、その日の販売数は必要ない。過去の販売数の列を作るため、前の日までの記録も入れる。前処理の後に欠損値のある商品と、在庫の数の読めない商品は理由を付けて飛ばす。`
                              : points.length > 0
                                ? '答えの列を、渡した表に足して返す。数でない行と空の行は理由を付けて飛ばす。'
                                : takes.length > 0
                                  ? takesHint(takes)
                                  : takenFiles(description).length > 0
                                    ? filesHint(description)
                                    : givenText !== null
                                      ? givenText
                                      : outputForm === ARRAY_FORM
                                        ? arraySourceHint(
                                            description.kind,
                                            isUncompared(description.formula),
                                          )
                                        : description.items
                                          ? '学習のときと同じ 1 件の扱いをかける (撮影は同じ正規化も)。読めない件は理由を付けて飛ばす。'
                                          : reads
                                            ? '目的変数の列は有っても無くてもかまわない。ファイルを選ぶと、学習のときと同じ読み方で読めるかを下の欄で確認する。'
                                            : '目的変数の列は有っても無くてもかまわない。学習のときと同じ読み方で読む。'
                }
              />
              <GivenExample table={bundle.given_table} />
              <GraphTables tables={tables} />
              {points.length > 0 && (
                <div className="mt-3">
                  <PointsFields points={points} chosen={pointColumns} onChange={setPointColumns} />
                </div>
              )}
              {takes.length > 0 && description.formula?.sample && (
                <p className="mt-1 text-xs text-ink-2">
                  学習と同じ式で作った値の見本がある。
                  <button
                    type="button"
                    className="text-accent-text underline"
                    onClick={() => setSource(`${bundle.path}/${description.formula?.sample}`)}
                  >
                    見本を使う
                  </button>
                </p>
              )}
              {selects && (
                <div className="mt-3">
                  <TakesFields takes={listed} chosen={takeColumns} onChange={setTakeColumns} />
                </div>
              )}
              {reads && (
                <ReadingPanel
                  target={{ bundle: bundle.id }}
                  source={source}
                  onOptions={onOptions}
                />
              )}
              {splittable && !split && testSplit.data?.experiment && testSplit.data.reason && (
                <p className="mt-1 text-xs text-ink-3">
                  元のデータセットのテスト用の分割は選べない: {testSplit.data.reason}
                </p>
              )}
              {bundle.sample_input && (
                <p className="mt-1 text-xs text-ink-2">
                  見本の推論パッケージ。
                  <button
                    type="button"
                    className="text-accent-text underline"
                    onClick={() => {
                      // 時系列の見本は先の行を持つので, 先まで予測するのが既定
                      setSource(bundle.sample_input ?? '')
                      if (canForecast) setAhead(true)
                    }}
                  >
                    {description.items
                      ? '見本の新しいデータ (画像を並べたフォルダ) を使う'
                      : '見本の新しいデータ (目的変数の列の無い表) を使う'}
                  </button>
                  {bundle.sample_past && (
                    <>
                      {' '}
                      ·{' '}
                      <button
                        type="button"
                        className="text-accent-text underline"
                        onClick={() => {
                          // 過去のデータは目的の列があるので, 1 つ先の予測でたどり直せる
                          setSource(bundle.sample_past ?? '')
                          setAhead(false)
                        }}
                      >
                        見本の過去のデータ (目的変数の列あり。バックテストできる) を使う
                      </button>
                    </>
                  )}
                </p>
              )}
            </div>
          ) : (
            <div>
              <label htmlFor="predict-texts" className="mb-1 block text-xs font-medium text-ink-2">
                推論する文 (1 行に 1 つ)
              </label>
              <textarea
                id="predict-texts"
                value={texts}
                onChange={(event) => setTexts(event.target.value)}
                rows={6}
                className="w-full rounded-lg border border-line bg-surface p-2 text-sm"
              />
            </div>
          )}
          {kindFirst && kindFields}
          {predict.error && predict.variables === formKey && <ErrorBox error={predict.error} />}
          {picking && (
            <ArrayPicks
              key={stopped}
              bundleId={bundle.id}
              source={stopped}
              onOptions={setArrayOptions}
            />
          )}
          <div className="flex justify-end">
            <Button
              type="submit"
              variant="primary"
              icon={Play}
              disabled={!ready || predict.isPending}
              aria-describedby={describedBy(adjustProblems.length > 0 && 'predict-adjust-problem')}
            >
              {predict.isPending ? '推論しています…' : '推論する'}
            </Button>
          </div>
          {adjustProblems.length > 0 && (
            <p id="predict-adjust-problem" className="text-right text-sm text-critical-text">
              「調整する」の欄に直すところがあるので、推論できない。
            </p>
          )}
        </form>
      </Card>
      <Fold
        title="調整する"
        summary={[changed > 0 ? `${changed} 項目を変えた` : '既定のまま', adjustNote]
          .filter(Boolean)
          .join('、')}
        defaultOpen={adjustOpen}
      >
        <div className="flex flex-col gap-4">
          {adjustTop}
          {canForecast && mode === 'file' && (
            <div className="flex items-start gap-2 text-sm">
              <input
                id="predict-ahead"
                type="checkbox"
                className="mt-1"
                checked={ahead}
                aria-describedby="predict-ahead-note"
                onChange={(event) => setAhead(event.target.checked)}
              />
              <div>
                <label htmlFor="predict-ahead">何期も先まで予測する</label>
                {linked?.horizon != null && linked.horizon > 1 && (
                  <p className="text-xs text-ink-2">問題では {linked.horizon} 期先まで予測する。</p>
                )}
                <p id="predict-ahead-note" className="text-xs text-ink-3">
                  目的変数の列が空の先の行を、予測した値を次の行の過去の値に使いながら、系列ごとに順に予測する。結果は先の行だけで、何期先かを
                  step に出す (先の期ほどエラーが積み重なる)。
                </p>
              </div>
            </div>
          )}
          {group && (
            <p className="text-xs text-ink-2">
              {clusterUnsupported(clusterUnit(group.extract?.kind))}
              {group.extract
                ? FEATURE_CLUSTER_NO_PROBLEM
                : group.features === null
                  ? READY_CLUSTER_NO_PROBLEM
                  : CLUSTER_NO_PROBLEM}
            </p>
          )}
          {outputForm === SEGMENTS_FORM && (
            <p className="text-xs text-ink-2">{SEGMENTS_UNSUPPORTED}</p>
          )}
          {outputForm === AUDIO_FORM && (
            <p className="text-xs text-ink-2">{audioUnsupported(!!description.formula)}</p>
          )}
          {outputForm === ARRAY_FORM && (
            <p className="text-xs text-ink-2">
              {arrayUnsupported(isUncompared(description.formula))}
            </p>
          )}
          {!column &&
            !group &&
            !anomaly &&
            !uplift &&
            !price &&
            !demand &&
            outputForm !== SEGMENTS_FORM &&
            outputForm !== AUDIO_FORM &&
            outputForm !== ARRAY_FORM && (
              <p className="text-xs text-ink-2">
                この推論パッケージの出力は{formName(outputForm)}
                なので、結論は推論した件数だけ。結論の決め方と意思決定は使えない。
              </p>
            )}
          {readyModel && <p className="text-xs text-ink-2">{READY_UNSUPPORTED}</p>}
          {multi && (
            <p className="text-xs text-ink-2">
              {`この推論パッケージは ${targets.length} つの値 (${targets.join('、')}) をまとめて予測する。予測の表の prediction:<列> に列ごとの予測が出る。結論は最初の列 ${targets[0]} で出す。結論の決め方と意思決定は使えない。`}
            </p>
          )}
          {column && !readyModel && !multi && (
            <section aria-label="意思決定">
              <h3 className="mb-2 text-xs font-semibold text-ink-2">
                意思決定 (任意。だから何をするか。結果の画面で変えて決め直せる)
              </h3>
              {linked && (
                <p className="mb-2 text-xs text-ink-3">
                  {!linked.handled
                    ? `「${linked.name}」: ${linked.text}`
                    : linked.decision
                      ? `問題「${linked.name}」の損得と結論の決め方を既定にしている。`
                      : `問題「${linked.name}」は${linked.text} ので、意思決定は空にしている。`}
                </p>
              )}
              <DecisionEditor
                form={decisionForm}
                onChange={setDecisionForm}
                task={description.task}
                classes={description.classes}
                idBase="predict-decision"
              />
            </section>
          )}
          {column && !multi && (
            <section aria-label="結論の決め方">
              <h3 className="mb-2 text-xs font-semibold text-ink-2">
                結論の決め方 (結果の画面で変えて出し直せる)
              </h3>
              <RulesEditor
                form={form}
                onChange={setForm}
                task={description.task}
                classes={description.classes}
                columns={[]}
                suggestions={[
                  ...(description.text_column ? [description.text_column] : []),
                  ...description.features,
                ]}
                idBase="predict"
              />
              <FieldProblems idBase="predict" problems={formProblems} />
            </section>
          )}
          {!kindFirst && kindFields}
        </div>
      </Fold>
    </>
  )
}

/**
 * ランキングの推論パッケージで, ユーザー (書くか表のファイル), 件数 K, 前に反応した品物を除くか,
 * 正解の反応の表 (任意) を選んで並べる. 結論の決め方と意思決定は使えない
 */
function RankPredictCard({
  bundle,
  rank,
}: {
  bundle: Bundle
  rank: NonNullable<Description['rank']>
}) {
  const api = useApi()
  const navigate = useNavigate()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  const [mode, setMode] = useState<'users' | 'file'>('users')
  const [users, setUsers] = useState('')
  const [source, setSource] = useState('')
  const [k, setK] = useState(String(rank.k))
  const [exclude, setExclude] = useState(false)
  const [seen, setSeen] = useState('')
  const [truth, setTruth] = useState('')
  const written = rankUsers(users)
  // 件数のエラーは欄の下に, 除くかと表の組み合わせのエラーは欄の並びの下に出す
  const kProblem = rankKProblem(k)
  const formProblems =
    exclude && !seen.trim()
      ? ['前に反応したアイテムを除くときは、前に反応したアイテムの表を選ぶ。']
      : []
  const problems = [...(kProblem ? [kProblem] : []), ...formProblems]
  const columns = rankColumnsText(rank.columns)
  const predict = useMutation({
    // 送ったときの欄の目印 (欄を変えたら前のエラーを出さないため)
    mutationFn: (_key: string) =>
      api.predict(bundle.id, {
        ...(mode === 'users' ? { users: written } : { source: source.trim() }),
        ...(k.trim() ? { k: Number(k) } : {}),
        ...(exclude ? { seen: seen.trim() } : {}),
        ...(truth.trim() ? { truth: truth.trim() } : {}),
      }),
    onSuccess: (result) => {
      client.invalidateQueries({ queryKey: ['results'] })
      // 結果の有無は推論の段階の次の 1 手を変えるので, ML-Studio に進みを読み直してもらう
      onProgressChange()
      navigate(`/results/${result.id}`)
    },
  })
  const formKey = JSON.stringify([mode, users, source, k, exclude, seen, truth])
  const ready =
    (mode === 'users' ? written.length > 0 : source.trim() !== '') && problems.length === 0
  return (
    <Card title="ユーザーごとに並べる">
      <form
        className="flex flex-col gap-4"
        onSubmit={(event) => {
          event.preventDefault()
          if (ready) predict.mutate(formKey)
        }}
      >
        <div role="radiogroup" aria-label="並べるユーザー" className="flex gap-4 text-sm">
          <label className="flex items-center gap-1">
            <input type="radio" checked={mode === 'users'} onChange={() => setMode('users')} />
            ユーザーを書く
          </label>
          <label className="flex items-center gap-1">
            <input type="radio" checked={mode === 'file'} onChange={() => setMode('file')} />
            ユーザーの表のファイル
          </label>
        </div>
        {mode === 'users' ? (
          <div>
            <label htmlFor="rank-users" className="mb-1 block text-xs font-medium text-ink-2">
              並べるユーザー (1 行に 1 人。学習用の反応にいたユーザーの値)
            </label>
            <textarea
              id="rank-users"
              value={users}
              onChange={(event) => setUsers(event.target.value)}
              rows={5}
              className="w-full rounded-lg border border-line bg-surface p-2 font-mono text-sm"
            />
          </div>
        ) : (
          <PathField
            id="rank-source"
            label={`ユーザーの表 (ユーザー列 ${rank.columns.user} がある CSV、TSV、Parquet)`}
            value={source}
            onChange={setSource}
            pickFiles
            hint="表の上の行のユーザーから順に並べ、結果の表もその順になる。値は文字のまま読む (007 は 7 にならない)。"
          />
        )}
        <div className="max-w-xs">
          <label htmlFor="rank-k" className="mb-1 block text-xs font-medium text-ink-2">
            並べる件数 K (既定はこの推論パッケージの {rank.k} 件。{MAX_RANK_K} 件まで)
          </label>
          <input
            id="rank-k"
            type="number"
            min={1}
            max={MAX_RANK_K}
            value={k}
            onChange={(event) => setK(event.target.value)}
            aria-invalid={kProblem ? true : undefined}
            aria-describedby={kProblem ? 'rank-k-problem' : undefined}
            className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
          />
          <ProblemBelow id="rank-k" problem={kProblem} />
        </div>
        <div className="flex flex-col gap-2">
          <div className="flex items-start gap-2 text-sm">
            <input
              id="rank-exclude"
              type="checkbox"
              className="mt-1"
              checked={exclude}
              aria-describedby="rank-exclude-note"
              onChange={(event) => setExclude(event.target.checked)}
            />
            <div>
              <label htmlFor="rank-exclude">前に反応したアイテムを除く</label>
              <p id="rank-exclude-note" className="text-xs text-ink-3">
                前に反応したアイテムの表を見て、各ユーザーが反応したアイテムを除いて並べる。除くとアイテムが残らないユーザーは理由を付けて並べない。
              </p>
            </div>
          </div>
          {exclude && (
            <PathField
              id="rank-seen"
              label={`前に反応したアイテムの表 (列 ${columns})`}
              value={seen}
              onChange={setSeen}
              pickFiles
              hint={reactionRuleText(rank.columns)}
            />
          )}
        </div>
        <PathField
          id="rank-truth"
          label={`正解の反応の表 (任意。並べた後の反応。列 ${columns})`}
          value={truth}
          onChange={setTruth}
          pickFiles
          hint={`渡すと、上位 K 件に入った正解から ${metricName('recall_at_k')} と ${metricName('ndcg')} を数える (前に反応したアイテムを除くときは、そのアイテムを正解から除く)。`}
        />
        <p className="text-xs text-ink-2">
          {RANK_UNSUPPORTED}
          {RANK_NO_PROBLEM}
        </p>
        <FieldProblems idBase="rank" problems={formProblems} />
        {predict.error && predict.variables === formKey && <ErrorBox error={predict.error} />}
        <div className="flex justify-end">
          <Button
            type="submit"
            variant="primary"
            icon={Play}
            disabled={!ready || predict.isPending}
            aria-describedby={describedBy(...problemIds('rank', formProblems))}
          >
            {predict.isPending ? '並べています…' : '並べる'}
          </Button>
        </div>
      </form>
    </Card>
  )
}

/**
 * 検索の推論パッケージの推論の欄 (問いの写真と返す件数. 結論の決め方と意思決定は使わない).
 * 返す件数の既定は推論パッケージの値 (問題の設定は読まない)
 */
function SearchPredictCard({
  bundle,
  search,
}: {
  bundle: Bundle
  search: NonNullable<Description['search']>
}) {
  const api = useApi()
  const navigate = useNavigate()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  const [source, setSource] = useState('')
  const [k, setK] = useState(() => String(search.k))
  const kProblem = rankKProblem(k)
  const predict = useMutation({
    // 送ったときの欄の目印 (欄を変えたら前のエラーを出さないため)
    mutationFn: (_key: string) =>
      api.predict(bundle.id, {
        source: source.trim(),
        ...(k.trim() ? { k: Number(k) } : {}),
      }),
    onSuccess: (result) => {
      client.invalidateQueries({ queryKey: ['results'] })
      // 結果の有無は推論の段階の次の 1 手を変えるので, ML-Studio に進みを読み直してもらう
      onProgressChange()
      navigate(`/results/${result.id}`)
    },
  })
  const formKey = JSON.stringify([source, k])
  const ready = source.trim() !== '' && kProblem === null
  return (
    <Card title="似た写真を探す">
      <form
        className="flex flex-col gap-4"
        onSubmit={(event) => {
          event.preventDefault()
          if (ready) predict.mutate(formKey)
        }}
      >
        <PathField
          id="search-source"
          label="クエリの写真 (画像のファイルかフォルダ)"
          value={source}
          onChange={setSource}
          pickFiles
          hint="写真ごとに、索引の写真から見た目の近い順に返す。索引と中身が同じ写真は除く。"
        />
        <div className="max-w-xs">
          <label htmlFor="search-k" className="mb-1 block text-xs font-medium text-ink-2">
            返す件数 K (この推論パッケージの既定は {search.k} 件。{MAX_RANK_K} 件まで)
          </label>
          <input
            id="search-k"
            type="number"
            min={1}
            max={MAX_RANK_K}
            value={k}
            onChange={(event) => setK(event.target.value)}
            aria-invalid={kProblem ? true : undefined}
            aria-describedby={kProblem ? 'search-k-problem' : undefined}
            className="h-8 w-full rounded-lg border border-line bg-surface px-2 text-sm"
          />
          {kProblem && (
            <FieldError id="search-k-problem">
              {kProblem.replace('並べる件数', plainDecisionFieldName('k'))}
            </FieldError>
          )}
        </div>
        <p className="text-xs text-ink-2">
          結論の決め方と意思決定の代わりに、クエリの写真ごとの近い写真の一覧と 1
          件のクエリの待ち時間を出す
          {search.max_latency_ms !== null &&
            ` (待ち時間の上限 ${search.max_latency_ms.toLocaleString()} ms を超えたクエリを数える)`}
          。返す件数の既定は推論パッケージを作ったときの値。
        </p>
        {predict.error && predict.variables === formKey && <ErrorBox error={predict.error} />}
        <div className="flex justify-end">
          <Button
            type="submit"
            variant="primary"
            icon={Play}
            disabled={!ready || predict.isPending}
          >
            {predict.isPending ? '探しています…' : '探す'}
          </Button>
        </div>
      </form>
    </Card>
  )
}

/** 推論パッケージの説明, 推論, 過去の結果 */
export function BundlePage() {
  const short = useShortPath()
  const api = useApi()
  const { id = '' } = useParams()
  const navigate = useNavigate()
  const client = useQueryClient()
  const bundle = useQuery({ queryKey: ['bundles', id], queryFn: () => api.bundle(id) })
  const results = useQuery({ queryKey: ['results', id], queryFn: () => api.results(id) })
  // 問題の設定の欄を出さない推論パッケージ (雑音だけ, 並べる, 群分け) は問題の設定を読まない.
  // 出すかは API が推論パッケージの種類から決めた値 (種類の並びを API の 1 か所に置くため) を, パッケージか一覧の読んだ値から取る.
  // 分からない間は推論パッケージと並べて読む (推論の欄を 1 往復早く出すため.
  // 読まない種類の推論パッケージなら, サーバーは問題の設定を読まずに空の状態を返す)
  const listed = client.getQueryData<Bundle[]>(['bundles'])?.find((item) => item.id === id)
  const noProblem = (bundle.data?.uses_problem ?? listed?.uses_problem) === false
  // ML-Studio で選んだ問題は推論パッケージの上に候補が無い場合の候補にする
  const { project, onProgressChange } = useStage()
  // 開いた推論パッケージが選んだ問題の物か (一覧の行で, 一覧の絞りと同じ規則で調べる).
  // 一覧を読めない間と読めなかったときは出さない (失敗でも前の値が残るので isError を見る)
  const list = useQuery({ queryKey: ['bundles'], queryFn: api.bundles, enabled: project !== null })
  const listedRow = list.isError ? undefined : list.data?.find((item) => item.id === id)
  const otherProblem =
    project !== null && listedRow !== undefined && !belongsToProject(listedRow, project)
  // 作るときに ML-Studio で選んだ問題をつなげなかった理由 (作った直後だけ)
  const location = useLocation()
  const arrival = location.state as {
    problemNote?: string
    problemLinked?: boolean
    /** つないだ問題の名前 (読めなければ null. 識別子は渡さない) */
    problemName?: string | null
    registered?: boolean
    autoRegistered?: boolean
    /** 開いて始める欄 (結果の画面の「前提を直す」から来たときは ② 調整する欄) */
    open?: 'adjust'
    /** 言語モデルに書かせるファイルと文の列 (結果の画面の「全ての件に書かせる」から来たとき) */
    asked?: AskedState
  } | null
  const problemNote = arrival?.problemNote
  // 実験の一覧から登録したときにつないだ問題 (登録した直後だけ)
  const problemLinked = arrival?.problemLinked === true
  // ML-Studio から開いたときに自動で登録した直後か
  const autoRegistered = arrival?.autoRegistered === true
  // 結果の画面の「前提を直す」から来たか (判断の欄のある ② 調整する欄を開いて始める).
  // 開いた直後の値だけを使い, 下で履歴の state から open を外す
  const [adjustOpen] = useState(() => arrival?.open === 'adjust')
  // state は履歴の項目に残るので, 外さないと戻る操作や再読み込みのたびに ② が開く.
  // 他の値 (作った直後の通知など) は残す
  const { pathname, search, hash } = location
  useEffect(() => {
    if (arrival?.open === undefined) return
    const { open: _open, ...rest } = arrival
    navigate(pathname + search + hash, {
      replace: true,
      state: Object.keys(rest).length > 0 ? rest : null,
    })
  }, [arrival, navigate, pathname, search, hash])
  const problem = useQuery({
    queryKey: ['bundle-problem', id, project],
    queryFn: () => api.bundleProblem(id, project),
    enabled: !noProblem,
    // ML-Studio で選び直す間も同じ推論パッケージの前の値を出し続ける (推論の欄を外して打ちかけを消さないため)
    placeholderData: (previous, previousQuery) =>
      previousQuery?.queryKey[1] === id ? previous : undefined,
  })
  const remove = useMutation({
    mutationFn: () => api.deleteBundle(id),
    onSuccess: () => {
      // 消した推論パッケージは取り直さずに外し, 一覧だけを読み直す
      client.removeQueries({ queryKey: ['bundles', id] })
      client.removeQueries({ queryKey: ['bundle-problem', id] })
      client.invalidateQueries({ queryKey: ['bundles'], exact: true })
      client.invalidateQueries({ queryKey: ['progress'] })
      onProgressChange()
      navigate('/')
    },
  })
  if (bundle.isPending || bundle.error) {
    return <PageStatus id={id} thing="推論パッケージ" error={bundle.error} />
  }
  const data = bundle.data
  // 問題のカードは ② 調整する欄の頭に置く (つなぐと推論の既定が変わるが, つながなくても推論できるため)
  // 問題の欄. 問題のファイルを読めないときはエラーなので ① 決める欄に出し, それ以外は ② 調整する欄の
  // 頭に置く (つなぐと推論の既定が変わるが, つながなくても推論できるため)
  const problemState = !noProblem ? problem.data : undefined
  const problemBroken =
    !!problemState && !problemState.linked && !!problemState.path && !!problemState.error
  const problemView = problemState && data.description && (
    <ProblemCard bundleId={data.id} state={problemState} />
  )
  const problemCard = problemBroken ? null : problemView
  // 推論パッケージとの食い違いの件数 (② のたたんだ行に出す)
  const issueCount = problemState?.linked?.issues.length ?? 0
  const adjustNote = issueCount > 0 ? `食い違い ${issueCount} 件` : null
  return (
    <>
      <PageHeader
        title={
          <span title={data.name}>
            {bundleLabel(data.name, {
              target: data.description?.target,
              task: data.description?.task,
            })}
          </span>
        }
        // 保存場所のパスは見出しに出さず, ③ 詳しく見る欄の推論パッケージの説明に置く
        // (使う人が最初に読む所に, 長いパスを並べないため)
        breadcrumb={<Crumbs />}
        actions={
          <MoreMenu
            actions={[
              {
                label: data.managed ? '消す' : '登録を外す',
                danger: true,
                disabled: remove.isPending,
                onSelect: () => {
                  const message = data.copied_from
                    ? 'この推論パッケージを消しますか (学習の実験からコピーした推論パッケージなので、コピーを消す。コピー元の実験の推論パッケージは残る。結果は残る)'
                    : data.managed
                      ? `この推論パッケージを消しますか (${STAGE_NAMES.infer}の段階が作った推論パッケージなので、ファイルも消す。結果は残る)`
                      : '登録を外しますか (推論パッケージのファイルは残ります)'
                  if (window.confirm(message)) remove.mutate()
                },
              },
            ]}
          />
        }
      />
      {remove.error && <ErrorBox error={remove.error} />}
      {otherProblem && (
        <div role="status" className="mb-4 flex flex-wrap items-center gap-3 text-sm text-ink-2">
          <p>開いている推論パッケージは選んだ問題のものではありません。</p>
          <Button onClick={() => navigate('/')}>推論パッケージの一覧へ</Button>
        </div>
      )}
      {autoRegistered && (
        <p role="status" className="mb-4 text-sm text-ink-2">
          学習した最も新しい実験 (比べる相手を明らかに下回った実験を除く)
          の推論パッケージを登録しました。他の実験を使うときは、推論パッケージの一覧の「推論パッケージを足す」→「実験の一覧から登録」で選んでください。
        </p>
      )}
      {problemNote && (
        <p role="status" className="mb-4 text-sm text-ink-2">
          選んだ問題につながずに{arrival?.registered ? '登録しました' : '作りました'}: {problemNote}
        </p>
      )}
      {problemLinked && (
        <p role="status" className="mb-4 text-sm text-ink-2">
          {chosenProblem(arrival?.problemName)}
          につなぎました。問題の設定を直すと、{STAGE_NAMES.infer}の段階が古いと判定されます
          (外すときは「調整する」の「問題」の欄で外します)。
        </p>
      )}
      {!data.ok || !data.description ? (
        <div className="flex min-w-0 flex-col gap-2">
          <ErrorBox error={`推論パッケージを読めません: ${data.error ?? ''}`} live={false} />
          {/* 読めないときは ③ を出さないので, 確認する場所をここに出す (エラーの文にパスが入っていれば省く) */}
          {data.path && !(data.error ?? '').includes(data.path) && (
            <p className="text-sm break-all text-ink-2">
              保存場所: <span className="font-mono">{data.path}</span>
            </p>
          )}
        </div>
      ) : (
        <div className="flex min-w-0 flex-col gap-4">
          {/* ① 決める欄. 実験の記録と合わない推論パッケージは推論の前に気付けるように上に出す */}
          {data.description.check?.matches === false && (
            <ErrorBox
              error="この推論パッケージで推論した検証用の評価が、実験の記録と合いません。予測が誤っている可能性があります (「詳しく見る」の「推論パッケージの説明」を見てください)。"
              live={false}
            />
          )}
          {/* 学習済みの重みのライセンス (説明に無い前のキャッシュは学習済みのモデルの警告だけ) */}
          {data.description.licenses?.length ? (
            <WeightLicenses licenses={data.description.licenses} />
          ) : (
            data.description.ready && <ReadyNotices ready={data.description.ready} />
          )}
          <OutputNotices
            target={data.description.target_info}
            warnings={data.description.pretrained_warnings}
            unit={data.unit_note}
          />
          {data.description.formula && (
            <FormulaValuesCard
              formula={data.description.formula}
              values={data.formula_values ?? []}
              noise={data.description.kind === 'noise'}
            />
          )}
          {!noProblem && problem.isPending && (
            <p role="status" className="text-xs text-ink-3">
              問題を読んでいます…
            </p>
          )}
          {!noProblem && problem.error && (
            <ErrorBox error={problem.error} live={false}>
              <p className="mt-1 text-xs text-ink-2">
                推論の既定はこの推論パッケージの既定値。
                <button
                  type="button"
                  className="text-accent-text underline"
                  onClick={() => void problem.refetch()}
                >
                  再読み込み
                </button>
              </p>
            </ErrorBox>
          )}
          {problemBroken && problemView}
          {/* 問題の設定を読み終えてから, その値を既定にして出す. ② 調整する欄は推論の欄の中で置く
              (推論の欄の選択肢を持つため). 並べるとき (ランキング) は問題のカードだけを置く.
              検索は問題の設定を読まないので, 推論の欄だけを置く */}
          {data.description.search ? (
            <SearchPredictCard bundle={data} search={data.description.search} />
          ) : data.description.language ? (
            <>
              <AskCard bundle={data} language={data.description.language} start={arrival?.asked} />
              {problemCard && (
                <Fold title="調整する" summary={adjustNote ?? '既定のまま'}>
                  {problemCard}
                </Fold>
              )}
            </>
          ) : data.description.rank ? (
            <>
              <RankPredictCard bundle={data} rank={data.description.rank} />
              {problemCard && (
                <Fold title="調整する" summary={adjustNote ?? '既定のまま'}>
                  {problemCard}
                </Fold>
              )}
            </>
          ) : (
            (noProblem || !problem.isPending) && (
              <PredictCard
                bundle={data}
                description={data.description}
                linked={noProblem ? null : (problem.data?.linked ?? null)}
                adjustTop={problemCard}
                adjustNote={adjustNote}
                adjustOpen={adjustOpen}
              />
            )
          )}
          {sideKind(data) && <SideBySideCard bundle={data} />}
          {/* ③ 詳しく見る欄 */}
          <Fold title="詳しく見る">
            <div className="flex min-w-0 flex-col gap-4">
              <Card title="推論パッケージの説明">
                <DescriptionView description={data.description} />
                <dl className="mt-3 text-sm" aria-label="保存場所">
                  <div className="flex flex-wrap gap-x-2">
                    <dt className="text-ink-3">保存場所</dt>
                    <dd className="font-mono break-all" title={data.path}>
                      {short(data.path)}
                    </dd>
                  </div>
                  {data.copied_from && (
                    <div className="flex flex-wrap gap-x-2">
                      <dt className="text-ink-3">コピー元の学習の実験</dt>
                      <dd className="font-mono break-all" title={data.copied_from}>
                        {short(data.copied_from)}
                      </dd>
                    </div>
                  )}
                </dl>
                {data.description.uncertainty?.restorable && <RestoreButton bundle={data} />}
              </Card>
              {data.description.group && <GroupLearnedCard group={data.description.group} />}
              {data.description.anomaly && (
                <Card title="実験の評価">
                  <AnomalyEvaluationsTable evaluations={data.description.anomaly.evaluations} />
                </Card>
              )}
              {data.description.price && (
                <Card title="実験の評価">
                  <PriceEvaluationsView evaluations={data.description.price.evaluations} />
                </Card>
              )}
              {data.description.demand && (
                <Card title="実験の評価">
                  <DemandEvaluationsView evaluations={data.description.demand.evaluations} />
                </Card>
              )}
              {data.description.uplift && (
                <Card title="実験の評価">
                  <UpliftEvaluationsView
                    evaluations={data.description.uplift.evaluations}
                    curves={data.description.uplift.curves}
                    k={data.description.uplift.k}
                  />
                </Card>
              )}
              {/* バージョン 3 からの項目 (バージョン 2 までの推論パッケージは前と同じ画面) */}
              {(data.description.format_version ?? 0) >= 3 && (
                <Card title="役割と出力">
                  <OutputView description={data.description} modelLoaded={!!data.model_loaded} />
                </Card>
              )}
              <CompareResultsCard
                title="この推論パッケージの結果"
                results={results}
                showBundle={false}
                hint={`結果を 2 つから ${MAX_COMPARE} つ選ぶと、結論、判断の内訳、意思決定を並べて比べる。`}
              />
            </div>
          </Fold>
        </div>
      )}
    </>
  )
}

/** 予測誤差を測った分割の文 (recent は測り直した実績. 他は分割の名前) */
function splitText(split: string | null | undefined): string {
  if (!split) return '-'
  if (split === 'recent') return '測り直した実績'
  const name = splitName(split)
  return name === split ? split : `${name}の分割`
}

/** 予測誤差の記録の要約の文 */
function UncertaintyText({ summary }: { summary: UncertaintySummary }) {
  const where = splitText(summary.split)
  const when = summary.measured_at ? ` (${summary.measured_at.slice(0, 16).replace('T', ' ')})` : ''
  return (
    <>
      {where}
      {when}
      {summary.rows != null && ` の ${summary.rows.toLocaleString()} 行`}で測った
      {summary.kind && `。${summary.kind === 'relative' ? '比' : '差'}の形`}
      {summary.coverage &&
        `。80 % の幅がテスト用の分割を覆った割合 ${(summary.coverage['80'] * 100).toFixed(1)} %`}
      {summary.ece != null && `。確率のずれ ${(summary.ece * 100).toFixed(1)} ポイント`}
      {!!summary.steps_measured &&
        `。何期も先の予測誤差は ${summary.steps_measured} 期先まで期ごと`}
      {!!summary.horizon &&
        !summary.steps_measured &&
        `。何期も先の予測誤差は ${summary.horizon} 期先まで測ろうとしたが、測れる行が少なく測れなかった`}
      {summary.groups &&
        `。${summary.groups.column ?? '-'} ごとに ${summary.groups.count} 種類で測った (20 行より少ない種類は全ての行の予測誤差)`}
      。
    </>
  )
}

/** 測り直した予測誤差を, 推論パッケージを作ったときの記録に戻すボタン */
function RestoreButton({ bundle }: { bundle: Bundle }) {
  const api = useApi()
  const client = useQueryClient()
  const { onProgressChange } = useStage()
  const restore = useMutation({
    mutationFn: () => api.restoreUncertainty(bundle.id),
    onSuccess: () => {
      client.invalidateQueries({ queryKey: ['bundles'] })
      client.invalidateQueries({ queryKey: ['progress'] })
      onProgressChange()
    },
  })
  return (
    <div className="mt-2">
      <Button
        icon={Undo2}
        disabled={restore.isPending}
        onClick={() =>
          window.confirm('予測誤差の記録を、推論パッケージを作ったときの記録に戻しますか') &&
          restore.mutate()
        }
      >
        {restore.isPending ? '戻しています…' : '予測誤差を作ったときの記録に戻す'}
      </Button>
      {restore.error && <ErrorBox error={restore.error} />}
    </div>
  )
}
