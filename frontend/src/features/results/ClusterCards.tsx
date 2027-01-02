import clsx from 'clsx'
import { Fragment, type SyntheticEvent, useState } from 'react'

import type {
  ClusterFar,
  ClusterRepresentatives,
  ClusterRow,
  ClusterStability,
  GroupCompared,
  GroupItemKind,
} from '../../api/types'
import {
  ALL_ROWS,
  clusterName,
  diffText,
  featureHeading,
  hasStability,
  ITEM_WORDS,
  photoPath,
  representativeValue,
  scoreText,
  stabilityLines,
  stabilityMethodText,
} from '../../lib/clusters'
import { Player } from './AudioCard'
import { BetterMark } from './MetricNotes'
import { formatPercent, formatValue } from '../../lib/format'
import { evaluationColumnName } from '../../lib/labels'
import { formatCell, isYearColumn } from '../../lib/years'

/**
 * 群の要約の表. 群ごとの件数, 割合 (横棒), 学習のときの割合 (渡した場合), 安定性 (群ごとの値を
 * 持つ要約だけ), 群を作る列ごとの特徴と, 最後に全体の行. onPick を渡すと, 群の行に「行を見る」を出す.
 * unit は割り当てたものの呼び方
 */
export function ClusterSummaryTable({
  rows,
  columns,
  learned,
  onPick,
  unit = '行',
  caption,
}: {
  rows: ClusterRow[]
  columns: string[]
  learned?: ClusterRow[]
  onPick?: (group: number) => void
  unit?: '件' | '行'
  caption: string
}) {
  // 学習のときの群ごとの割合 (群の番号で引く)
  const learnedShare = new Map(
    (learned ?? [])
      .filter((row) => typeof row.group === 'number')
      .map((row) => [row.group, row.share]),
  )
  const every = [...rows, ...(learned ?? [])]
  const headings = columns.map((name) => featureHeading(name, every))
  const stable = hasStability(rows)
  const years = new Set(
    columns.filter((name) =>
      isYearColumn(
        name,
        every.map((row) => row[name]),
        true,
      ),
    ),
  )
  return (
    <div className="max-h-[32rem] relative overflow-auto">
      <table className="w-full text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead className="sticky top-0 bg-surface text-xs text-ink-3">
          <tr className="border-b border-line">
            <th scope="col" className="px-4 py-2 text-left font-normal">
              {evaluationColumnName('group_summary', 'group')}
            </th>
            <th scope="col" className="px-3 py-2 text-right font-normal whitespace-nowrap">
              件数
            </th>
            <th scope="col" className="px-3 py-2 text-left font-normal">
              割合
            </th>
            {learned && (
              <th scope="col" className="px-3 py-2 text-right font-normal whitespace-nowrap">
                学習のときの割合
              </th>
            )}
            {stable && (
              <th scope="col" className="px-3 py-2 text-right font-normal whitespace-nowrap">
                {evaluationColumnName('group_summary', 'stability')}
              </th>
            )}
            {headings.map((heading) => (
              <th
                key={heading}
                scope="col"
                className="px-3 py-2 text-left font-normal whitespace-nowrap"
              >
                {heading}
              </th>
            ))}
            {onPick && (
              <th scope="col" className="px-3 py-2 font-normal">
                <span className="sr-only">{unit}を見る</span>
              </th>
            )}
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const total = row.group === ALL_ROWS
            const group = row.group
            return (
              <tr
                key={String(group)}
                className={total ? 'border-t-2 border-line bg-surface-2' : 'border-b border-line'}
              >
                <th scope="row" className="px-4 py-1.5 text-left font-medium whitespace-nowrap">
                  {clusterName(group)}
                </th>
                <td className="tabular-nums px-3 py-1.5 text-right">{row.rows.toLocaleString()}</td>
                <td className="px-3 py-1.5">
                  <span className="flex items-center gap-2">
                    {!total && (
                      <span className="h-2.5 w-24 rounded bg-surface-2" aria-hidden>
                        <span
                          className="block h-2.5 rounded bg-accent"
                          style={{ width: `${Math.min(100, row.share * 100)}%` }}
                        />
                      </span>
                    )}
                    <span className="tabular-nums">{formatPercent(row.share)}</span>
                  </span>
                </td>
                {learned && (
                  <td className="tabular-nums px-3 py-1.5 text-right">
                    {total ? '-' : formatPercent(learnedShare.get(group))}
                  </td>
                )}
                {stable && (
                  <td className="tabular-nums px-3 py-1.5 text-right">
                    {scoreText(row.stability)}
                  </td>
                )}
                {columns.map((name) => (
                  <td
                    key={name}
                    className="max-w-64 truncate px-3 py-1.5"
                    title={String(row[name] ?? '')}
                  >
                    {formatCell(row[name], years.has(name))}
                  </td>
                ))}
                {onPick && (
                  <td className="px-3 py-1.5 text-right">
                    {typeof group === 'number' && row.rows > 0 && (
                      <button
                        type="button"
                        className="text-xs whitespace-nowrap text-accent-text underline"
                        aria-label={`${clusterName(group)} の${unit}を見る`}
                        onClick={() => onPick(group)}
                      >
                        {unit}を見る
                      </button>
                    )}
                  </td>
                )}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

/**
 * 代表の写真の縮小画像. 画面に入るときに読み, 読めない写真は画像の代わりに「読めません」を出す
 */
function PhotoThumb({ src, alt }: { src: string; alt: string }) {
  // 読めなかった画像の場所 (場所が変われば読み直す)
  const [failed, setFailed] = useState<string | null>(null)
  if (failed === src) {
    return (
      <span
        role="img"
        aria-label={`${alt} (読めない)`}
        className="flex size-16 items-center justify-center rounded-lg border border-line bg-surface-2 text-xs text-ink-3"
      >
        読めない
      </span>
    )
  }
  return (
    <img
      src={src}
      alt={alt}
      loading="lazy"
      onError={() => setFailed(src)}
      className="size-16 rounded-lg border border-line object-cover"
    />
  )
}

/** 1 つを鳴らし始めたら, 同じ表のほかの音声を止める (聞き比べるときに音が重ならないように) */
function pauseOthers(event: SyntheticEvent<HTMLElement>) {
  event.currentTarget.querySelectorAll('audio').forEach((audio) => {
    if (audio !== event.target) audio.pause()
  })
}

/** 代表の行の写真の縮小画像 (場所の無い行は「-」. 読み上げはどの写真の欄か分かる名前) */
function RepresentativePhoto({
  path,
  photoUrl,
  alt,
}: {
  path: string | null
  photoUrl: (path: string) => string
  alt: string
}) {
  if (path === null) {
    return (
      <span role="img" aria-label={`${alt} (写真の場所なし)`} className="text-ink-3">
        -
      </span>
    )
  }
  return <PhotoThumb src={photoUrl(path)} alt={`${alt} ${path}`} />
}

/**
 * 群の代表の行の表. 群ごとに中心に近い順の行 (順位, 行の位置, 距離, 群の要約の列の値).
 * 学習済みの埋め込みの群分けの推論パッケージ (バージョン 10) の写真の場所 (path) のような, 群を作る列に無い
 * 値は群を作る列の前に並べる. 行の無い群も 1 行で並べる. onPick を渡すと, 行に
 * 「行を見る」を出す. photoUrl を渡すと (写真を群に分けた結果), 群の列の次に写真の
 * 縮小画像を出す. soundUrl を渡すと (音声を群に分けた結果), 群の列の次に再生の欄を出す
 */
export function ClusterRepresentativesTable({
  groups,
  columns,
  summary,
  onPick,
  photoUrl,
  soundUrl,
  kind,
  textColumn,
  caption,
}: {
  groups: ClusterRepresentatives[]
  columns: string[]
  /** 群の要約の行 (数の列を見分ける. 平均の列) */
  summary: ClusterRow[]
  onPick?: (row: number, group: number) => void
  /** 写真の場所から縮小画像の URL を作る (写真を群に分けた結果だけ) */
  photoUrl?: (path: string) => string
  /** 行の位置から音声の URL を作る (音声を群に分けた結果だけ) */
  soundUrl?: (row: number) => string
  /** 公開モデルの特徴で分けた件の種類 (列の見出しに使う) */
  kind?: GroupItemKind
  /** 省かずに全て読ませる文の列 (文を群に分けた結果だけ) */
  textColumn?: string
  caption: string
}) {
  // 数の列 (群の要約の見出しが平均の列)
  const numeric = new Set(
    columns.filter((name) => featureHeading(name, summary) === `${name} (平均)`),
  )
  // 群を作る列に無い値の列 (写真の場所や件ごとの情報など. 初めに出た順) と, 群を作る列 (要約の表と
  // 同じ順. 行の値の順にすると, 2019 のような名前の列が先に並ぶ)
  const lines = groups.flatMap((item) => item.rows)
  const extra = new Set(lines.flatMap((line) => Object.keys(line.values)))
  columns.forEach((name) => extra.delete(name))
  const shown = [...extra, ...columns]
  const valueOf = (values: Record<string, unknown>, name: string) =>
    representativeValue(values[name], numeric.has(name))
  const years = new Set(
    shown.filter((name) =>
      isYearColumn(
        name,
        lines.map((line) => valueOf(line.values, name)),
      ),
    ),
  )
  const itemName = kind ? ITEM_WORDS[kind].name : '写真'
  // 群の列の後ろの列の数 (行の無い群の 1 行を横に伸ばす)
  const span = 3 + shown.length + (onPick ? 1 : 0) + (photoUrl ? 1 : 0) + (soundUrl ? 1 : 0)
  return (
    <div className="max-h-[32rem] relative overflow-auto" onPlayCapture={pauseOthers}>
      <table className="w-full text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead className="sticky top-0 bg-surface text-xs text-ink-3">
          <tr className="border-b border-line">
            <th scope="col" className="px-4 py-2 text-left font-normal">
              {evaluationColumnName('group_summary', 'group')}
            </th>
            {(photoUrl || soundUrl) && (
              <th scope="col" className="px-3 py-2 text-left font-normal">
                {itemName}
              </th>
            )}
            <th scope="col" className="px-3 py-2 text-right font-normal whitespace-nowrap">
              順位
            </th>
            <th scope="col" className="px-3 py-2 text-right font-normal">
              #
            </th>
            <th scope="col" className="px-3 py-2 text-right font-normal">
              距離
            </th>
            {shown.map((name) => (
              <th
                key={name}
                scope="col"
                className="px-3 py-2 text-left font-normal whitespace-nowrap"
              >
                {name}
              </th>
            ))}
            {onPick && (
              <th scope="col" className="px-3 py-2 font-normal">
                <span className="sr-only">行を見る</span>
              </th>
            )}
          </tr>
        </thead>
        <tbody>
          {groups.map((item) => (
            <Fragment key={item.group}>
              {item.rows.length === 0 ? (
                <tr className="border-b border-line">
                  <th scope="row" className="px-4 py-1.5 text-left font-medium whitespace-nowrap">
                    {clusterName(item.group)}
                  </th>
                  <td colSpan={span} className="px-3 py-1.5 text-ink-3">
                    割り当てた{kind ? itemName : '行'}はない。
                  </td>
                </tr>
              ) : (
                item.rows.map((line, order) => (
                  <tr key={line.row} className="border-b border-line">
                    {order === 0 && (
                      <th
                        scope="row"
                        rowSpan={item.rows.length}
                        className="px-4 py-1.5 text-left align-top font-medium whitespace-nowrap"
                      >
                        {clusterName(item.group)}
                      </th>
                    )}
                    {photoUrl && (
                      <td className="px-3 py-1.5">
                        <RepresentativePhoto
                          path={photoPath(line.values)}
                          photoUrl={photoUrl}
                          alt={`${clusterName(item.group)} の ${order + 1} 番目の代表の${itemName}`}
                        />
                      </td>
                    )}
                    {soundUrl && (
                      <td className="px-3 py-1.5">
                        <Player
                          key={soundUrl(line.row)}
                          label={`${clusterName(item.group)} の ${order + 1} 番目の代表の${itemName} ${photoPath(line.values) ?? ''}`.trim()}
                          src={soundUrl(line.row)}
                          inCell
                        />
                      </td>
                    )}
                    <td className="tabular-nums px-3 py-1.5 text-right">{order + 1}</td>
                    <td className="tabular-nums px-3 py-1.5 text-right">{line.row}</td>
                    <td className="tabular-nums px-3 py-1.5 text-right">
                      {formatValue(line.distance, true)}
                    </td>
                    {shown.map((name) =>
                      name === textColumn ? (
                        <td key={name} className="min-w-80 px-3 py-1.5">
                          <div className="max-h-48 max-w-2xl overflow-y-auto break-words whitespace-pre-wrap">
                            {String(line.values[name] ?? '-')}
                          </div>
                        </td>
                      ) : (
                        <td
                          key={name}
                          className="max-w-64 truncate px-3 py-1.5"
                          title={String(line.values[name] ?? '')}
                        >
                          {formatCell(valueOf(line.values, name), years.has(name))}
                        </td>
                      ),
                    )}
                    {onPick && (
                      <td className="px-3 py-1.5 text-right">
                        <button
                          type="button"
                          className="text-xs whitespace-nowrap text-accent-text underline"
                          aria-label={`行を見る (${clusterName(item.group)} の代表の行 #${line.row})`}
                          onClick={() => onPick(line.row, item.group)}
                        >
                          行を見る
                        </button>
                      </td>
                    )}
                  </tr>
                ))
              )}
            </Fragment>
          ))}
        </tbody>
      </table>
    </div>
  )
}

/**
 * 学習のグループの安定性. 調整ランド指数 (ARI) の平均, 調整ランド指数 (ARI) の最も低い値, シルエット係数の,
 * モデルの値, 比べる相手の値, 差 (モデル − 比べる相手) と, 作り直し方と比べる相手. 公開モデルの特徴で
 * 分けた群は比べる相手を持たないので, 値と, 分け直しても同じ分け方になるかを出す
 */
export function ClusterStabilityView({ stability }: { stability: ClusterStability }) {
  // 比べる相手の名前は比べる相手との比較の評価 (trivial) の列の名前 (ML-Quest の trivial_name)
  const rival = evaluationColumnName('trivial', 'trivial_name')
  const baseline = stability.baseline || rival
  const lines = stabilityLines(stability)
  const compared = lines.some((line) => line.baseline !== undefined)
  return (
    <div className="flex flex-col gap-2">
      <div className="relative overflow-x-auto">
        <table className={clsx('text-sm', compared && 'w-full')}>
          <caption className="sr-only">
            学習のグループの安定性{compared && ' (モデル、比べる相手、差)'}
          </caption>
          <thead className="text-xs text-ink-3">
            <tr className="border-b border-line">
              <th scope="col" className="py-2 pr-3 text-left font-normal">
                指標
              </th>
              <th scope="col" className="px-3 py-2 text-right font-normal">
                {compared ? 'モデル' : '値'}
              </th>
              {compared && (
                <>
                  <th scope="col" className="px-3 py-2 text-right font-normal">
                    {rival}
                  </th>
                  <th scope="col" className="px-3 py-2 text-right font-normal whitespace-nowrap">
                    差 (モデル − 比べる相手)
                  </th>
                </>
              )}
            </tr>
          </thead>
          <tbody>
            {lines.map((line) => (
              <tr key={line.key} className="border-b border-line last:border-0">
                <th scope="row" className="py-1.5 pr-3 text-left font-normal">
                  <span className="font-medium">{line.label}</span>
                  <BetterMark metric={line.key} />
                  {line.note && <span className="block text-xs text-ink-3">{line.note}</span>}
                </th>
                <td className="tabular-nums px-3 py-1.5 text-right font-semibold">
                  {scoreText(line.model)}
                </td>
                {compared && (
                  <>
                    <td className="tabular-nums px-3 py-1.5 text-right">
                      {scoreText(line.baseline)}
                    </td>
                    <td className="tabular-nums px-3 py-1.5 text-right">{diffText(line.diff)}</td>
                  </>
                )}
              </tr>
            ))}
            {stability.stable !== undefined && (
              <tr>
                <th scope="row" className="py-1.5 pr-3 text-left font-medium">
                  分け直しても同じ分け方になるか
                </th>
                <td className="px-3 py-1.5 text-right font-semibold whitespace-nowrap">
                  {stability.stable ? 'なる' : '変わることがある'}
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>
      <p className="text-xs text-ink-3">
        学習のときに {stabilityMethodText(stability)}、グループの数 {stability.k} で数えた値
        {stability.epoch != null ? ` (エポック ${stability.epoch})` : ''}。
        {compared && `比べる相手は「${baseline}」。`}
        新しいデータではグループを作り直さないので、グループの安定性は学習のときの値。
      </p>
    </div>
  )
}

/** 推論パッケージを作るときに挙げた 2 組を比べた結果 (推論の結果では ML-Inference の文が結論に入る) */
export function ComparedSetsView({ compared }: { compared: GroupCompared }) {
  const rows = [
    [
      '比べた組',
      `${compared.column ? `${compared.column} が` : ''}「${compared.first}」の件と「${compared.second}」の件`,
    ],
    [
      '近い件が同じ組だった割合',
      `${formatPercent(compared.same, 0)} (組を混ぜたときは ${formatPercent(compared.chance, 0)})`,
    ],
    [
      '離れているか',
      compared.apart === null
        ? '件数が少ないので決められない'
        : compared.apart
          ? '離れている'
          : '離れているとは言えない',
    ],
  ]
  return (
    <dl className="grid grid-cols-[max-content_1fr] gap-x-4 gap-y-1 text-sm">
      {rows.map(([name, value]) => (
        <Fragment key={name}>
          <dt className="text-ink-3">{name}</dt>
          <dd className="break-words">{value}</dd>
        </Fragment>
      ))}
    </dl>
  )
}

/**
 * 群ごとの群の中心から遠い行の件数と距離の上限の表 (最後に全体の件数).
 * onPick を渡すと, 遠い行のある群の行に「行を見る」を出す. unit は割り当てたものの呼び方
 */
export function ClusterFarTable({
  far,
  onPick,
  unit = '行',
  caption,
}: {
  far: ClusterFar
  onPick?: (group: number) => void
  unit?: '件' | '行'
  caption: string
}) {
  return (
    <div className="max-h-[32rem] relative overflow-auto">
      <table className="w-full text-sm">
        <caption className="sr-only">{caption}</caption>
        <thead className="sticky top-0 bg-surface text-xs text-ink-3">
          <tr className="border-b border-line">
            <th scope="col" className="px-4 py-2 text-left font-normal">
              {evaluationColumnName('group_summary', 'group')}
            </th>
            <th scope="col" className="px-3 py-2 text-right font-normal whitespace-nowrap">
              遠い{unit}
            </th>
            <th scope="col" className="px-3 py-2 text-right font-normal whitespace-nowrap">
              距離の上限
            </th>
            {onPick && (
              <th scope="col" className="px-3 py-2 font-normal">
                <span className="sr-only">遠い{unit}を見る</span>
              </th>
            )}
          </tr>
        </thead>
        <tbody>
          {far.groups.map((item) => (
            <tr key={item.group} className="border-b border-line">
              <th scope="row" className="px-4 py-1.5 text-left font-medium whitespace-nowrap">
                {clusterName(item.group)}
              </th>
              <td className="tabular-nums px-3 py-1.5 text-right">{item.rows.toLocaleString()}</td>
              <td className="tabular-nums px-3 py-1.5 text-right">
                {item.threshold === null ? '-' : formatValue(item.threshold, true)}
              </td>
              {onPick && (
                <td className="px-3 py-1.5 text-right">
                  {item.rows > 0 && (
                    <button
                      type="button"
                      className="text-xs whitespace-nowrap text-accent-text underline"
                      aria-label={`${clusterName(item.group)} の遠い${unit}を見る`}
                      onClick={() => onPick(item.group)}
                    >
                      {unit}を見る
                    </button>
                  )}
                </td>
              )}
            </tr>
          ))}
          <tr className="border-t-2 border-line bg-surface-2">
            <th scope="row" className="px-4 py-1.5 text-left font-medium whitespace-nowrap">
              {ALL_ROWS}
            </th>
            <td className="tabular-nums px-3 py-1.5 text-right">{far.rows.toLocaleString()}</td>
            <td className="tabular-nums px-3 py-1.5 text-right">-</td>
            {onPick && <td />}
          </tr>
        </tbody>
      </table>
    </div>
  )
}
