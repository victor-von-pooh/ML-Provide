import type { Description, UnitNote } from '../../api/types'
import { Card } from '../../components/common'
import {
  isColumnOutput,
  licenseText,
  originNote,
  outputDetails,
  placeText,
  tableColumnText,
  optionsText,
} from '../../lib/outputs'
import { formName, originName, roleName, targetKindName } from '../../lib/labels'
import { SEGMENTS_FORM, segmentsOutputText } from '../../lib/segments'
import { ARRAY_FORM, arrayOutputNote, formulaTruthText, isUncompared } from '../../lib/arrays'
import { AUDIO_FORM, AUDIO_OUTPUT_NOTE } from '../../lib/audio'

/** 説明の 1 行 */
function Row({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div className="grid grid-cols-[9rem_1fr] gap-2 py-1">
      <dt className="text-ink-3">{label}</dt>
      <dd className="min-w-0 break-words">{children}</dd>
    </div>
  )
}

/**
 * 正解の出どころの注意, 学習済みの重みの警告, 予測が標準化されたままの値かもしれない注意
 * (必ず出す). 推論パッケージの画面と結果の画面で使う
 */
export function OutputNotices({
  target,
  warnings,
  unit,
}: {
  target: Description['target_info']
  warnings: string[] | undefined
  /** 数値の配列の予測を, 元の単位の値と言えないときの注意 */
  unit?: UnitNote | null
}) {
  const origin = originNote(target)
  if (!origin && !unit && !warnings?.length) return null
  return (
    <div role="note" aria-label="推論パッケージの注意" className="flex flex-col gap-1">
      {unit && (
        <Card tone="warning" landmark={false}>
          <p className="text-sm font-medium text-warning-text">{unit.text}</p>
          <p className="mt-1 text-sm text-ink-2">{unit.next}</p>
        </Card>
      )}
      {origin && (
        <Card tone="warning" landmark={false}>
          <p className="text-sm text-warning-text">{origin}</p>
        </Card>
      )}
      {warnings?.map((warning, i) => (
        <Card key={`${i}:${warning}`} tone="warning" landmark={false}>
          <p className="text-sm text-critical-text">学習済みの重みの警告: {warning}</p>
        </Card>
      ))}
    </div>
  )
}

/** 推論パッケージの役割, 出力の形, 正解, 手順, 学習済みの重みの置き方 */
export function OutputView({
  description,
  modelLoaded,
}: {
  description: Description
  modelLoaded: boolean
}) {
  const form = description.output?.form
  const column = isColumnOutput(description)
  const details = outputDetails(description.output, description.items?.values)
  // 時間の区間は, 刻みごとの確率を区間に戻す決め方も出す
  const segmentRule = segmentsOutputText(description.output)
  const columns = description.output?.columns ?? []
  const target = description.target_info
  const formula = description.formula
  const procedure = description.procedure
  const pretrained = description.pretrained ?? []
  // 重みのライセンスの欄 (WeightLicenses) が「情報: …」を出すときは, ここでは出さない (2 回並ぶため)
  const hasLicenses = (description.licenses?.length ?? 0) > 0
  const sourced = pretrained.some((record) => record.place === 'source')
  return (
    <dl className="text-sm">
      <Row label="推論パッケージのバージョン">{description.format_version ?? '-'}</Row>
      <Row label="役割">{roleName(description.role ?? 'predict')}</Row>
      <Row label="出力の形">
        {form ? formName(form) : '-'}
        {details.length > 0 && <span className="text-ink-2"> ({details.join('。')})</span>}
        {segmentRule && <p className="text-xs text-ink-2">{segmentRule}。</p>}
        {!column && form === SEGMENTS_FORM && (
          <p className="text-xs text-ink-2">
            列の出力でないので、結論は件数、見つけた区間の数、クラスごとの秒の合計です
            (結論の決め方と意思決定は使えません)。区間は結果の画面の表で見て、CSV で書き出せます
          </p>
        )}
        {!column && form === AUDIO_FORM && (
          <p className="text-xs text-ink-2">{AUDIO_OUTPUT_NOTE}</p>
        )}
        {!column && form === ARRAY_FORM && (
          <p className="text-xs text-ink-2">{arrayOutputNote(isUncompared(formula))}</p>
        )}
        {!column && form !== SEGMENTS_FORM && form !== AUDIO_FORM && form !== ARRAY_FORM && (
          <p className="text-xs text-ink-2">
            列の出力でないので、結論は件数だけです (結論の決め方と意思決定は使えません)。
            {form === 'table'
              ? '作った表は結果の画面で見て、CSV で書き出せます'
              : '1 件ごとの出力は結果の画面で見られます'}
          </p>
        )}
      </Row>
      {form === 'table' && columns.length > 0 && (
        <Row label="表の列">
          <ul aria-label="表の列の名前と型" className="flex flex-col gap-0.5">
            {columns.map((entry) => (
              <li key={entry.name}>
                <span className="font-mono text-xs">{entry.name}</span>: {tableColumnText(entry)}
              </li>
            ))}
          </ul>
          <p className="text-xs text-ink-3">
            学習のときの列の並び。推論の結果は件の番号、種、状態、理由の後にこの順の列が並ぶ表です
          </p>
        </Row>
      )}
      {formula && (
        <Row label="求める値">
          {formula.name}: <span className="font-mono text-xs">{formula.formula}</span>
        </Row>
      )}
      <Row label="正解">
        {formula ? (
          formulaTruthText(formula)
        ) : target ? (
          <>
            {targetKindName(target.kind)}
            {target.origin && (
              <>
                {' '}
                / 出どころ: {originName(target.origin.type)}
                {target.origin.name && ` (${target.origin.name})`}
              </>
            )}
          </>
        ) : (
          '不明 (正解の無いデータセットか、書いていません)'
        )}
      </Row>
      <Row label="繰り返しの手順">
        {procedure ? (
          <span>
            <span className="font-mono">{procedure.name}</span>、{procedure.steps} 回、乱数の種{' '}
            {procedure.seed}
            {procedure.options && Object.keys(procedure.options).length > 0 && (
              <span className="font-mono text-xs"> (設定: {optionsText(procedure.options)})</span>
            )}
          </span>
        ) : (
          '-'
        )}
      </Row>
      <Row label="学習済みの重み">
        {pretrained.length === 0 ? (
          '-'
        ) : (
          <ul aria-label="学習済みの重みの置き方" className="flex flex-col gap-1">
            {pretrained.map((record) => {
              const license = licenseText(record)
              return (
                <li key={record.node}>
                  <span className="font-mono text-xs">{record.node}</span>: {placeText(record)}
                  。ライセンス{' '}
                  <span className={license.warn ? 'text-warning-text' : undefined}>
                    {license.text}
                  </span>
                  {record.source && !hasLicenses && (
                    <span className="text-ink-3"> (情報: {record.source})</span>
                  )}
                </li>
              )
            })}
          </ul>
        )}
        {sourced && !modelLoaded && (
          <p className="text-xs text-ink-3">
            出どころから読む重みは推論のときに読み、記録と同じかを確認します (違えば警告を出します)
          </p>
        )}
      </Row>
    </dl>
  )
}
