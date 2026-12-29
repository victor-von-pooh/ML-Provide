import { useQuery } from '@tanstack/react-query'

import { useApi } from '../../api/client'
import type { Result } from '../../api/types'
import { Card, ErrorBox } from '../../components/common'
import {
  nameColumns,
  rowNote,
  stepsInTable,
  valueCells,
  valueColumns,
  valueHeadings,
} from '../../lib/formulaValues'
import { NameNote } from './NameNote'

/** 開かずに出す件の数 (結論のカードより長くしないため) */
const SHOWN = 5

/**
 * 書いた式で求めた値の先頭の数件 (結論のすぐ下). 値が課題の答えそのものなので, 欄を開かなくても
 * 読めるようにする. 全ての件は「詳しく見る」の表と CSV にある
 */
export function FormulaValuesTable({
  result,
  all,
}: {
  result: Result
  /** 全ての件がある, 「詳しく見る」の項目の名前 */
  all: string
}) {
  const api = useApi()
  const steps = result.step_values
  // 鍵は行の表と同じ ['rows', id] から始める (結果を変えると, 行の表と一緒に取り直すため)
  const query = useQuery({
    queryKey: ['rows', result.id, 'values'],
    queryFn: () =>
      api.rows(result.id, { offset: 0, limit: SHOWN, ...(steps ? { steps: true } : {}) }),
  })
  if (query.error) return <ErrorBox error={query.error} />
  if (!query.data) return null
  const { rows, total, columns } = query.data
  const values = valueColumns(result, columns)
  if (values.length === 0) return null
  const names = nameColumns(result, columns)
  const headings = valueHeadings(result.formula?.name ?? '', values)
  const notes = rows.map(rowNote)
  const noted = notes.some(Boolean)
  const rest = total - rows.length
  const left = [
    ...(rest > 0 ? [`残りの ${rest.toLocaleString()} 件`] : []),
    ...(headings.length < (steps?.columns.length ?? values.length) ? ['1 件の全ての値'] : []),
  ]
  // 列の多い何歩分かの操作は, 行の表にも出さない
  const places = steps && !stepsInTable(result) ? '' : `「詳しく見る」の「${all}」と、`
  return (
    <Card title={rest > 0 ? `求めた値 (先頭の ${rows.length} 件)` : '求めた値'}>
      <div className="overflow-x-auto">
        <table className="text-sm" aria-label="求めた値">
          <thead className="text-xs text-ink-3">
            <tr className="border-b border-line">
              {['#', ...names, ...headings, ...(noted ? ['注意'] : [])].map((heading) => (
                <th key={heading} scope="col" className="py-1 pr-6 text-left font-normal">
                  {heading === 'path' ? '件' : heading}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map((row, index) => (
              <tr key={String(row.index)} className="border-b border-line last:border-0">
                <td className="py-1 pr-6 text-ink-3">{String(row.index)}</td>
                {names.map((name) => (
                  <td key={name} className="py-1 pr-6">
                    {String(row[name] ?? '')}
                  </td>
                ))}
                {valueCells(row, values).map((cell, place) => (
                  <td key={headings[place]} className="py-1 pr-6 font-medium tabular-nums">
                    {row.status === 'skipped' ? '-' : cell}
                  </td>
                ))}
                {noted && <td className="py-1 text-xs text-ink-2">{notes[index]}</td>}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <NameNote result={result} className="mt-2" />
      {left.length > 0 && (
        <p className="mt-2 text-xs text-ink-2">
          {`${left.join('と、')}は、${places}CSV の書き出しにある。`}
        </p>
      )}
    </Card>
  )
}
