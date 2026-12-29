import type { FormulaTable } from '../../api/types'
import { graphColumns } from '../../lib/graph-tables'

/** 頂点の表と辺の表から計算する式の, 渡す表ごとの列と書くもの (グラフの式でなければ何も出さない) */
export function GraphTables({ tables }: { tables: FormulaTable[] }) {
  if (tables.length === 0) return null
  return (
    <div className="mt-2">
      <p className="mb-1 text-xs text-ink-2">渡す表の列</p>
      <div className="w-fit max-w-full overflow-auto rounded-lg border border-line">
        <table className="text-xs" aria-label="渡す表の列">
          <thead>
            <tr className="bg-surface-2">
              {['表', '列', '書くもの'].map((title) => (
                <th key={title} scope="col" className="px-2 py-0.5 text-left font-medium">
                  {title}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {tables.flatMap((table) => {
              const columns = graphColumns(table, tables)
              return columns.map(({ names, what }, row) => (
                <tr key={`${table.name}-${names}`} className="border-t border-line align-top">
                  {row === 0 && (
                    <th
                      scope="rowgroup"
                      rowSpan={columns.length}
                      className="px-2 py-0.5 text-left font-medium whitespace-nowrap"
                    >
                      {table.label}の表
                    </th>
                  )}
                  <td className="px-2 py-0.5 break-words">{names}</td>
                  <td className="px-2 py-0.5">{what}</td>
                </tr>
              ))
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}
