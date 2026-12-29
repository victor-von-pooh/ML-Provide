import type { GivenTable } from '../../api/types'

/** 表だけを渡せばよい式の, 渡す表の例 (学習した名前と範囲から作った行. 作れなければ何も出さない) */
export function GivenExample({ table }: { table: GivenTable | null | undefined }) {
  if (!table || table.rows.length === 0) return null
  return (
    <div className="mt-2">
      <p className="mb-1 text-xs text-ink-2">渡す表の例</p>
      <div className="w-fit max-w-full overflow-auto rounded-lg border border-line">
        <table className="text-xs" aria-label="渡す表の例">
          <thead>
            <tr className="bg-surface-2">
              {table.columns.map(({ name }) => (
                <th key={name} scope="col" className="px-2 py-0.5 text-left font-medium">
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((cells, row) => (
              <tr key={row} className="border-t border-line">
                {cells.map((cell, position) => (
                  <td key={position} className="max-w-40 truncate px-2 py-0.5 whitespace-nowrap">
                    {cell}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
