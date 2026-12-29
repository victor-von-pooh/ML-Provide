import type { Description, FormulaTable } from '../api/types'

/** 頂点の表と辺の表などから計算する式の, 渡さないと計算できない表 (ほかの推論パッケージは空) */
export function graphTables(description: Description): FormulaTable[] {
  return (description.formula?.tables ?? []).filter((table) => table.needed)
}

/** 渡す表を「頂点の表と辺の表」の形にする */
function tablesText(tables: FormulaTable[]): string {
  return tables.map((table) => `${table.label}の表`).join('と')
}

/** 推論するデータの欄の題 (グラフの式でなければ null) */
export function graphLabel(tables: FormulaTable[]): string | null {
  if (tables.length === 0) return null
  return tables.length === 1
    ? `推論するデータ (${tablesText(tables)}のファイル)`
    : `推論するデータ (${tablesText(tables)}を入れたフォルダ)`
}

/** 推論するデータの欄の説明 (グラフの式でなければ null) */
export function graphHint(tables: FormulaTable[]): string | null {
  if (tables.length === 0) return null
  const item = tables.find((table) => table.item)?.item
  return [
    tables.length === 1
      ? `新しいグラフの${tablesText(tables)} (CSV、Excel など) を渡す。`
      : `新しいグラフの${tablesText(tables)} (CSV、Excel など) を 1 つのフォルダに入れ、フォルダの場所を渡す。表は列の名前で見分けるので、ファイルの名前は何でもよい。関係の無い表は入れない。`,
    item ? `列 ${item} の値ごとに 1 枚のグラフとして計算し、何枚でも一度に渡せる。` : '',
    '表には下の列を書く。ほかの列は、あってもかまわない。',
  ].join('')
}

/** 渡す表の列と, 書くもの */
export interface GraphColumn {
  names: string
  what: string
}

/** 渡す表 1 つの列と, 書くものの並び */
export function graphColumns(table: FormulaTable, tables: FormulaTable[]): GraphColumn[] {
  const key = tables.find((other) => other.name === 'nodes')?.key
  // グラフの表では, グラフを見分ける列が行の名前の列と同じ
  const whole = table.name === 'graphs'
  return [
    ...(table.item
      ? [
          {
            names: table.item,
            what: whole ? 'グラフの名前か番号' : `どのグラフの${table.label}か`,
          },
        ]
      : []),
    ...(table.key && !whole ? [{ names: table.key, what: `${table.label}の名前か番号` }] : []),
    ...(table.links.length > 0
      ? [
          {
            names: table.links.join('、'),
            what: key ? `両端の頂点 (頂点の表の ${key} の値)` : '両端の頂点の名前か番号',
          },
        ]
      : []),
    ...(table.values.length > 0
      ? [{ names: table.values.join('、'), what: '式に使う値 (学習のときと同じ意味と単位)' }]
      : []),
  ]
}
