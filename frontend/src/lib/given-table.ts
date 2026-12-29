import type { GivenColumn, GivenTable } from '../api/types'
import { WORDS } from './beside'

/** 表の列に書くものの, 画面の言葉 (種類の名前は使える名前も言う) */
const KINDS: Record<GivenColumn['kind'], string> = {
  name: '種類の名前',
  number: '数',
  text: '文',
  date: '日時',
  value: '値',
}

/** 種類の列に書ける名前. 多ければ始めの名前と数を言う (名前が分からなければ空) */
function namesOf({ names, count }: GivenColumn): string {
  if (names.length === 0) return ''
  return ` (${names.join('、')}${count > names.length ? ` など ${count} 種類` : ''})`
}

/** どの列に何を書くか. 名前を言わない列は, 続いていれば 1 つにまとめる */
function cellsOf(columns: GivenColumn[]): string {
  const cells: { names: string[]; what: string }[] = []
  for (const column of columns) {
    const what = `${KINDS[column.kind]}${namesOf(column)}`
    const last = cells.at(-1)
    if (last && last.what === what) last.names.push(column.name)
    else cells.push({ names: [column.name], what })
  }
  return cells.map(({ names, what }) => `列 ${names.join('、')} に${what}`).join('、')
}

/** 画像などで学習し, 推論では表だけを使う式の, 推論するデータの欄の題 (ほかは null) */
export function givenLabel(table: GivenTable | null | undefined): string | null {
  return table ? '推論するデータ (表のファイル)' : null
}

/** 画像などで学習し, 推論では表だけを使う式に, 何をどう書いて渡すか (ほかは null) */
export function givenHint(table: GivenTable | null | undefined): string | null {
  if (!table) return null
  const word = WORDS[table.unneeded] ?? '学習に使ったファイル'
  const cells = cellsOf(table.columns)
  return [
    `${word}は要らない。表 (CSV、Excel など) だけを渡すと、1 行ごとに 1 件を計算する。`,
    `表には、${cells}${cells.endsWith(')') ? ' ' : ''}を書く。`,
  ].join('')
}
