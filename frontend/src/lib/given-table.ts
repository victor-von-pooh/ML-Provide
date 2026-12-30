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
  if (!table) return null
  return `推論するデータ (${table.arrays ? '表のファイルか、値の配列' : '表のファイル'})`
}

/** 画像などで学習し, 推論では表だけを使う式に, 何をどう書いて渡すか (ほかは null) */
export function givenHint(table: GivenTable | null | undefined): string | null {
  if (!table) return null
  const word = WORDS[table.unneeded] ?? '学習に使ったファイル'
  const cells = cellsOf(table.columns)
  const written = `表には、${cells}${cells.endsWith(')') ? ' ' : ''}を書く。`
  // 値の配列も渡せるときに「配列は要らない」と言うと, 値の配列も要らないように読める
  if (table.arrays) {
    return [
      '1 件に 1 つの値だけを使う。表 (CSV、Excel など) を渡すと、1 行ごとに 1 件を計算する。',
      written,
      '表の代わりに、学習のときと同じ名前の値を入れた .npz や .npy のファイルかフォルダも渡せる。',
    ].join('')
  }
  return `${word}は要らない。表 (CSV、Excel など) だけを渡すと、1 行ごとに 1 件を計算する。${written}`
}
