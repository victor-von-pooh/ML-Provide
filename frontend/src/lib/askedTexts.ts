import type { AskedFile, AskedText, LanguageInfo, Writing } from '../api/types'

/** 全ての件の前に試せる, 先頭の件の数 */
export const FIRST = 3

/** 結果の画面から推論パッケージの画面へ移るときに渡す, 書かせるファイルと文の列 */
export interface AskedState {
  source: string
  column: string | null
}

/** モデルが書く文の呼び方 (対話の返事か, 文の続きか) */
export function wayName(language: Pick<LanguageInfo, 'chat'>): string {
  return language.chat ? '返事' : '続き'
}

/** 列の名前の並びを, 画面の文に入れる形にする */
export function columnNames(columns: string[]): string {
  return columns.map((column) => `「${column}」`).join('')
}

/** つないで 1 つの文にする列 (1 つの列だけを読むモデルなら空) */
export function joinedColumns({ columns = [] }: Pick<LanguageInfo, 'columns'>): string[] {
  return columns.length > 1 ? columns : []
}

/** 欄ごとに書いた文を, 送る形にする (つなぐモデルでは, 列の名前ごとの文) */
export function writtenTexts(fields: string[][], joined: string[]): AskedText[] {
  return fields.map((values) =>
    joined.length > 0
      ? Object.fromEntries(joined.map((column, place) => [column, values[place] ?? '']))
      : (values[0] ?? ''),
  )
}

/** 学習に使った列が足りないファイルの, 足りない列と直し方 */
export function lostText(lost: string[]): string {
  return `学習に使った列${columnNames(lost)}が、このファイルに無い。列の名前を学習のときと同じにして、選び直す。`
}

/** 書かせる件があるか (文の列が決まり, 空でない文が 1 つでもあるか) */
export function askable(asked: AskedFile): boolean {
  return asked.column !== null && (asked.count ?? 0) > (asked.empty ?? 0)
}

/** 文の列を選ばなくてよいファイルの, どこを文として読むか */
export function chosenText(asked: AskedFile): string {
  if (asked.joined.length > 0) return `列${columnNames(asked.joined)}をつないで読む。`
  return asked.columns.length === 1
    ? `列 ${asked.column} を文として読む。`
    : '1 行を 1 つの文として読む。'
}

/** 件の数と, 空なので書かせない件の数 */
export function countText(asked: AskedFile): string {
  const count = (asked.count ?? 0).toLocaleString()
  const empty = asked.empty ?? 0
  return `${count} 件${empty > 0 ? ` (うち ${empty.toLocaleString()} 件は空なので、書かせずに飛ばす)` : ''}。先頭の文は次のとおり。`
}

/** 秒の数を, おおよその時間の言葉にする */
export function roughTime(seconds: number): string {
  if (seconds < 57.5) return `約 ${Math.max(Math.round(seconds / 5) * 5, 5)} 秒`
  const minutes = Math.round(seconds / 60)
  if (minutes < 60) return `約 ${Math.max(minutes, 1)} 分`
  // 1 時間からは 10 分ごと
  const tens = Math.round(seconds / 600)
  const [hours, rest] = [Math.floor(tens / 6), (tens % 6) * 10]
  return `約 ${hours} 時間${rest > 0 ? ` ${rest} 分` : ''}`
}

/** 全ての件にかかる時間の見込み. 測った秒が無ければ数を出さず, 先に試すことを勧める */
export function timeText(asked: AskedFile, name: string): string {
  if (asked.seconds === null) {
    return `先頭の ${FIRST} 件を試すと、全ての件にかかる時間が分かる。`
  }
  const count = (asked.count ?? 0) - (asked.empty ?? 0)
  return `全ての件に書かせると、${roughTime(count * asked.seconds)}かかる (前に書かせたときは 1 件に ${Number(asked.seconds.toPrecision(2))} 秒。${name}の長さで変わる)。`
}

/** 場所の最後の, ファイルの名前 */
function fileName(source: string): string {
  return source.split(/[\\/]/).filter(Boolean).pop() ?? source
}

/** 裏で書かせている間の, 書き終えた件の数と, 残りの時間の見込み */
export function progressText({ source, count, total, left }: Writing, name: string): string {
  if (total === null) return `${fileName(source)} とモデルを読み込んでいる。`
  const done = `${fileName(source)} の${name}を、${total.toLocaleString()} 件のうち ${count.toLocaleString()} 件書いた。`
  return left === null || count >= total ? done : `${done}残りは${roughTime(left)}。`
}

/** 途中で止めたか (1 件ごとに止まるので, 書いた件の数が足りない) */
export function stoppedEarly({ count, total }: Writing): boolean {
  return total !== null && count < total
}

/** 終わった後の, 書いた件の数. 途中で止めたら, 全ての件の結果と読み違えないように, 書く件の数も伝える */
export function wroteText(view: Writing, name: string): string {
  const { source, count, total } = view
  return stoppedEarly(view) && total !== null
    ? `${fileName(source)} の${name}は ${total.toLocaleString()} 件のうち ${count.toLocaleString()} 件だけを書いた。`
    : `${fileName(source)} の${name}を ${count.toLocaleString()} 件書いた。`
}

/** 言語モデルを動かすライブラリが入っていないことと, 入れ方 */
export function installText(library: string, embedded: boolean): string {
  const [app, command] = embedded
    ? ['ML-Studio', 'make extras EXTRAS="huggingface"']
    : ['ML-Provide', 'make setup']
  return `この推論パッケージを使うには、ライブラリ ${library} が必要です。\n${app} を止め、ターミナルで ${app} のフォルダに移って ${command} を実行し、${app} を起動し直してください。`
}
