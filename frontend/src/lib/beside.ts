import type { Description, GivenSide } from '../api/types'

/** 中身を渡すファイルの種類の, 画面の言葉 */
export const WORDS: Record<string, string> = {
  image: '画像',
  audio: '音声',
  array: '配列',
  pointcloud: '点群',
}

/** 組の 1 つの側の呼び方 (「後」の画像. 名前が無ければ, 画像) */
export function sideWord({ name, kind }: { name: string | null; kind: string }): string {
  const word = WORDS[kind] ?? 'ファイル'
  return name === null ? word : `「${name}」の${word}`
}

/** 組で学習し, 片方だけを使う式の, 使う側と要らない側 */
export function sideText(side: GivenSide): string {
  const unneeded = side.unneeded.map(sideWord).join('、')
  return [
    side.name === null ? '' : `${sideWord(side)}だけを使う。`,
    unneeded && `組にして学習した${unneeded}は要らない。`,
  ].join('')
}

/**
 * 画像などのファイルと, 一緒に置いた表の列の両方を使う式の, 渡すファイルの種類と表の列 (ほかの推論
 * パッケージは null)
 */
function besideOf(description: Description): { word: string; columns: string[] } | null {
  const word = WORDS[description.kind]
  const columns = (description.materials ?? []).flatMap((material) => material.columns ?? [])
  return description.formula && word && columns.length > 0 ? { word, columns } : null
}

/**
 * 画像などと表の両方を使う式の, 推論するデータの欄の題 (ほかは null). side は, 組で学習しても片方だけを使
 * う式の, 渡す側
 */
export function besideLabel(description: Description, side?: GivenSide | null): string | null {
  const found = besideOf(description)
  const word = side ? sideWord(side) : found?.word
  return found && `推論するデータ (${word}と表 metadata.csv を入れたフォルダ)`
}

/** 画像などと表の両方を使う式に, 何をどう入れて渡すか (ほかは null. side は besideLabel と同じ) */
export function besideHint(description: Description, side?: GivenSide | null): string | null {
  const found = besideOf(description)
  if (!found) return null
  const { columns } = found
  const word = side ? sideWord(side) : found.word
  // 組にする 2 つ目の画像などは, 表の列に場所を書く (片方だけを使う式では, 書くのは file_name だけ)
  const files = (side ? [] : (description.materials ?? [])).flatMap(({ kind, column }) =>
    column && WORDS[kind] ? [`列 ${column} に組にする${WORDS[kind]}の場所`] : [],
  )
  const cells = [`列 file_name に${word}の場所`, ...files, `列 ${columns.join('、')} に値`]
  const recorded = description.reading.loader === 'lerobot'
  // 前後の行を使う式は, 名前の順がずれると違う行と組にする. 写真のフォルダで学習した式では, 求める値の
  // カードの文 (formula.sentences) がもう伝えている
  const ordered = recorded && description.steps.includes('neighbor_rows')
  return [
    side ? sideText(side) : '',
    `${word}をフォルダに入れ、その直下に表 metadata.csv を置いて、フォルダの場所を渡す。`,
    `表には、${cells.join('、')}を書く。`,
    ordered
      ? `${word}は表の順ではなく名前の順に読むので、2 の前に 10 が来ないように、名前の数字の桁をそろえる (0002、0010)。`
      : '',
    recorded ? '学習のときと同じ形の記録のフォルダも渡せる。' : '',
  ].join('')
}
