import type { Description } from '../api/types'

/** 中身を渡すファイルの種類の, 画面の言葉 */
export const WORDS: Record<string, string> = {
  image: '画像',
  audio: '音声',
  array: '配列',
  pointcloud: '点群',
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

/** 画像などと表の両方を使う式の, 推論するデータの欄の題 (ほかは null) */
export function besideLabel(description: Description): string | null {
  const found = besideOf(description)
  return found && `推論するデータ (${found.word}と表 metadata.csv を入れたフォルダ)`
}

/** 画像などと表の両方を使う式に, 何をどう入れて渡すか (ほかは null) */
export function besideHint(description: Description): string | null {
  const found = besideOf(description)
  if (!found) return null
  const { word, columns } = found
  // 組にする 2 つ目の画像などは, 表の列に場所を書く
  const files = (description.materials ?? []).flatMap(({ kind, column }) =>
    column && WORDS[kind] ? [`列 ${column} に組にする${WORDS[kind]}の場所`] : [],
  )
  const cells = [`列 file_name に${word}の場所`, ...files, `列 ${columns.join('、')} に値`]
  const recorded = description.reading.loader === 'lerobot'
  // 前後の行を使う式は, 名前の順がずれると違う行と組にする. 写真のフォルダで学習した式では, 求める値の
  // カードの文 (formula.sentences) がもう伝えている
  const ordered = recorded && description.steps.includes('neighbor_rows')
  return [
    `${word}をフォルダに入れ、その直下に表 metadata.csv を置いて、フォルダの場所を渡す。`,
    `表には、${cells.join('、')}を書く。`,
    ordered
      ? `${word}は表の順ではなく名前の順に読むので、2 の前に 10 が来ないように、名前の数字の桁をそろえる (0002、0010)。`
      : '',
    recorded ? '学習のときと同じ形の記録のフォルダも渡せる。' : '',
  ].join('')
}
