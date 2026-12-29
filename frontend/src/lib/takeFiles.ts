import type { Description, FormulaFile } from '../api/types'

const WORDS = { audio: '音声', image: '画像' }

/** 途中の値に, 音声か画像のファイルを渡す式の値 (ほかの推論パッケージは空) */
export function takenFiles(description: Description): FormulaFile[] {
  const takes = description.formula?.takes ?? []
  return takes.filter((take): take is FormulaFile => 'kind' in take)
}

/** 音声の長さ. 周波数が分からなければサンプルの数 */
function lengthText(file: FormulaFile): string {
  const samples = file.shape[1] ?? 0
  return file.rate
    ? `${Number((samples / file.rate).toPrecision(3)).toLocaleString()} 秒`
    : `${samples.toLocaleString()} サンプル`
}

/** 画像の縦と横 */
function sizeText(file: FormulaFile): string {
  const [, height, width] = file.shape
  return `縦 ${height?.toLocaleString()}、横 ${width?.toLocaleString()}`
}

/** 1 件の形 (音声はチャンネルの数, 周波数, 長さ. 画像は大きさと色) */
function formText(file: FormulaFile): string {
  const channels = file.shape[0]
  if (file.kind === 'image') {
    const color = channels === 1 ? '白黒' : channels === 3 ? 'カラー' : `${channels} チャンネル`
    return `${sizeText(file)}、${color}`
  }
  const rate = file.rate ? `${file.rate.toLocaleString()} Hz、` : ''
  return `${channels} チャンネル、${rate}${lengthText(file)}`
}

/**
 * 渡すファイルが, 学習のデータのどのファイルの代わりか (材料が 1 つのデータは null). 足した材料は
 * 表の列の名前で言う
 */
function placeOf(file: FormulaFile, description: Description): string | null {
  const { materials } = description
  if (!materials?.length) return null
  const column = materials.find((material) => material.name === file.material)?.column
  return `${column ? `${column} の列の` : '元の'}${WORDS[file.kind]}`
}

/** 渡すものを, ファイルの種類と形で言う */
export function fileText(file: FormulaFile, description: Description): string {
  const place = placeOf(file, description)
  return `${file.name} (${WORDS[file.kind]}のファイル。${formText(file)}${
    place === null ? '' : `。${place}の代わりに渡す`
  })`
}

/**
 * ファイルの欄の題. 材料が 2 つ以上のデータは, ファイルだけでなく学習と同じ表を渡すので null
 * (今のデータを渡す題を使う)
 */
export function filesLabel(description: Description): string | null {
  const [file] = takenFiles(description)
  if (!file || placeOf(file, description) !== null) return null
  const word = WORDS[file.kind]
  return `${file.name} (${word}のファイルか、${word}を並べたフォルダ。${formText(file)})`
}

/** 渡したファイルを読むときに, どうそろえるか. 変えた値で計算することを, 渡す前に言う */
function fitText(file: FormulaFile, description: Description): string {
  const audio = file.kind === 'audio'
  // 材料が 2 つ以上のデータは, 足した材料の手順が説明に無い
  const known = placeOf(file, description) === null
  const fixed = known && description.item_steps.includes(audio ? 'fix_length' : 'resize')
  const fits = [
    ...(audio && file.rate ? [`周波数は ${file.rate.toLocaleString()} Hz`] : []),
    ...(fixed ? [audio ? `長さは ${lengthText(file)}` : `大きさは${sizeText(file)}`] : []),
  ]
  const fitted = fits.join('、')
  const channels = file.shape[0] ?? 0
  const size = audio ? '長さ' : '大きさ'
  return [
    fitted && `${fitted}${/\w$/.test(fitted) ? ' ' : ''}にそろえて読む。`,
    channels > 1
      ? ''
      : audio
        ? 'チャンネルが 2 つ以上の音声は、平均して 1 チャンネルにする。'
        : '色のある画像は、色の平均をとって白黒にする。',
    fixed ? '' : `${size}${known ? 'の違う' : 'を合わせられない'}件は、理由を付けて飛ばす。`,
  ].join('')
}

/** ファイルの欄の説明. 学習では作った値の所に本物を渡すことと, 読むときに変わること */
export function filesHint(description: Description): string {
  const given = takenFiles(description).map((file) => {
    const place = placeOf(file, description)
    const word = WORDS[file.kind]
    const told =
      place === null
        ? `学習では ${file.name} を式で作ったが、ここでは本当の${word}を渡す。`
        : `学習のときと同じデータの、${place}の代わりに、${file.name} (${word}のファイル。${formText(file)}) を渡す。`
    return told + fitText(file, description)
  })
  return `${given.join('')}学習で見た範囲の外の件は、計算して結論で伝える。`
}
