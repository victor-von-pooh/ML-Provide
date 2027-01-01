import type { Description, FormulaFile } from '../api/types'
import { filesHint, filesLabel, fileText, takenFiles } from './takeFiles'
import { takenValues } from './takes'

/** 混ざった音を渡す式 */
const MIXED: FormulaFile = {
  name: '混ざった音',
  kind: 'audio',
  material: null,
  shape: [1, 4000],
  rate: 16000,
}

/** 小さくした画像を渡す式 */
const SMALL: FormulaFile = {
  name: '小さい画像',
  kind: 'image',
  material: null,
  shape: [3, 16, 24],
  rate: null,
}

/** ファイルを渡す式の推論パッケージの説明 */
function description(file: FormulaFile, more: Partial<Description> = {}): Description {
  return { kind: file.kind, item_steps: [], formula: { takes: [file] }, ...more } as Description
}

test('ファイルで渡す値と、配列か表で渡す値を分ける', () => {
  const files = description(MIXED)
  expect([takenFiles(files), takenValues(files)]).toEqual([[MIXED], []])
  const value = { name: '波', shape: [8] }
  const values = { kind: 'takes', formula: { takes: [value] } } as unknown as Description
  expect([takenFiles(values), takenValues(values)]).toEqual([[], [value]])
  expect(filesLabel({ kind: 'audio' } as Description)).toBeNull()
})

test('渡す音声の形を、周波数が分からなければサンプルの数で言う', () => {
  expect(filesLabel(description(MIXED))).toBe(
    '混ざった音 (音声のファイルか、音声を並べたフォルダ。1 チャンネル、16,000 Hz、0.25 秒)',
  )
  const unknown = { ...MIXED, rate: null }
  expect(fileText(unknown, description(unknown))).toBe(
    '混ざった音 (音声のファイル。1 チャンネル、4,000 サンプル)',
  )
})

test('渡す画像の大きさと色を言う', () => {
  expect(filesLabel(description(SMALL))).toBe(
    '小さい画像 (画像のファイルか、画像を並べたフォルダ。縦 16、横 24、カラー)',
  )
  const gray = { ...SMALL, shape: [1, 16, 24] }
  expect(fileText(gray, description(gray))).toContain('縦 16、横 24、白黒')
})

test('読むときにそろえることと、飛ばすことを、かける手順に合わせて言う', () => {
  expect(filesHint(description(MIXED, { item_steps: ['resample', 'fix_length'] }))).toBe(
    '学習では 混ざった音 を式で作ったが、ここでは本当の音声を渡す。周波数は 16,000 Hz、長さは 0.25 秒にそろえて読む。チャンネルが 2 つ以上の音声は、平均して 1 チャンネルにする。学習で見た範囲の外の件は、計算して結論で伝える。',
  )
  expect(filesHint(description(MIXED, { item_steps: ['resample'] }))).toContain(
    '周波数は 16,000 Hz にそろえて読む。チャンネルが 2 つ以上の音声は、平均して 1 チャンネルにする。長さの違う件は、理由を付けて飛ばす。',
  )
  // 学習のデータで周波数をそろえていなければ, 渡した音もそろえずに飛ばす
  expect(filesHint(description(MIXED, { item_steps: ['fix_length'] }))).toContain(
    '長さは 0.25 秒にそろえて読む。チャンネルが 2 つ以上の音声は、平均して 1 チャンネルにする。周波数の違う件は、理由を付けて飛ばす。',
  )
  expect(filesHint(description(MIXED))).toContain(
    'ここでは本当の音声を渡す。チャンネルが 2 つ以上の音声は、平均して 1 チャンネルにする。周波数か長さの違う件は、理由を付けて飛ばす。',
  )
  // 色のある画像を渡すなら, 白黒にするとは言わない
  expect(filesHint(description(SMALL, { item_steps: ['resize', 'normalize'] }))).toBe(
    '学習では 小さい画像 を式で作ったが、ここでは本当の画像を渡す。大きさは縦 16、横 24 にそろえて読む。学習で見た範囲の外の件は、計算して結論で伝える。',
  )
  expect(filesHint(description({ ...SMALL, shape: [1, 8, 8] }))).toContain(
    '色のある画像は、色の平均をとって白黒にする。大きさの違う件は、理由を付けて飛ばす。',
  )
})

test('入力データが 2 つ以上のデータは、どの列の画像の代わりかを言い、欄の題は変えない', () => {
  const added = { ...SMALL, material: 'image' }
  const found = description(added, {
    materials: [
      { name: 'x', kind: 'text' },
      { name: 'image', kind: 'image', column: 'photo' },
    ],
  })
  expect(filesLabel(found)).toBeNull()
  expect(fileText(added, found)).toContain('photo の列の画像の代わりに渡す')
  // 足した画像の手順は説明に無いので, 大きさをそろえるとは言い切らない
  expect(filesHint(found)).toContain('大きさを合わせられない件は、理由を付けて飛ばす。')
  const sound = { ...MIXED, material: 'voice' }
  const voices = [
    { name: 'x', kind: 'text' },
    { name: 'voice', kind: 'audio', column: 'wav' },
  ]
  expect(
    filesHint(description(sound, { materials: voices as Description['materials'] })),
  ).toContain('周波数か長さを合わせられない件は、理由を付けて飛ばす。')

  // 先頭の入力データは, 列の名前を持たない
  const main = description(SMALL, { materials: [{ name: 'x', kind: 'image' }] })
  expect(filesHint(main)).toContain('学習のときと同じデータの、元の画像の代わりに、小さい画像 (')
})
