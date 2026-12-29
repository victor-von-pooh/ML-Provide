import type { FormulaTake } from '../api/types'
import {
  columnsProblem,
  columnsText,
  isArrayFile,
  takeOptions,
  takesHint,
  takesLabel,
  takeText,
  writtenColumns,
} from './takes'

/** 測ったデータを渡す値 (2 個の複素数) */
function take(more: Partial<FormulaTake> = {}): FormulaTake {
  return {
    name: '波',
    shape: [2],
    complex: true,
    columns: ['波 1 実部', '波 1 虚部', '波 2 実部', '波 2 虚部'],
    low: 0.7512,
    high: 1.2468,
    size_low: 0.9004,
    size_high: 1.1,
    ...more,
  }
}

const TEMPERATURE = take({
  name: '温度',
  shape: [1],
  complex: false,
  columns: ['温度'],
  low: -5,
  high: 12345.6,
})

test('1 件の中身と学習で見た範囲を言う', () => {
  expect(takeText(take())).toBe('1 件が 2 個の複素数、学習で見た大きさ (RMS) 0.9〜1.1')
  expect(takeText(take({ shape: [2, 3], complex: false }))).toBe(
    '1 件が 2 × 3 個の数、学習で見た大きさ (RMS) 0.9〜1.1',
  )
  // 1 件が 1 つの数なら, 値の範囲をそのまま言う
  expect(takeText(TEMPERATURE)).toBe('1 件が 1 つの数、学習で見た値 -5〜12,346')
  expect(takeText(take({ shape: [1] }))).toBe(
    '1 件が 1 つの複素数、学習で見た値の絶対値 0.751〜1.25',
  )
})

test('種類を渡す値は、名前を番号の順に言う', () => {
  const kind = (kinds: string[]) => take({ name: '材質', shape: [1], complex: false, kinds })
  const metals = kind(['木', '鉄', '銅'])
  expect(takeText(metals)).toBe('木、鉄、銅 のどれかの名前か、その順の番号 0〜2')
  expect(takesHint([metals])).toContain(
    '渡すのは 材質 (木、鉄、銅 のどれかの名前か、その順の番号 0〜2)。',
  )
  expect(takesHint([metals])).toContain(
    '空か数でない値のある件と、学習に無い種類の件は、理由を付けて飛ばす。',
  )
  // 種類を渡さない値には, 種類の話をしない
  expect(takesHint([TEMPERATURE])).toContain('空か数でない値のある件は、理由を付けて飛ばす。')
  // 名前が数の種類は, 表に書いた数を名前とだけみなす
  expect(takeText(kind(['10', '20']))).toBe('10、20 のどれかの名前。配列では、その順の番号 0〜1')
  expect(takeText(kind(['木']))).toBe('木 のどれかの名前か、その順の番号 0')
})

test('渡せるファイルの種類を、値の数と列の多さに合わせて言う', () => {
  expect(takesLabel([take()], true)).toBe(
    '測ったデータ (配列のファイル .npy か .npz、または 1 行に 1 件を書いた表)',
  )
  expect(takesLabel([take()], false)).toBe('測ったデータ (配列のファイル .npy か .npz)')
  // .npy は名前を持たないので, 2 つ以上の値は渡せない
  expect(takesLabel([take(), TEMPERATURE], true)).toBe(
    '測ったデータ (配列のファイル .npz、または 1 行に 1 件を書いた表)',
  )
})

test('配列の形を、値の数に合わせて言う', () => {
  expect(takesHint([take()])).toContain(
    '渡すのは 波 (1 件が 2 個の複素数、学習で見た大きさ (RMS) 0.9〜1.1)。配列は先頭の軸に件を並べ、形を (件数, 2) にする。',
  )
  expect(takesHint([take(), TEMPERATURE])).toContain(
    '波 を (件数, 2)、温度 を (件数, 1) の形にし、この名前で 1 つの .npz に入れる。',
  )
})

test('列の名前が多いときは、間を省く', () => {
  const names = Array.from({ length: 41 }, (_, index) => `動き ${index + 1}`)
  expect(columnsText(names)).toBe('動き 1、動き 2、動き 3、動き 4、…、動き 41')
  expect(columnsText(names.slice(0, 16))).toBe(names.slice(0, 16).join('、'))
})

test('配列のファイルを、末尾の文字から見分ける', () => {
  expect(['/data/a.npy', ' /data/a.NPZ '].map(isArrayFile)).toEqual([true, true])
  expect(['/data/a.csv', '/data/npy', ''].map(isArrayFile)).toEqual([false, false, false])
})

test('書いた列の名前を、改行、タブ、カンマで分ける', () => {
  expect(writtenColumns('ch1, ch2,')).toEqual(['ch1', 'ch2'])
  // 改行かタブがあれば, 名前の中のカンマでは分けない
  expect(writtenColumns('電圧, 左\n電圧, 右')).toEqual(['電圧, 左', '電圧, 右'])
  expect(writtenColumns('ch1\tch2')).toEqual(['ch1', 'ch2'])
})

test('書いた列の数が合わないときだけ伝え、書いた名前だけを送る', () => {
  expect(columnsProblem(take(), 'a, b')).toBe('波 の列は 4 列。今は 2 列なので、数を合わせる。')
  expect([columnsProblem(take(), ' '), columnsProblem(take(), 'a,b,c,d')]).toEqual([null, null])
  expect(takeOptions([take(), TEMPERATURE], { 温度: 't', 波: '' })).toEqual({
    takes: { 温度: ['t'] },
  })
  expect(takeOptions([take()], {})).toBeUndefined()
})
