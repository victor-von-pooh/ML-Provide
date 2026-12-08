import type { ChainReading } from '../api/types'
import { initialDraft, optionsOf } from './reading'

// 気象庁が項目 (最大風速) を足して, 最高気温が右にずれた CSV
const reading: ChainReading = {
  recorded: {
    header_row: 3,
    data_start: 6,
    columns: [0, 1, 4],
    names: ['date', 'temp_mean', 'temp_max'],
    headers: ['年月日', '平均気温(℃)', '最高気温(℃)'],
  },
  shape: {
    rows: [],
    options: { header_row: 3, data_start: 6, columns: [0, 1, 4, 5] },
    columns: [
      { position: 0, header: '年月日', note: '', values: [], used: true },
      { position: 1, header: '平均気温(℃)', note: '', values: [], used: true },
      { position: 2, header: '平均気温(℃)', note: '品質情報', values: [], used: false },
      { position: 3, header: '平均気温(℃)', note: '均質番号', values: [], used: false },
      { position: 4, header: '最大風速(m/s)', note: '', values: [], used: true },
      { position: 5, header: ' 最高気温（℃）', note: '', values: [], used: true },
    ],
    needed: true,
  },
  needs: [],
  error: '「天気」の段の読み方で読めません: 列の名前の行の左から 5 列目は「最大風速(m/s)」です。',
  columns: [],
  rows: 0,
  missing: [],
}

describe('推論するファイルの読み方の欄', () => {
  it('読めなければ案を使い、列の名前の行の文字列が同じ列に学習のときの名前を付ける', () => {
    const draft = initialDraft(reading)!
    expect(draft.headerRow).toBe('4')
    expect(draft.dataStart).toBe('7')
    expect(optionsOf(draft)).toEqual({
      header_row: 3,
      data_start: 6,
      columns: [0, 1, 4, 5],
      // 全角と前後の空白の違いでは止めない. 位置では当てない
      names: ['date', 'temp_mean', '最大風速(m/s)', 'temp_max'],
      headers: [],
      header: null,
    })
  })

  it('学習のときの読み方で読めれば、その読み方を初めの値にする', () => {
    const draft = initialDraft({ ...reading, error: null })!
    expect(optionsOf(draft).columns).toEqual([0, 1, 4])
    expect(optionsOf(draft).names).toEqual(['date', 'temp_mean', 'temp_max'])
  })

  it('空の列の名前では当てず、学習のときの名前は 1 回だけ使う', () => {
    const draft = initialDraft({
      ...reading,
      recorded: {
        ...reading.recorded,
        headers: ['', '平均気温(℃)'],
        names: ['空の列', 'temp_mean'],
      },
      shape: {
        ...reading.shape!,
        options: { header_row: 3, data_start: 6, columns: [0, 1, 2] },
        columns: [
          { position: 0, header: '', note: '', values: [], used: true },
          { position: 1, header: '平均気温(℃)', note: '', values: [], used: true },
          { position: 2, header: '平均気温(℃)', note: '', values: [], used: true },
        ],
      },
    })!
    expect(optionsOf(draft).names).toEqual(['列1', 'temp_mean', '平均気温(℃)'])
  })
})
