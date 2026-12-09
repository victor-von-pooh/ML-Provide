import type { FileReading } from '../api/types'
import { initialDraft, optionsOf } from './reading'

// 気象庁が項目 (最大風速) を足して, 最高気温が右にずれた CSV
const reading: FileReading = {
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
  answers: [],
  error: '列の名前の行の左から 5 列目は「最大風速(m/s)」です。',
  part: '天気',
  by_reading: true,
  columns_known: true,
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

  it('モデルが使わない列は最初から外し、答え合わせに使う列は残す', () => {
    const needs = [
      { column: 'date', parts: ['天気'] },
      { column: 'temp_mean', parts: ['天気'] },
    ]
    // ファイルからの案: 要る列がそろうので、学習のデータに無い最大風速を外す. 最高気温は
    // 正解の列を作る元の列なので残す
    const draft = initialDraft({ ...reading, needs, answers: ['temp_max'] })!
    expect(optionsOf(draft).columns).toEqual([0, 1, 5])
    expect(optionsOf(draft).names).toEqual(['date', 'temp_mean', 'temp_max'])
    // 学習のときの読み方: 学習で削除した最高気温を外す
    const recorded = initialDraft({ ...reading, error: null, needs })!
    expect(optionsOf(recorded).columns).toEqual([0, 1])
  })

  it('答え合わせに使う列の見出しが違って名前を当てられなければ、名前を当てられなかった列を残す', () => {
    const needs = [
      { column: 'date', parts: ['天気'] },
      { column: 'temp_mean', parts: ['天気'] },
    ]
    // 降水量は学習のときの記録に無いので、名前を当てられない
    const draft = initialDraft({ ...reading, needs, answers: ['rain'] })!
    expect(optionsOf(draft).columns).toEqual([0, 1, 4])
    expect(optionsOf(draft).names).toEqual(['date', 'temp_mean', '最大風速(m/s)'])
  })

  it('答えの列が無い新しいデータでは、名前を当てられなかった列を外さない', () => {
    const needs = [
      { column: 'date', parts: ['天気'] },
      { column: 'temp_mean', parts: ['天気'] },
    ]
    // ラベル無しで推論するファイルには正解の列 label が無いので、答え合わせの列がそろわない
    // (見出しの違う答えの列を黙って外すより、使わなかった列の文が出る方が害が小さい)
    const draft = initialDraft({ ...reading, needs, answers: ['label'] })!
    expect(optionsOf(draft).columns).toEqual([0, 1, 4])
  })

  it('要る列がそろわなければ、名前を当てられなかった列を名前の付け直しの候補として残す', () => {
    const needs = [
      { column: 'date', parts: ['天気'] },
      { column: 'wind_max', parts: ['天気'] },
    ]
    const draft = initialDraft({ ...reading, needs })!
    // 学習のときの名前を付けた temp_mean と temp_max は使わないので外す
    expect(optionsOf(draft).columns).toEqual([0, 4])
    expect(optionsOf(draft).names).toEqual(['date', '最大風速(m/s)'])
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
