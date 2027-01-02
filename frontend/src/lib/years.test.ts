import { formatCell, isYearColumn } from './years'

describe('年の列の見分け方', () => {
  it('名前が年を表し、値が全て 1000〜2999 の整数の列だけを年とみなす', () => {
    for (const name of ['year', 'Year', 'install_year', 'YearBuilt', 'GarageYrBlt', 'yr', '年'])
      expect(isYearColumn(name, [2012, 2021])).toBe(true)
    for (const name of ['設置年', '製造年度', '年代', '設置年 (西暦)', '西暦'])
      expect(isYearColumn(name, [2012, 2021])).toBe(true)
    // 名前が年でも, 値に年で読めない数があれば数の列
    for (const values of [
      [2012, 15000],
      [2012.5, 2021],
      [2012, 999],
      [2012, -1],
    ])
      expect(isYearColumn('year', values)).toBe(false)
    // 値が年に見えても, 名前が年でなければ数の列
    for (const name of ['hours', '価格', '年齢', '年収', '年間の件数', 'years', 'yearly_sales'])
      expect(isYearColumn(name, [2012, 2021])).toBe(false)
  })

  it('1 年あたりの数と、ある年の数の列は年とみなさない', () => {
    for (const name of ['sales_per_year', 'salesLastYear', 'this_year', '売上/年', '毎年', '前年'])
      expect(isYearColumn(name, [2012, 2021])).toBe(false)
    for (const name of ['売上_2020年', '2020 年', '前年度'])
      expect(isYearColumn(name, [2012, 2021])).toBe(false)
  })

  it('欠けた値と、年が分からない印の 0 があっても年とみなし、年が 1 つも無ければみなさない', () => {
    expect(isYearColumn('year', [2012, null, undefined, '', 0])).toBe(true)
    expect(isYearColumn('year', [0, null])).toBe(false)
    expect(isYearColumn('year', [])).toBe(false)
  })

  it('平均の列は、小数でも 1000 以上 3000 未満なら年とみなす', () => {
    expect(isYearColumn('year', [2011.4, 2019, null], true)).toBe(true)
    expect(isYearColumn('year', [2011.4, 12000], true)).toBe(false)
    expect(isYearColumn('hours', [2011.4], true)).toBe(false)
  })
})

describe('年の値の見せ方', () => {
  it('年は桁を区切らず、平均は小数 1 桁まで出す。ほかの数の区切りは変えない', () => {
    expect(formatCell(2012, true)).toBe('2012')
    expect(formatCell(2011.4166, true)).toBe('2011.4')
    expect(formatCell(2012, false)).toBe('2,012')
    expect(formatCell(null, true)).toBe('-')
    expect(formatCell('2012 (50 %)', true)).toBe('2012 (50 %)')
  })
})
