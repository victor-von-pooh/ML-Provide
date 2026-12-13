import { chosenProblem, showAllLabel } from './bundleScope'

describe('「表示する物」のチェックの文', () => {
  it('問題は名前で書き、名前を読めなければ識別子を書かずに「選んだ問題」とだけ書く', () => {
    expect(showAllLabel('傘を持っていくか')).toBe(
      '全ての推論パッケージを出す (出さなければ、選んだ問題「傘を持っていくか」の推論パッケージだけ)',
    )
    for (const name of [null, undefined, '', '  ']) {
      expect(showAllLabel(name)).toBe(
        '全ての推論パッケージを出す (出さなければ、選んだ問題の推論パッケージだけ)',
      )
    }
  })
})

describe('選んだ問題の書き方', () => {
  it('名前を読めれば「選んだ問題「<名前>」」、読めなければ「選んだ問題」とだけ書く', () => {
    expect(chosenProblem(' 解約の予測 ')).toBe('選んだ問題「解約の予測」')
    for (const name of [null, undefined, '', '  ']) expect(chosenProblem(name)).toBe('選んだ問題')
  })
})
