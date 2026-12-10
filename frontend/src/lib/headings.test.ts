import { bundleLabel, defaultKind, predictionHeadings } from './headings'

describe('画面に出す名前', () => {
  it('アプリが足した列は日本語にし, データの列と確率の列は元の名前のまま', () => {
    const headings = predictionHeadings({})
    expect(headings.expected_gain).toBe('見込みの得')
    expect(headings.gain_if_acted).toBe('行動したときの見込みの得')
    expect(headings.confidence).toBe('信頼度')
    expect(headings.action).toBe('行動')
    expect(headings['p:yes']).toBeUndefined()
    expect(headings.title).toBeUndefined()
    // 画像の列は画像の結果だけ (表のデータの path や label はユーザーの列の名前)
    expect(headings.width).toBeUndefined()
    expect(predictionHeadings({ image: true }).width).toBe('幅')
    expect(predictionHeadings({ image: true }).label).toBe('正解')
    expect(predictionHeadings({ text: true }).words).toBe('語の数')
    // 効果の列と, 量を決める意思決定の行動の列
    expect(predictionHeadings({ uplift: true }).treated).toBe('処置したときの予測')
    expect(predictionHeadings({ decisionType: 'quantity' }).action).toBe('足す量')
  })

  it('既定の名前は, 名前の後ろがタスクと一致し, 前が目的の列と一致するときだけ型の名前で読む', () => {
    const bundle = { target: 'label', task: 'classification' }
    expect(defaultKind('label_classification', bundle)).toBe('分類')
    // ユーザーが付けた, 形だけ同じ名前は読まない
    expect(defaultKind('売上_regression', { target: 'sales', task: 'regression' })).toBeNull()
    expect(defaultKind('group_a', bundle)).toBeNull()
    expect(defaultKind('label_regression', bundle)).toBeNull()
    // 目的の列の名前に使えない文字は, ML-Quest と同じく _ にしてから比べる
    expect(defaultKind('売上 額_regression', { target: '売上 額', task: 'regression' })).toBeNull()
    expect(defaultKind('売上_額_regression', { target: '売上 額', task: 'regression' })).toBe(
      '回帰',
    )
    // 目的の列が分からなければ, 問題の名前が分かるときだけ
    expect(defaultKind('label_classification', { task: 'classification' })).toBeNull()
    expect(defaultKind('label_classification', { problem: '論文', task: 'classification' })).toBe(
      '分類',
    )
  })

  it('既定の名前は問題の名前と型で出し, ユーザーが付けた名前はそのまま', () => {
    const result = { problem: '論文を見分ける', task: 'classification' }
    expect(bundleLabel('label_classification', result)).toBe('論文を見分ける (分類)')
    expect(bundleLabel('label_classification', { target: 'label', task: 'classification' })).toBe(
      '分類の推論パッケージ',
    )
    expect(bundleLabel('label_classification')).toBe('label_classification')
    expect(
      bundleLabel('論文を見分ける (label_classification/2026-12-10/22-51-29)', {
        task: 'classification',
      }),
    ).toBe('論文を見分ける (2026/12/10 22:51 に学習した分類)')
    expect(
      bundleLabel('label_classification/2026-12-10/22-51-29', {
        target: 'label',
        task: 'classification',
      }),
    ).toBe('2026/12/10 22:51 に学習した分類')
    expect(bundleLabel('売上_regression', { target: 'sales', task: 'regression' })).toBe(
      '売上_regression',
    )
    expect(bundleLabel('解約の引き止め (見本)', result)).toBe('解約の引き止め (見本)')
    expect(bundleLabel('天気_3日後の雨', result)).toBe('天気_3日後の雨')
    expect(bundleLabel(null)).toBe('')
  })
})
