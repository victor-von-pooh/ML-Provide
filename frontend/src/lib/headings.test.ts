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

  it('学習のプロジェクトの既定の名前を型の名前で読む', () => {
    expect(defaultKind('label_classification')).toBe('分類')
    expect(defaultKind('売上_regression')).toBe('回帰')
    expect(defaultKind('purchased_uplift')).toBe('効果の見積もり')
    expect(defaultKind('group_4')).toBe('グループ分け')
    expect(defaultKind('解約の引き止め')).toBeNull()
    expect(defaultKind('my_model')).toBeNull()
  })

  it('既定の名前は問題の名前と型で出し, ユーザーが付けた名前はそのまま', () => {
    expect(bundleLabel('label_classification', '論文を見分ける')).toBe('論文を見分ける (分類)')
    expect(bundleLabel('label_classification')).toBe('分類の推論パッケージ')
    expect(bundleLabel('論文を見分ける (label_classification/2026-12-10/22-51-29)')).toBe(
      '論文を見分ける (分類、2026-12-10 22:51 の学習)',
    )
    expect(bundleLabel('label_classification/2026-12-10/22-51-29')).toBe(
      '分類、2026-12-10 22:51 の学習',
    )
    expect(bundleLabel('解約の引き止め (見本)')).toBe('解約の引き止め (見本)')
    expect(bundleLabel('天気_3日後の雨')).toBe('天気_3日後の雨')
    expect(bundleLabel(null)).toBe('')
  })
})
