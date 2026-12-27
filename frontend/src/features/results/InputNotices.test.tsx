import { fireEvent, render, screen } from '@testing-library/react'

import { InputNotices } from './InputNotices'

describe('推論に渡したデータの注意', () => {
  it('何期先の予測かと、推論に使わなかった列を出す', () => {
    render(
      <InputNotices
        horizon={3}
        unused={['prediction', 'status']}
        columns={['date', 'target_time', 'prediction']}
      />,
    )
    const note = screen.getByRole('note', { name: '推論に渡したデータの注意' })
    expect(note).toHaveTextContent('その行の時点から 3 期先の値です。')
    expect(note).toHaveTextContent('target_time の列')
    // 前の推論の結果の列は、列の名前を入れて、予測を使っていないことと直し方を出す
    expect(note).toHaveTextContent(
      'ファイルにある prediction は前の推論の結果の列なので、推論には使っていません。',
    )
    expect(note).toHaveTextContent('前の段の予測を使いたいときは、段をつないで推論してください。')
    // 業務の CSV にもある status は、前の結果の列と見なさない
    expect(note).toHaveTextContent('推論に使わなかった列: status。')
  })

  it('名前の違う予測の列とクラスの確率の列も、前の推論の結果の列として注意する', () => {
    render(
      <InputNotices
        horizon={null}
        unused={['prediction:temp_mean', 'p:1', '天気概況']}
        columns={[]}
      />,
    )
    const note = screen.getByRole('note', { name: '推論に渡したデータの注意' })
    expect(note).toHaveTextContent(
      'ファイルにある prediction:temp_mean、p:1 は前の推論の結果の列なので',
    )
    expect(note).toHaveTextContent('推論に使わなかった列: 天気概況。')
  })

  it('学習のデータと照らし合わせた結果は、学習のデータに無い列と言い切り、使いたいときにすることを出す', () => {
    render(<InputNotices horizon={null} unused={['天気概況']} columns={[]} checked />)
    const note = screen.getByRole('note', { name: '推論に渡したデータの注意' })
    expect(note).toHaveTextContent(
      '推論に使わなかった列: 天気概況。学習のデータに無い列なので、モデルは使っていません。' +
        '結果には影響しないので、このままで問題ありません。',
    )
    // 使いたいときの手順は閉じた欄に入れ、初めは見せない (結論を押し下げないため)
    const toggle = screen.getByText('この列も推論に使いたいとき')
    const details = toggle.closest('details')
    expect(details).not.toHaveAttribute('open')
    for (const item of screen.getAllByRole('listitem')) expect(item).not.toBeVisible()
    // 開くと、問題の設定から推論までの手順を、段階の順に番号付きで出す
    fireEvent.click(toggle)
    expect(details).toHaveAttribute('open')
    for (const item of screen.getAllByRole('listitem')) expect(item).toBeVisible()
    expect(note).toHaveTextContent('次の順に進めてください。')
    const steps = screen.getAllByRole('listitem').map((item) => item.textContent)
    expect(steps).toEqual([
      '問題の設定の段階で、列が手元のデータに入るようにしてください。先頭に説明の行がある CSV では、「読み方を変える」で使う列に入れます。',
      '同じ段階で、学習に使う列を選ぶ問い (「予測の時点で分かっている列はどれですか」など) で、列を選んでください。',
      'データの分析の段階で、データセットを書き出し直してください。',
      'モデルの作成・選定の段階で、モデルの定義をデータセットに合わせ直してください。',
      '学習・評価の段階で、学習し直してください。',
      '新しい推論パッケージで、推論し直してください。',
    ])
  })

  it('段をつないだ結果は、どの段にも無い列と書き、列を使いたい段を指す', () => {
    render(<InputNotices horizon={null} unused={['memo', 'note']} columns={[]} checked chained />)
    const note = screen.getByRole('note', { name: '推論に渡したデータの注意' })
    expect(note).toHaveTextContent('どの段の学習のデータにも無い列なので、モデルは使っていません。')
    // 2 つ以上の列は「これらの列」と呼ぶ
    expect(screen.getByText('これらの列も推論に使いたいとき')).toBeInTheDocument()
    expect(note).toHaveTextContent('同じ段階で、列を使いたい段の、学習に使う列を選ぶ問い')
    expect(note).toHaveTextContent('学習・評価の段階で、列を使いたい段を学習し直してください。')
  })

  it('照らし合わせる前に保存した結果は、学習のデータに無いとは言い切らない', () => {
    render(<InputNotices horizon={null} unused={['memo']} columns={[]} />)
    const note = screen.getByRole('note', { name: '推論に渡したデータの注意' })
    expect(note).toHaveTextContent('モデルが使わない列なので、推論には使っていません。')
    expect(note).not.toHaveTextContent('学習のデータに無い')
    expect(screen.getByText('この列も推論に使いたいとき')).toBeInTheDocument()
  })

  it('1 期先からの全てを当てた結果は、いちばん先の期だけの予測のように書かない', () => {
    const columns = [
      'target_time',
      'prediction',
      'prediction:sales_lead1',
      'prediction:sales_lead2',
    ]
    render(<InputNotices horizon={2} unused={null} columns={columns} />)
    const note = screen.getByRole('note', { name: '推論に渡したデータの注意' })
    expect(note).toHaveTextContent('その行の時点の 1 期先から 2 期先までの値です。')
    expect(note).toHaveTextContent('いちばん先の時点は target_time の列にあります。')
  })

  it('ずらす間隔が分かれば、答え合わせの文と同じく「3 日後」と書く', () => {
    render(<InputNotices horizon={3} freq="1D" unused={null} columns={['target_time']} />)
    const note = screen.getByRole('note', { name: '推論に渡したデータの注意' })
    expect(note).toHaveTextContent('その行の時点から 3 日後の値です。')
  })

  it('重複する行の予測が入った行の数と、理由と、直し方を出す', () => {
    render(
      <InputNotices
        horizon={null}
        unused={['memo']}
        columns={[]}
        copied={[{ part: null, rows: 1234 }]}
        part="top"
      />,
    )
    const note = screen.getByRole('note', { name: '推論に渡したデータの注意' })
    expect(note).toHaveTextContent(
      '重複とみなした 1,234 行には、その行の予測ではなく、重複する行のうち表で上にある行の予測が' +
        '入っています。過去の値を学習のときと同じ行から作れるように、推論でも重複を除くからです。' +
        '行ごとに別の予測が要るときは、データの分析の段階で重複を除く手順を見直して、学習し直してください。',
    )
    expect(note).not.toHaveTextContent('memo')
  })

  it('段をつないだ結果は、重複する行の予測を入れた段を呼び方で指し、1 文にまとめる', () => {
    render(
      <InputNotices
        horizon={null}
        unused={null}
        columns={[]}
        copied={[
          { part: '1 段目「天気」', rows: 2 },
          { part: '2 段目「傘」', rows: 5 },
        ]}
      />,
    )
    expect(screen.getByRole('note', { name: '推論に渡したデータの注意' })).toHaveTextContent(
      '1 段目「天気」で重複とみなした 2 行と、2 段目「傘」で重複とみなした 5 行には、' +
        'その行の予測ではなく、重複する行のうち表で上にある行の予測が入っています。過去の値を',
    )
  })

  it('推論に使わなかった列の補足には、重複する行の予測が入った行を出さない', () => {
    const { container } = render(
      <InputNotices
        horizon={null}
        unused={null}
        columns={[]}
        copied={[{ part: null, rows: 3 }]}
        part="unused"
      />,
    )
    expect(container).toBeEmptyDOMElement()
  })

  it('どちらも無ければ何も出さない', () => {
    const { container } = render(<InputNotices horizon={null} unused={[]} columns={[]} />)
    expect(container).toBeEmptyDOMElement()
  })

  it('時刻の列が無ければ、何期先かだけを出す', () => {
    render(<InputNotices horizon={1} unused={null} columns={['x']} />)
    const note = screen.getByRole('note', { name: '推論に渡したデータの注意' })
    expect(note).toHaveTextContent('1 期先の値です。')
    expect(note).not.toHaveTextContent('target_time')
  })
})
