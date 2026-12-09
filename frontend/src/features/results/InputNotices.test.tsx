import { render, screen } from '@testing-library/react'

import { InputNotices } from './InputNotices'

describe('推論の入力の注意', () => {
  it('何期先の予測かと、推論に使わなかった列を出す', () => {
    render(
      <InputNotices
        horizon={3}
        unused={['prediction', 'status']}
        columns={['date', 'target_time', 'prediction']}
      />,
    )
    const note = screen.getByRole('note', { name: '推論の入力の注意' })
    expect(note).toHaveTextContent('その行の時点から 3 期先の値。')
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
    const note = screen.getByRole('note', { name: '推論の入力の注意' })
    expect(note).toHaveTextContent(
      'ファイルにある prediction:temp_mean、p:1 は前の推論の結果の列なので',
    )
    expect(note).toHaveTextContent('推論に使わなかった列: 天気概況。')
  })

  it('ずらす間隔が分かれば、答え合わせの文と同じく「3 日後」と書く', () => {
    render(<InputNotices horizon={3} freq="1D" unused={null} columns={['target_time']} />)
    const note = screen.getByRole('note', { name: '推論の入力の注意' })
    expect(note).toHaveTextContent('その行の時点から 3 日後の値。')
  })

  it('どちらも無ければ何も出さない', () => {
    const { container } = render(<InputNotices horizon={null} unused={[]} columns={[]} />)
    expect(container).toBeEmptyDOMElement()
  })

  it('時刻の列が無ければ、何期先かだけを出す', () => {
    render(<InputNotices horizon={1} unused={null} columns={['x']} />)
    const note = screen.getByRole('note', { name: '推論の入力の注意' })
    expect(note).toHaveTextContent('1 期先の値。')
    expect(note).not.toHaveTextContent('target_time')
  })
})
