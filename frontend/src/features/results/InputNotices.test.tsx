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
    // 前の推論の結果の列は、予測を使っていないことと直し方を出す
    expect(note).toHaveTextContent('推論に使わなかった列: prediction、status。')
    expect(note).toHaveTextContent('前の段の予測を入力に使うには、段をつないで推論してください。')
  })

  it('学習のデータに無いだけの列は、問題ないと分かる目立たない文で出す', () => {
    render(<InputNotices horizon={null} unused={['天気概況', 'メモ']} columns={[]} />)
    const note = screen.getByRole('note', { name: '推論の入力の注意' })
    expect(note).toHaveTextContent(
      '推論に使わなかった列: 天気概況、メモ。学習のデータに無い列なので、推論には使いませんでした。結果には影響しないので、そのままで問題ありません。',
    )
    expect(note).not.toHaveTextContent('段をつないで')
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
