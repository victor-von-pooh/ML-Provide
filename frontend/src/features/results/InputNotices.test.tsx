import { render, screen } from '@testing-library/react'

import { InputNotices } from './InputNotices'

describe('推論の入力の注意', () => {
  it('何期先の予測かと, 推論に使わなかった列を出す', () => {
    render(
      <InputNotices
        horizon={3}
        unused={['prediction', 'status']}
        columns={['date', 'target_time', 'prediction']}
      />,
    )
    const note = screen.getByRole('note', { name: '推論の入力の注意' })
    expect(note).toHaveTextContent('その行の時点から 3 期先の値です。')
    expect(note).toHaveTextContent('target_time の列')
    expect(note).toHaveTextContent('推論に使わなかった列があります: prediction、status。')
  })

  it('どちらも無ければ何も出さない', () => {
    const { container } = render(<InputNotices horizon={null} unused={[]} columns={[]} />)
    expect(container).toBeEmptyDOMElement()
  })

  it('時刻の列が無ければ, 何期先かだけを出す', () => {
    render(<InputNotices horizon={1} unused={null} columns={['x']} />)
    const note = screen.getByRole('note', { name: '推論の入力の注意' })
    expect(note).toHaveTextContent('1 期先の値です。')
    expect(note).not.toHaveTextContent('target_time')
  })
})
