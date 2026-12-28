import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'

import type { ExperimentRow } from '../../api/types'
import { ExperimentsDialog } from './ExperimentsDialog'

// 書いた式で学習した実験は, 使う値ごとに登録でき, 作れなかった値は理由を読める

const run: Omit<ExperimentRow, 'path' | 'value' | 'reason'> = {
  project: '/project',
  problem: '画像を縮める',
  problem_ids: ['aaaa'],
  problems: [{ id: 'aaaa', name: '画像を縮める' }],
  experiment: 'squeeze/1',
  modified: '2026-12-28T00:00:00',
  bundle_id: null,
  verdict: {
    level: 'unknown',
    title: '学習は終わりました',
    text: null,
    chance: null,
    reason: null,
    split: null,
    rows: null,
    p_value: null,
  },
}

vi.mock('../../api/client', async () =>
  (await import('../../test/mockClient')).mockClient({
    api: {
      experiments: () =>
        Promise.resolve({
          problems: '/problems',
          projects: 1,
          truncated: false,
          experiments: [
            { ...run, path: '/project/inference/1', value: '戻した画像', reason: null },
            { ...run, path: null, value: '求めた倍率', reason: '計算する値ではありません。' },
          ],
        }),
    },
  }),
)

beforeEach(() => {
  // jsdom は dialog の showModal を持たないので, 開いた目印だけ付ける
  HTMLDialogElement.prototype.showModal = function (this: HTMLDialogElement) {
    this.open = true
  }
})

test('使う値ごとに登録でき、作れなかった値は理由を出す', async () => {
  const register = vi.fn()
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter>
        <ExperimentsDialog onClose={() => {}} onRegister={register} pending={false} error={null} />
      </MemoryRouter>
    </QueryClientProvider>,
  )
  const name = '戻した画像 / 画像を縮める (squeeze/1)'
  fireEvent.click(await screen.findByRole('button', { name: `${name} を登録` }))
  expect(register).toHaveBeenCalledWith('/project/inference/1', name, undefined, undefined)
  const row = screen.getByRole('row', { name: /求めた倍率/ })
  expect(row).toHaveTextContent('推論パッケージを作れませんでした。計算する値ではありません。')
  expect(screen.getAllByRole('button', { name: /を登録$/ })).toHaveLength(1)
})
