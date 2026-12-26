import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'

import type { ChainSummary } from '../../api/types'
import { ChainsCard } from './ChainsCard'

const chains: ChainSummary[] = [
  { id: 'aaaa', name: '傘の課題', parts: ['天気', '傘'], joinable: true },
  { id: 'bbbb', name: '読み上げの課題', parts: ['潜在空間', '読み上げ'], joinable: false },
]

vi.mock('../../api/client', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../../api/client')>()),
  useApi: () => ({ chains: () => Promise.resolve(chains) }),
}))

/** 段に分けた問題の行を描く */
function renderCard(project: string | null) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <MemoryRouter>
        <ChainsCard project={project} />
      </MemoryRouter>
    </QueryClientProvider>,
  )
}

test('段の間で表の列でないものを渡す問題は、段をつなぐ画面へ案内しない', async () => {
  renderCard(null)
  expect(await screen.findByRole('link', { name: '傘の課題' })).toBeInTheDocument()
  expect(screen.queryByText('読み上げの課題')).not.toBeInTheDocument()
})
