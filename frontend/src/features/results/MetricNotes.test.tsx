import { render, screen, within } from '@testing-library/react'
import { afterEach } from 'vitest'

import names from '../../test/names.json'
import { setNames } from '../../lib/labels'
import { AnomalyEvaluationsTable } from './AnomalyCards'
import { MetricNotes } from './MetricNotes'
import { SearchSummaryCard } from './SearchCards'

afterEach(() => {
  setNames(names)
})

describe('指標の意味の文 (ML-Quest の表から引く)', () => {
  it('異常の評価の表の下に, Precision@K と PR-AUC の名前と意味の文を並べる', () => {
    render(
      <AnomalyEvaluationsTable
        evaluations={{
          test: { rows: 100, anomalies: 5, k: 5, precision_at_k: 0.8, average_precision: 0.7 },
        }}
      />,
    )
    const notes = screen.getByLabelText('指標の意味')
    expect(within(notes).getByText('Precision@K')).toBeInTheDocument()
    // 表の文は向きを書かないので, 名前の横に表の better から向きを添える
    expect(within(notes).getAllByText('(大きいほど良い)', { exact: false })).toHaveLength(2)
    expect(within(notes).getByText(names.metric_notes.precision_at_k)).toBeInTheDocument()
    expect(within(notes).getByText('PR-AUC')).toBeInTheDocument()
    expect(within(notes).getByText(names.metric_notes.average_precision)).toBeInTheDocument()
  })

  it('検索の評価は名前の下に意味の文を出し, 正解が同じ種類の写真であることを添える', () => {
    render(
      <SearchSummaryCard
        search={{
          k: 5,
          items: 40,
          max_latency_ms: null,
          labeled: true,
          latency: null,
          over_latency: null,
          evaluation: {
            split: 'valid',
            queries: 8,
            k: 5,
            recall_at_k: 0.9,
            ndcg_at_k: 0.8,
            recall_at_k_baseline: 0.5,
            ndcg_at_k_baseline: 0.4,
            recall_at_k_diff: 0.4,
            ndcg_at_k_diff: 0.4,
            baseline: null,
          },
        }}
      />,
    )
    expect(screen.getByText(names.metric_notes.recall_at_k)).toBeInTheDocument()
    expect(screen.getByText(names.metric_notes.ndcg_at_k)).toBeInTheDocument()
    expect(
      screen.getByText(/どちらもクエリごとに数えて平均した値。正解はクエリと同じ種類の写真。/),
    ).toBeInTheDocument()
  })

  it('表に行の無い ARI にも, METRIC_EXTRA_BETTER の向きを添える', () => {
    render(<MetricNotes metrics={['ari', 'ari_min', 'silhouette']} />)
    const notes = screen.getByLabelText('指標の意味')
    expect(within(notes).getAllByText('(大きいほど良い)', { exact: false })).toHaveLength(3)
    expect(within(notes).getByText('調整ランド指数 (ARI) の平均')).toHaveTextContent(
      '調整ランド指数 (ARI) の平均 (大きいほど良い)',
    )
  })

  it('表に向きの無い指標には向きを添えない', () => {
    setNames({ ...names, metric_better: {} })
    render(<MetricNotes metrics={['ari', 'silhouette']} />)
    const notes = screen.getByLabelText('指標の意味')
    expect(within(notes).queryByText('(大きいほど良い)', { exact: false })).toBeNull()
    expect(within(notes).getByText('調整ランド指数 (ARI) の平均')).toHaveTextContent(
      /^調整ランド指数 \(ARI\) の平均$/,
    )
  })

  it('名前の表を読み込む前は意味の文を出さない (キーを文として出さない)', () => {
    setNames({})
    const { container } = render(<MetricNotes metrics={['precision_at_k', 'average_precision']} />)
    expect(container).toBeEmptyDOMElement()
  })
})
