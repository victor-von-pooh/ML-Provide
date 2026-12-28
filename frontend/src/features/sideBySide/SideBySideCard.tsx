import { useMutation, useQuery } from '@tanstack/react-query'
import { useId, useState } from 'react'
import { Link, useNavigate } from 'react-router'

import { useApi } from '../../api/client'
import type { Bundle } from '../../api/types'
import { Button, Card, ErrorBox } from '../../components/common'
import { PathField } from '../../components/PathPicker'
import { formatTime } from '../../lib/format'
import { isRebuilt, modelNames, sideBySideStatus, sideKind } from '../../lib/sideBySide'

/** 出力の種類ごとの, 見比べ方と, 相手が無いときの文 */
const KINDS = {
  image: {
    about: '同じノイズから 2 つのモデルが作ったものを 30 組並べて、どちらが良いかを目で決めます。',
    alone: '見比べるには、画像を作る推論パッケージがもう 1 つ必要です。',
  },
  text: {
    about:
      '同じ文を渡して 2 つのモデルが作った文を 30 組まで並べて、どちらが良いかを読んで決めます。',
    alone: '見比べるには、文から文を作る推論パッケージがもう 1 つ必要です。',
  },
}

/** もう 1 つの推論パッケージを選んで見比べを始める欄と, 前の見比べの一覧 */
export function SideBySideCard({ bundle }: { bundle: Bundle }) {
  const api = useApi()
  const navigate = useNavigate()
  const selectId = useId()
  const sourceId = useId()
  const [picked, setPicked] = useState('')
  const [source, setSource] = useState('')
  const kind = sideKind(bundle) ?? 'image'
  const written = kind === 'text'
  const ready = !written || source.trim() !== ''
  const bundles = useQuery({ queryKey: ['bundles'], queryFn: api.bundles })
  const before = useQuery({
    queryKey: ['side-by-side', 'of', bundle.id],
    queryFn: () => api.sideBySides(bundle.id),
  })
  const start = useMutation({
    mutationFn: (other: string) =>
      api.startSideBySide(
        [bundle.id, other],
        written ? { source: source.trim(), options: null } : undefined,
      ),
    onSuccess: (view) => navigate(`/side-by-side/${view.id}`),
  })
  const others = (bundles.data ?? []).filter(
    (other) => other.id !== bundle.id && sideKind(other) === kind,
  )
  const names = modelNames(others)
  const other = others.find((each) => each.id === picked) ?? others[0]
  return (
    <Card title="ほかのモデルと見比べる">
      <p className="text-sm text-ink-2">{KINDS[kind].about}</p>
      {bundles.error && <ErrorBox error={bundles.error} live={false} />}
      {bundles.data && !other && <p className="mt-3 text-sm text-ink-2">{KINDS[kind].alone}</p>}
      {other && written && (
        <div className="mt-3">
          <PathField
            id={sourceId}
            label="2 つのモデルに渡す文のデータ"
            value={source}
            onChange={setSource}
            hint="どちらのモデルも学習に使っていない件だけを使います。文の列の名前は、学習したときのデータと同じにしてください。"
          />
        </div>
      )}
      {other && (
        <div className="mt-3 flex flex-wrap items-end gap-3">
          <div className="min-w-0">
            <label htmlFor={selectId} className="mb-1 block text-xs text-ink-2">
              見比べる相手
            </label>
            <select
              id={selectId}
              value={other.id}
              onChange={(event) => setPicked(event.target.value)}
              className="h-8 max-w-full rounded-lg border border-line bg-surface px-2 text-sm"
            >
              {others.map((each, index) => (
                <option key={each.id} value={each.id}>
                  {names[index]}
                </option>
              ))}
            </select>
          </div>
          <Button disabled={start.isPending || !ready} onClick={() => start.mutate(other.id)}>
            見比べる
          </Button>
        </div>
      )}
      {start.error && (
        <div className="mt-3">
          <ErrorBox error={start.error} />
        </div>
      )}
      {before.error && (
        <div className="mt-3">
          <ErrorBox error={before.error} live={false} />
        </div>
      )}
      {!!before.data?.length && (
        <div className="mt-4">
          <h3 className="text-sm font-medium">前の見比べ</h3>
          <ul className="mt-1 flex flex-col gap-1 text-sm">
            {before.data.map((view) => {
              const partner = view.models.findIndex((model) => model.bundle !== bundle.id)
              return (
                <li key={view.id}>
                  <Link
                    to={`/side-by-side/${view.id}`}
                    className="text-accent-text hover:underline"
                  >
                    「{modelNames(view.models)[partner]}」との見比べ
                  </Link>
                  <span className="text-ink-3">
                    {' '}
                    ({formatTime(view.created_at)}): {sideBySideStatus(view)}
                    {isRebuilt(view) && ' (作り直す前のモデル)'}
                  </span>
                </li>
              )
            })}
          </ul>
        </div>
      )}
    </Card>
  )
}
