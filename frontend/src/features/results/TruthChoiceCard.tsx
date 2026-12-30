import { useMutation, useQueryClient } from '@tanstack/react-query'
import { Play } from 'lucide-react'
import { useState } from 'react'
import { useNavigate } from 'react-router'

import { useApi } from '../../api/client'
import type { ArrayChoices, Result } from '../../api/types'
import { Button, Card, ErrorBox } from '../../components/common'
import {
  type PickedArrays,
  pickedOptions,
  truthArrays,
  TRUTH_CHOICE_TITLE,
} from '../../lib/arrayChoice'
import { useStage } from '../../lib/stage'
import { ArrayChoiceFields } from '../arrays/ArrayChoiceFields'

/**
 * 渡したデータの中のどの配列が正解かを選び, 推論し直すカード. 正解の名前が学習のときと違うだけなら, 名前を
 * 変えて保存し直さなくても誤差を見られるようにする
 */
export function TruthChoiceCard({ result, choices }: { result: Result; choices: ArrayChoices }) {
  const api = useApi()
  const client = useQueryClient()
  const navigate = useNavigate()
  const { onProgressChange } = useStage()
  const [picked, setPicked] = useState<PickedArrays | null>(null)
  const predict = useMutation({
    mutationFn: (options: Record<string, string>) =>
      api.predict(result.bundle_id ?? '', {
        source: result.source ?? '',
        options: { ...result.options, ...options },
      }),
    onSuccess: (next) => {
      client.invalidateQueries({ queryKey: ['results'] })
      onProgressChange()
      navigate(`/results/${next.id}`)
    },
  })
  const input = picked?.input ?? choices.input ?? ''
  // 正解にできる配列が 1 つだけなら, 選んでおく
  const [only, ...rest] = truthArrays(choices, input)
  const target = picked?.target ?? (only && rest.length === 0 ? only.name : '')
  const ready = target !== '' && (input !== '' || choices.inputs.length === 0)
  return (
    <Card title={TRUTH_CHOICE_TITLE}>
      <form
        className="flex flex-col gap-3 text-sm"
        onSubmit={(event) => {
          event.preventDefault()
          if (ready) predict.mutate(pickedOptions(choices, { input, target }))
        }}
      >
        <p className="text-ink-2">
          渡したデータの中に、正解にできる形の配列があります。どれが正解かを選ぶと、名前を変えて保存し直さなくても、予測の誤差を見られます。
        </p>
        <ArrayChoiceFields
          id="truth-array"
          choices={choices}
          picked={{ input, target }}
          noTarget="選んでください"
          onChange={(next) => {
            setPicked(next)
            predict.reset()
          }}
        />
        {predict.error && <ErrorBox error={predict.error} />}
        <div className="flex justify-end">
          <Button
            type="submit"
            variant="primary"
            icon={Play}
            disabled={!ready || predict.isPending}
          >
            {predict.isPending ? '推論しています…' : '正解と比べて推論し直す'}
          </Button>
        </div>
      </form>
    </Card>
  )
}
