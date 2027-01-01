import { useMutation } from '@tanstack/react-query'
import { Download } from 'lucide-react'

import { useApi } from '../../api/client'
import type { PicturesTold } from '../../api/types'
import { Button, ErrorBox } from '../../components/common'
import { saveFile } from '../../lib/saveFile'

/** 受け取った枚数と, 範囲の外の値を切った画像の数 */
function toldText({ count, cut, values, skipped }: PicturesTold): string {
  return [
    `画像 ${count.toLocaleString()} 枚を zip で受け取った。`,
    cut > 0
      ? `このうち ${cut.toLocaleString()} 枚で、範囲の外の値を黒か白に切った (合わせて ${values.toLocaleString()} 個)。画像ごとの数は zip の中の一覧.csv にある。`
      : '黒か白に切った値は無い。',
    skipped > 0 ? `推論しなかった ${skipped.toLocaleString()} 件の画像は無い。` : '',
  ].join('')
}

/** 全ての件の画像を, 画面と同じ絵の .png で, まとめて受け取るボタン */
export function PictureFiles({ id, count }: { id: string; count: number }) {
  const api = useApi()
  const files = useMutation({
    mutationFn: () => api.pictures(id),
    onSuccess: ({ file }) => saveFile(file, `${id}-png.zip`),
  })
  return (
    <div className="flex flex-col items-start gap-2 text-sm">
      <Button icon={Download} onClick={() => files.mutate()} disabled={files.isPending}>
        {files.isPending
          ? `${count.toLocaleString()} 枚を .png にしています…`
          : `${count.toLocaleString()} 枚を全て .png で受け取る (zip)`}
      </Button>
      {files.data && (
        <p role="status" className="text-ink-2">
          {toldText(files.data.told)}
        </p>
      )}
      {files.error && <ErrorBox error={files.error} />}
    </div>
  )
}
