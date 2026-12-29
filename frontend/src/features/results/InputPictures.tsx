import { useQuery } from '@tanstack/react-query'
import { useMemo } from 'react'

import { useApi } from '../../api/client'
import type { InputPicture, Result } from '../../api/types'
import { Spinner } from '../../components/common'
import { imagePixels } from '../../lib/artifacts'
import { PixelCanvas } from './PixelCanvas'

/** 元の画像 1 枚. 描けなければ理由だけを出す */
function Picture({ input }: { input: InputPicture }) {
  const { name, place, picture, note } = input
  const pixels = useMemo(() => (picture ? imagePixels(picture.image) : null), [picture])
  const title = `入力${name === null ? '' : `「${name}」`}`
  return (
    <figure className="flex max-w-80 flex-col gap-3 text-sm">
      <figcaption className="text-ink-2">
        {title}
        {place && <span className="ml-2 font-mono text-xs break-all">{place}</span>}
      </figcaption>
      {pixels && <PixelCanvas pixels={pixels} label={`${title} (${place ?? '名前なし'})`} />}
      {note && <p className="text-xs text-ink-2">{note}</p>}
    </figure>
  )
}

/** 結果の行の推論に使った元の画像 (画像を使わない推論パッケージの結果では, 何も出さない) */
export function InputPictures({ result, row }: { result: Result; row: number }) {
  const api = useApi()
  const inputs = useQuery({
    queryKey: ['input-pictures', result.id, row],
    queryFn: () => api.inputPictures(result.id, row),
    enabled: result.kind === 'image',
    retry: false,
  })
  if (result.kind !== 'image') return null
  if (inputs.isPending) return <Spinner label="元の画像を読み込んでいます" />
  if (inputs.error)
    return <p className="text-xs text-ink-2">元の画像を出せない: {inputs.error.message}</p>
  return inputs.data.pictures.map((input) => (
    <Picture key={`${input.name}/${input.place}`} input={input} />
  ))
}
