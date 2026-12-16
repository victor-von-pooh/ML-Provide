import { afterEach, describe, expect, it, vi } from 'vitest'

import { FETCH_FAILED_TEXT } from '../components/common-utils'
import { request } from './client'

/** fetch を 1 回だけ, 決まった応答で差し替える */
function respond(status: number, statusText: string, body: string) {
  vi.stubGlobal(
    'fetch',
    vi.fn(() => Promise.resolve(new Response(body, { status, statusText }))),
  )
}

describe('API のエラーメッセージ', () => {
  afterEach(() => {
    vi.unstubAllGlobals()
  })

  it('見つからない物の文はそのまま出す', async () => {
    respond(404, 'Not Found', JSON.stringify({ detail: '推論パッケージ abc が見つかりません' }))
    await expect(request('/api/bundles/abc')).rejects.toThrow('推論パッケージ abc が見つかりません')
  })

  it('既定の 404 は「API のエンドポイントが見つかりません」と出す', async () => {
    respond(404, 'Not Found', JSON.stringify({ detail: 'Not Found' }))
    await expect(request('/api/nowhere')).rejects.toThrow(
      'API のエンドポイントが見つかりません (404)',
    )
  })

  it('入力の検証のエラーは欄ごとに 1 行にする', async () => {
    const detail = [
      { loc: ['body', 'name'], msg: 'Field required' },
      { loc: ['query', 'limit'], msg: 'Input should be a valid integer' },
    ]
    respond(422, 'Unprocessable Entity', JSON.stringify({ detail }))
    await expect(request('/api/bundles')).rejects.toThrow(
      'name: Field required\nlimit: Input should be a valid integer',
    )
  })

  it('本文が JSON でなければ状態の番号と文', async () => {
    respond(404, 'Not Found', 'oops')
    await expect(request('/api/info')).rejects.toThrow('404 Not Found')
  })

  it('本文が JSON でない 500 以上の応答は, 英語の状態の文でなく日本語の文にする', async () => {
    respond(500, 'Internal Server Error', 'oops')
    await expect(request('/api/info')).rejects.toThrow(
      'サーバーから読めない応答が返りました (ステータスコード 500)。' +
        'サーバーを起動した端末に出ているログを確認してください。',
    )
  })

  it('サーバーに接続できないときは, 英語の Failed to fetch でなく日本語の文にする', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn(() => Promise.reject(new TypeError('Failed to fetch'))),
    )
    await expect(request('/api/info')).rejects.toThrow(FETCH_FAILED_TEXT)
  })
})
