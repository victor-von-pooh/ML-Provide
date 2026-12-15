import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { useEffect, useMemo, useState, useSyncExternalStore } from 'react'
import { BrowserRouter } from 'react-router'

import { App } from './App'
import { ApiContext, ApiError, createApi } from './api/client'
import { getNames, namesFailed, setNames, setNamesFailed, subscribeNames } from './lib/labels'
import { StageContext, type StageKey, type StageValue } from './lib/stage'
import { ThemeProvider } from './lib/theme'

/** 推論の段階の画面のルートの部品の props (ML-Studio と単独で同じ形) */
export interface StageAppProps {
  /** 画面のパスの頭 (例 `/infer`). 単独では `""` */
  basename: string
  /** API の頭 (例 `/api/infer`). 単独では `/api` */
  apiBase: string
  /** 問題の設定の段階の API の頭 (例 `/api/problem`). 渡したときだけ「この値を問題に反映する」を出す */
  problemApiBase?: string
  /** ML-Studio で選んだ問題の識別子. null は選んでいない (実験と推論パッケージの一覧を絞らない) */
  project: string | null
  /** 推論パッケージに保存場所の別の問題の設定をつないだときに, その識別子で呼ぶ */
  onProjectChange: (project: string | null) => void
  /** 問題の設定の一覧が変わったときに呼ぶ (このアプリは一覧を変えないので呼ばない) */
  onProjectsChange: () => void
  /** ML-Studio に載せたか (アプリの名前とライトモードとダークモードの切り替えを出さず, ライトモードかダークモードかは読むだけにする) */
  embedded: boolean
  /** 段階をまたいで移ってほしいときに呼ぶ (単独では渡さない) */
  onStageChange?: (stage: StageKey) => void
  /** 次の段階の行き先 (推論は最後の段階なので使わない. 単独では渡さない) */
  nextStage?: StageKey | null
  /** 段階の物が変わったときに呼ぶ (単独では渡さない. 今は呼ばない) */
  onProgressChange?: () => void
}

/** 単独で何もしない onProgressChange */
const noop = () => {}

/** 部品ごとの TanStack Query の client */
function makeQueryClient(): QueryClient {
  return new QueryClient({
    defaultOptions: {
      queries: {
        refetchOnWindowFocus: false,
        // エラーの応答などのユーザー側のエラーは繰り返さない
        retry: (count, error) => !(error instanceof ApiError && error.status < 500) && count < 1,
      },
    },
  })
}

/**
 * 推論の段階の画面のルートの部品
 *
 * 自分のルーター (basename の下) と TanStack Query の client を持つ. 単独では main.tsx が
 * 既定の値 (basename `""`, apiBase `/api`, project null, embedded false) で描く
 */
export function StageApp({
  basename,
  apiBase,
  problemApiBase,
  project,
  onProjectChange,
  embedded,
  onStageChange,
  nextStage,
  onProgressChange,
}: StageAppProps) {
  const [queryClient] = useState(makeQueryClient)
  const api = useMemo(() => createApi(apiBase, problemApiBase), [apiBase, problemApiBase])
  // 名前の表は起動のときに 1 回読み込む. 読み込んだ表を置くと, 全体を描き直す (読み込む前と,
  // 読み込めなかったときは, キーのまま出す. 読み込めなかったときは, 上に 1 か所だけ通知を出す)
  useSyncExternalStore(subscribeNames, getNames)
  const failed = useSyncExternalStore(subscribeNames, namesFailed)
  useEffect(() => {
    let alive = true
    api
      .names()
      .then((names) => {
        if (alive) setNames(names)
      })
      .catch(() => {
        if (alive) setNamesFailed()
      })
    return () => {
      alive = false
    }
  }, [api])
  const stage = useMemo<StageValue>(
    () => ({
      project,
      onProjectChange,
      embedded,
      canReflect: problemApiBase !== undefined,
      onStageChange,
      nextStage,
      onProgressChange: onProgressChange ?? noop,
    }),
    [
      project,
      onProjectChange,
      embedded,
      problemApiBase,
      onStageChange,
      nextStage,
      onProgressChange,
    ],
  )
  return (
    <ThemeProvider readOnly={embedded}>
      <QueryClientProvider client={queryClient}>
        <ApiContext.Provider value={api}>
          <StageContext.Provider value={stage}>
            <BrowserRouter basename={basename}>
              {/* 部品の範囲の目印 (ML-Studio の画面で押したキーを拾わないため. 箱は作らない) */}
              <div data-stage-root className="contents">
                {failed && (
                  <p role="status" className="px-4 py-2 text-xs text-ink-2">
                    名前の表を読めませんでした。英字の名前で出しています。
                  </p>
                )}
                <App />
              </div>
            </BrowserRouter>
          </StageContext.Provider>
        </ApiContext.Provider>
      </QueryClientProvider>
    </ThemeProvider>
  )
}
