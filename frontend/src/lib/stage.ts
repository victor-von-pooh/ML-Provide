import { createContext, useContext } from 'react'

import names from '../components/stage-names.json' with { type: 'json' }

/** 段階の鍵 (ML-Studio の段階の並びと同じ) */
export type StageKey = 'problem' | 'data' | 'model' | 'train' | 'infer'

/** 段階の名前. 正は ML-Studio の parts/stage-names.json で, components/stage-names.json はそのコピー */
export const STAGE_NAMES: Record<StageKey, string> = names.stages

/** ルートの部品が受け取った, ML-Studio とのやり取り (単独では選びを持たず, 通知はどこにも届かない) */
export interface StageValue {
  /** ML-Studio で選んだ問題の識別子 (null は選んでいない) */
  project: string | null
  /** 部品の中で保存場所の別の問題の設定をつないだときに, その識別子で呼ぶ */
  onProjectChange: (project: string | null) => void
  /** ML-Studio に載せたか (アプリの名前とライトモードとダークモードの切り替えを出さない) */
  embedded: boolean
  /** 問題の設定の段階の API を使えるか (ML-Studio に載せて頭を渡したときだけ真) */
  canReflect?: boolean
  /** 段階をまたいで移ってほしいときに呼ぶ (単独では無い) */
  onStageChange?: (stage: StageKey) => void
  /** 次の段階の行き先 (推論は最後の段階なので使わない. 単独では無い) */
  nextStage?: StageKey | null
  /** 段階の物が変わったときに呼ぶ (単独では何もしない) */
  onProgressChange: () => void
}

export const StageContext = createContext<StageValue>({
  project: null,
  onProjectChange: () => {},
  embedded: false,
  onProgressChange: () => {},
})

/** ルートの部品が受け取った, ML-Studio とのやり取りを使う */
export function useStage(): StageValue {
  return useContext(StageContext)
}

/**
 * キーの押された所が部品の外 (ML-Studio の上部のバーなど) かを返す
 *
 * 部品の範囲はルートの部品が付ける `data-stage-root` の中. どこにも focus が無い (body) ときは
 * 部品の中として扱う
 *
 * @param target - キーの event の target
 */
export function outsideStage(target: EventTarget | null): boolean {
  if (!(target instanceof Element)) return false
  if (target === document.body || target === document.documentElement) return false
  return target.closest('[data-stage-root]') === null
}
