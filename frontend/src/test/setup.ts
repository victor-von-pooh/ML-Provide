import '@testing-library/jest-dom/vitest'
import { configure } from '@testing-library/react'

// findBy と waitFor の既定の待ちを 1 秒から 3 秒にする. ファイルで最初に動くテストは画面を初めて描く
// 時間も負い, CI の遅い機械では 1 秒を超えることがある (ML-CreateArchitecture の #281). この
// リポジトリでは同じ幅に入るテストが多いので, テストごとではなくここでまとめて延ばす. テストの
// 上限の 5 秒より短くし, 見つからないときは何を探したかの文で落ちるようにする
configure({ asyncUtilTimeout: 3000 })

// 下書きなどブラウザの保存場所に残したものを, 次のテストに持ち越さない
beforeEach(() => {
  window.localStorage.clear()
})
