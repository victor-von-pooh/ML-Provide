// ML-Studio で選んだ問題への推論パッケージの自動の登録を, 試した問題の記録

/** 自動の登録を試した問題の識別子 (ページを読み込んでいる間は残る) */
const tried = new Set<string>()

/**
 * 問題の自動の登録をまだ試していなければ記録して真を返す. 1 つの問題につき, ページの読み込み
 * ごとに 1 回だけ真になる (登録を外した後や, 一覧を開き直したときに登録し直さないため)
 *
 * @param problem - 問題の識別子
 */
export function firstTry(problem: string): boolean {
  if (tried.has(problem)) return false
  tried.add(problem)
  return true
}

/** 試した問題の記録を消す (テストで使う) */
export function forgetTries(): void {
  tried.clear()
}
