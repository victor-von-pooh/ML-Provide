import type { Bundle } from '../api/types'

/**
 * 推論パッケージが ML-Studio で選んだ問題の物か (パッケージの一覧の絞りと, パッケージの画面の食い違いの表示が同じ規則を使う)
 *
 * つないだ問題 (`problem_id`) か出どころ (`problem_ids`) が識別子と同じなら選んだ問題の物
 *
 * @param bundle - 一覧の行の推論パッケージ
 * @param project - ML-Studio で選んだ問題の識別子
 */
export function belongsToProject(bundle: Bundle, project: string): boolean {
  return bundle.problem_id === project || (bundle.problem_ids ?? []).includes(project)
}

/**
 * 「表示する物」のチェックの文. 問題は名前で書き, 名前を読めなければ (空, 進捗をまだ読んでいない,
 * 読めなかった) 「選んだ問題」とだけ書く (12 桁の識別子はユーザーには意味が分からないため)
 *
 * @param name - 選んだ問題の名前 (`GET /api/progress` の `problem_name`)
 */
export function showAllLabel(name: string | null | undefined): string {
  return `全ての推論パッケージを出す (出さなければ、${chosenProblem(name)}の推論パッケージだけ)`
}

/**
 * 画面の文で ML-Studio で選んだ問題を指す言葉 (「選んだ問題「<名前>」」. 名前を読めなければ (空, 読む前,
 * 読めなかった) 「選んだ問題」とだけ書く. 12 桁の識別子はユーザーには意味が分からないので書かない)
 *
 * @param name - 選んだ問題の名前
 */
export function chosenProblem(name: string | null | undefined): string {
  const title = name?.trim()
  return title ? `選んだ問題「${title}」` : '選んだ問題'
}
