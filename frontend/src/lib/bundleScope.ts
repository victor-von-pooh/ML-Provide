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
