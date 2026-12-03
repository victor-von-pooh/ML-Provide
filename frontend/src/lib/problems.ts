/**
 * 欄にまたがる確認のエラーの並び (components/ui の FieldProblems) の, エラーごとの id
 * (送るボタンの aria-describedby から結び, 押せない理由として読ませるため)
 *
 * @param idBase - 並びの id の頭
 * @param problems - エラーメッセージの並び
 */
export function problemIds(idBase: string, problems: string[]): string[] {
  return problems.map((_problem, index) => `${idBase}-problem-${index}`)
}
