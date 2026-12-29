/**
 * 受け取ったファイルを, ブラウザーのダウンロードとして保存する
 *
 * @param file - 中身
 * @param name - ファイルの名前
 */
export function saveFile(file: Blob, name: string): void {
  const url = URL.createObjectURL(file)
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  // すぐに消すと, 保存が始まる前に中身が無くなるブラウザーがある
  setTimeout(() => URL.revokeObjectURL(url), 60_000)
}
