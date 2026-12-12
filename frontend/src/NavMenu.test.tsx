import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { StageApp } from './StageApp'

/** 一覧は空で, 他は 404 を返す fetch (移動のメニューの動きだけを見る) */
function stubApi(apiBase: string) {
  vi.stubGlobal('fetch', async (input: RequestInfo | URL) => {
    const url = String(input)
    if (!url.startsWith(`${apiBase}/`)) return new Response(null, { status: 404 })
    const path = url.slice(apiBase.length).split('?')[0]
    if (path === '/info') return new Promise<Response>(() => {})
    if (['/bundles', '/results', '/policies', '/chains', '/policy-results'].includes(path ?? ''))
      return Response.json([])
    return new Response(null, { status: 404 })
  })
}

function renderStage({
  basename,
  apiBase,
  embedded,
}: {
  basename: string
  apiBase: string
  embedded: boolean
}) {
  return render(
    <StageApp
      basename={basename}
      apiBase={apiBase}
      project={null}
      onProjectChange={() => {}}
      onProjectsChange={() => {}}
      embedded={embedded}
    />,
  )
}

/** 左の欄の navigation (メニューを閉じている間は 1 つだけ) */
const sideNav = () => screen.getAllByRole('navigation', { name: '移動' })[0]!
const openButton = () => screen.getByRole('button', { name: '移動のメニューを開く' })

beforeEach(() => {
  window.history.replaceState(null, '', '/infer')
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('狭い画面の移動のメニュー', () => {
  it('md より狭い幅では左の欄を畳み, 上部のバーにメニューのボタンを出す', () => {
    stubApi('/api/infer')
    renderStage({ basename: '/infer', apiBase: '/api/infer', embedded: true })
    // jsdom は CSS の幅の切り替えを当てないので, 幅で出し分けるクラスを見る
    expect(sideNav()).toHaveClass('hidden', 'md:flex')
    const bar = openButton().closest('header')!
    expect(bar).toHaveClass('md:hidden')
    // ML-Studio の下では, バーにアプリの名前とライトモードとダークモードの切り替えを出さない
    expect(within(bar).queryByText('ML-Provide')).toBeNull()
    expect(within(bar).getAllByRole('button')).toHaveLength(1)
  })

  it('単独の起動では, バーにアプリの名前とライトモードとダークモードの切り替えも出す', () => {
    window.history.replaceState(null, '', '/')
    stubApi('/api')
    renderStage({ basename: '', apiBase: '/api', embedded: false })
    const bar = openButton().closest('header')!
    expect(within(bar).getByText('ML-Provide')).toBeInTheDocument()
    expect(within(bar).getByRole('button', { name: /モードにする$/ })).toBeInTheDocument()
  })

  it.each([
    {
      label: 'ML-Studio の下',
      path: '/infer',
      base: '/infer',
      apiBase: '/api/infer',
      embedded: true,
    },
    { label: '単独', path: '/', base: '', apiBase: '/api', embedded: false },
  ])(
    '$label でもメニューを開いて結果と方策パッケージへ移れる',
    async ({ path, base, apiBase, embedded }) => {
      window.history.replaceState(null, '', path)
      stubApi(apiBase)
      renderStage({ basename: base, apiBase, embedded })
      const button = openButton()
      expect(button).toHaveAttribute('aria-expanded', 'false')
      fireEvent.click(button)
      expect(button).toHaveAttribute('aria-expanded', 'true')
      expect(button).toHaveAccessibleName('移動のメニューを閉じる')

      // 開いたメニューは名前付きの navigation で, 今の画面に aria-current を付ける
      const menu = document.getElementById(button.getAttribute('aria-controls')!)!
      expect(menu).toHaveAttribute('aria-label', '移動')
      const bundles = within(menu).getByRole('link', { name: '推論パッケージ' })
      expect(bundles).toHaveAttribute('aria-current', 'page')
      // 開くと最初の項目へフォーカスが移る
      expect(bundles).toHaveFocus()

      fireEvent.click(within(menu).getByRole('link', { name: '結果' }))
      await waitFor(() => expect(window.location.pathname).toBe(`${base}/results`))
      // 項目を選ぶと閉じて, フォーカスは本文へ移る
      expect(openButton()).toHaveAttribute('aria-expanded', 'false')
      expect(document.getElementById(menu.id)).toBeNull()
      await waitFor(() => expect(screen.getByRole('main')).toHaveFocus())

      fireEvent.click(openButton())
      const again = document.getElementById(
        screen
          .getByRole('button', { name: '移動のメニューを閉じる' })
          .getAttribute('aria-controls')!,
      )!
      expect(within(again).getByRole('link', { name: '結果' })).toHaveAttribute(
        'aria-current',
        'page',
      )
      fireEvent.click(within(again).getByRole('link', { name: '方策パッケージ' }))
      await waitFor(() => expect(window.location.pathname).toBe(`${base}/policies`))
    },
  )

  it('今の画面の項目を選んでも閉じて, 本文へフォーカスを移す', async () => {
    stubApi('/api/infer')
    renderStage({ basename: '/infer', apiBase: '/api/infer', embedded: true })
    fireEvent.click(openButton())
    const button = screen.getByRole('button', { name: '移動のメニューを閉じる' })
    const menu = document.getElementById(button.getAttribute('aria-controls')!)!
    const current = within(menu).getByRole('link', { name: '推論パッケージ' })
    fireEvent.click(current)
    expect(button).toHaveAttribute('aria-expanded', 'false')
    await waitFor(() => expect(screen.getByRole('main')).toHaveFocus())
  })

  it('パスが替わったら閉じる (左の欄での移動, 戻る)', async () => {
    stubApi('/api/infer')
    renderStage({ basename: '/infer', apiBase: '/api/infer', embedded: true })
    fireEvent.click(openButton())
    const button = screen.getByRole('button', { name: '移動のメニューを閉じる' })
    // 幅が md をまたいだ後の左の欄での移動
    fireEvent.click(within(sideNav()).getByRole('link', { name: '結果' }))
    await waitFor(() => expect(window.location.pathname).toBe('/infer/results'))
    expect(button).toHaveAttribute('aria-expanded', 'false')

    // 戻る
    fireEvent.click(button)
    expect(button).toHaveAttribute('aria-expanded', 'true')
    act(() => window.history.back())
    await waitFor(() => expect(window.location.pathname).toBe('/infer'))
    await waitFor(() => expect(button).toHaveAttribute('aria-expanded', 'false'))
  })

  it('ボタンを押してもフォーカスを動かさず, 項目にフォーカスがあるまま押すと閉じる', async () => {
    stubApi('/api/infer')
    renderStage({ basename: '/infer', apiBase: '/api/infer', embedded: true })
    const button = openButton()
    // pointerdown の既定の動き (フォーカスの移動) を止める
    expect(fireEvent.pointerDown(button)).toBe(false)
    fireEvent.click(button)
    expect(button).toHaveAttribute('aria-expanded', 'true')
    const menu = document.getElementById(button.getAttribute('aria-controls')!)!
    within(menu).getByRole('link', { name: '結果' }).focus()
    fireEvent.pointerDown(button)
    fireEvent.click(button)
    expect(button).toHaveAttribute('aria-expanded', 'false')
    await waitFor(() => expect(button).toHaveFocus())
  })

  it('Esc で閉じてボタンに戻り, 外を押しても閉じる', () => {
    stubApi('/api/infer')
    renderStage({ basename: '/infer', apiBase: '/api/infer', embedded: true })
    fireEvent.click(openButton())
    const button = screen.getByRole('button', { name: '移動のメニューを閉じる' })
    const menu = document.getElementById(button.getAttribute('aria-controls')!)!
    const link = within(menu).getByRole('link', { name: '結果' })
    link.focus()
    fireEvent.keyDown(link, { key: 'Escape' })
    expect(button).toHaveAttribute('aria-expanded', 'false')
    expect(button).toHaveFocus()

    fireEvent.click(button)
    expect(button).toHaveAttribute('aria-expanded', 'true')
    fireEvent.pointerDown(screen.getByRole('main'))
    expect(button).toHaveAttribute('aria-expanded', 'false')
  })
})
