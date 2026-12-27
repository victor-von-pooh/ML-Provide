import clsx from 'clsx'
import { Bot, FileBarChart, Lightbulb, Menu, Moon, Package, SearchX, Sun, X } from 'lucide-react'
import { useEffect, useId, useRef, useState, type FocusEvent, type KeyboardEvent } from 'react'
import { Link, NavLink, Route, Routes, useLocation } from 'react-router'

import { EmptyState, PageHeader } from './components/common'

import { BundlePage } from './features/bundles/BundlePage'
import { BundlesPage } from './features/bundles/BundlesPage'
import { ChainPage } from './features/chains/ChainPage'
import { PoliciesPage } from './features/policies/PoliciesPage'
import { PolicyPage } from './features/policies/PolicyPage'
import { PolicyResultPage } from './features/policies/PolicyResults'
import { ComparePage } from './features/results/ComparePage'
import { ResultPage } from './features/results/ResultPage'
import { ResultsPage } from './features/results/ResultsPage'
import { SideBySidePage } from './features/sideBySide/SideBySidePage'
import { useStage } from './lib/stage'
import { useTheme } from './lib/themeContext'

/**
 * 段階の中の移動先 (左の欄と狭い画面のメニューで同じ)
 *
 * @param onNavigate - 押したときに呼ぶ (メニューを閉じるため)
 */
function NavItem({
  to,
  icon: Icon,
  label,
  onNavigate,
}: {
  to: string
  icon: typeof Package
  label: string
  onNavigate?: () => void
}) {
  return (
    <NavLink
      to={to}
      end={to === '/'}
      onClick={onNavigate}
      className={({ isActive }) =>
        clsx(
          'flex items-center gap-2 rounded-lg px-3 py-2 text-sm',
          isActive
            ? 'bg-accent-soft font-medium text-accent-text'
            : 'text-ink-2 hover:bg-surface-2',
        )
      }
    >
      <Icon size={16} aria-hidden />
      {label}
    </NavLink>
  )
}

/** 段階の中の移動の項目 */
function NavItems({ onNavigate }: { onNavigate?: () => void }) {
  return (
    <>
      <NavItem to="/" icon={Package} label="推論パッケージ" onNavigate={onNavigate} />
      <NavItem to="/results" icon={FileBarChart} label="結果" onNavigate={onNavigate} />
      <NavItem to="/policies" icon={Bot} label="方策パッケージ" onNavigate={onNavigate} />
    </>
  )
}

/** ライトモードとダークモードの切り替え (単独の起動だけ) */
function ThemeToggle() {
  const { theme, toggle } = useTheme()
  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={theme === 'dark' ? 'ライトモードにする' : 'ダークモードにする'}
      className="rounded p-1 text-ink-3 hover:bg-surface-2"
    >
      {theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
    </button>
  )
}

/** アプリの名前 (単独の起動だけ) */
function AppName() {
  return (
    <span className="flex items-center gap-2 text-base font-semibold">
      <Lightbulb size={20} className="text-accent" aria-hidden />
      ML-Provide
    </span>
  )
}

/** メニューを閉じた後にフォーカスを移す先 (null は移さない) */
type CloseFocus = 'main' | 'button' | null

/**
 * 狭い画面の移動のメニュー (左の欄の代わり. ML-Studio に載せたときも出す)
 *
 * 学習・評価の段階 (ML-Dashboard) の移動のメニューと同じ動きにする. 開くとメニューの
 * 最初の項目へフォーカスを移す. 閉じ方でフォーカスの行き先を決める. 項目を選ぶか
 * パスが替わったら本文へ, Esc かボタンで閉じたらボタンへ, 外を押すかフォーカスが
 * 外へ出たら移さない
 */
function NavMenu() {
  const [open, setOpen] = useState(false)
  const { pathname } = useLocation()
  const panelId = useId()
  const root = useRef<HTMLDivElement>(null)
  const button = useRef<HTMLButtonElement>(null)
  const panel = useRef<HTMLElement>(null)
  // 閉じた後にフォーカスを移す先 (閉じるときに決め, 閉じた後に読む)
  const closeFocus = useRef<CloseFocus>('main')

  const close = (focus: CloseFocus) => {
    closeFocus.current = focus
    setOpen(false)
  }

  // パスが替わったら閉じる (戻る・進む, 左の欄での移動, ML-Studio の段階の移動も同じ).
  // 閉じた後のフォーカスは既定の本文へ
  const [shownPath, setShownPath] = useState(pathname)
  if (shownPath !== pathname) {
    setShownPath(pathname)
    setOpen(false)
  }

  // 開いたら最初の項目へ, 閉じたらフォーカスを決めた先へ移す. 本文へ移すのは, 中にあった
  // フォーカスが消えた (body に落ちた) ときだけにし, 外の要素へ移ったフォーカスは奪わない
  const opened = useRef(false)
  useEffect(() => {
    if (open) {
      opened.current = true
      panel.current?.querySelector<HTMLElement>('a')?.focus()
      return
    }
    if (!opened.current) return
    opened.current = false
    const focus = closeFocus.current
    closeFocus.current = 'main'
    const lost = document.activeElement === null || document.activeElement === document.body
    if (focus === 'button') button.current?.focus()
    else if (focus === 'main' && lost) document.getElementById('main')?.focus()
  }, [open])

  // メニューの外を押したら閉じる
  useEffect(() => {
    if (!open) return
    const onPointerDown = (event: PointerEvent) => {
      if (root.current?.contains(event.target as Node)) return
      closeFocus.current = null
      setOpen(false)
    }
    document.addEventListener('pointerdown', onPointerDown)
    return () => document.removeEventListener('pointerdown', onPointerDown)
  }, [open])

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.key !== 'Escape' || !open) return
    event.stopPropagation()
    close('button')
  }
  const onBlur = (event: FocusEvent) => {
    if (!open || root.current?.contains(event.relatedTarget as Node | null)) return
    close(null)
  }
  const Icon = open ? X : Menu

  return (
    <div ref={root} onKeyDown={onKeyDown} onBlur={onBlur}>
      <button
        ref={button}
        type="button"
        // 押してもフォーカスを動かさない (中の項目のフォーカスが外れて閉じ, click で
        // また開くのを防ぐ. ボタンを押してもフォーカスが移らないブラウザとそろえる)
        onPointerDown={(event) => event.preventDefault()}
        onClick={() => (open ? close('button') : setOpen(true))}
        aria-expanded={open}
        aria-controls={open ? panelId : undefined}
        aria-label={open ? '移動のメニューを閉じる' : '移動のメニューを開く'}
        className="rounded-lg p-2 text-ink-2 hover:bg-surface-2"
      >
        <Icon size={16} aria-hidden />
      </button>
      {open && (
        <nav
          ref={panel}
          id={panelId}
          aria-label="移動"
          // 中の文字を押してもフォーカスが外へ出たとみなして閉じないように, 中で受け止める
          tabIndex={-1}
          className="absolute inset-x-0 top-full z-30 flex flex-col gap-1 border-b border-line bg-surface p-3 shadow-lg outline-none"
        >
          {/* 今の画面の項目を選んでもパスは替わらないので, 選んだら閉じて本文へ */}
          <NavItems onNavigate={() => close('main')} />
        </nav>
      )}
    </div>
  )
}

/** 段階の中の知らないパス (段階の頭の画面へのリンクを出す) */
function NotFound() {
  return (
    <>
      <PageHeader title="推論" />
      <EmptyState icon={SearchX} title="ページが見つかりません">
        <Link to="/" className="text-accent-text hover:underline">
          推論パッケージの一覧へ戻る
        </Link>
      </EmptyState>
    </>
  )
}

export function App() {
  // ML-Studio に載せたときは, アプリの名前とライトモードとダークモードの切り替えを ML-Studio の上部のバーが持つ
  const { embedded } = useStage()
  return (
    <div className="flex h-full">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50 focus:rounded focus:bg-surface focus:px-3 focus:py-2"
      >
        本文へ移る
      </a>
      {/* md より狭い画面では左の欄を隠し, 上部のバーの移動のメニューを出す */}
      <nav
        aria-label="移動"
        className="hidden w-56 shrink-0 flex-col gap-1 border-r border-line bg-surface p-3 md:flex"
      >
        {!embedded && (
          <div className="mb-3 flex items-center justify-between px-2">
            <AppName />
            <ThemeToggle />
          </div>
        )}
        <NavItems />
      </nav>
      <div className="flex min-w-0 flex-1 flex-col">
        {/* ML-Studio に載せたときはメニューのボタンだけにし, 上下の余白も詰める */}
        <header
          className={clsx(
            'relative flex items-center gap-2 border-b border-line bg-surface md:hidden',
            embedded ? 'px-2 py-1' : 'px-2 py-2',
          )}
        >
          <NavMenu />
          {!embedded && (
            <>
              <AppName />
              <div className="ml-auto">
                <ThemeToggle />
              </div>
            </>
          )}
        </header>
        <main
          id="main"
          tabIndex={-1}
          className="min-h-0 flex-1 overflow-auto px-4 py-6 outline-none md:px-8"
        >
          <Routes>
            <Route path="/" element={<BundlesPage />} />
            <Route path="/bundles/:id" element={<BundlePage />} />
            <Route path="/chains/:id" element={<ChainPage />} />
            <Route path="/results" element={<ResultsPage />} />
            <Route path="/results/compare" element={<ComparePage />} />
            <Route path="/results/:id" element={<ResultPage />} />
            <Route path="/side-by-side/:id" element={<SideBySidePage />} />
            <Route path="/policies" element={<PoliciesPage />} />
            <Route path="/policies/:id" element={<PolicyPage />} />
            <Route path="/policy-results/:id" element={<PolicyResultPage />} />
            <Route path="*" element={<NotFound />} />
          </Routes>
        </main>
      </div>
    </div>
  )
}
