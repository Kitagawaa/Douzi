export type Page = 'chat' | 'knowledge'

interface PageNavigationProps {
  page: Page
  onNavigate: (page: Page) => void
}

export function PageNavigation({ page, onNavigate }: PageNavigationProps) {
  return (
    <nav className="page-navigation" aria-label="页面切换">
      <button type="button" className={`navigation-item${page === 'chat' ? ' navigation-item--active' : ''}`} aria-current={page === 'chat' ? 'page' : undefined} onClick={() => onNavigate('chat')}>
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M5 13v-2a7 7 0 0 1 14 0v2M5 12H3v6h4v-6H5Zm14 0h2v6h-4v-6h2Zm0 6c0 3-3 4-6 4M10 22h3" />
        </svg>
        <span>客服</span>
      </button>
      <button type="button" className={`navigation-item${page === 'knowledge' ? ' navigation-item--active' : ''}`} aria-current={page === 'knowledge' ? 'page' : undefined} onClick={() => onNavigate('knowledge')}>
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
          <path d="M12 6c-3-2-6-2-9-1v14c3-1 6-1 9 1 3-2 6-2 9-1V5c-3-1-6-1-9 1Zm0 0v14" />
        </svg>
        <span>知识库</span>
      </button>
    </nav>
  )
}
