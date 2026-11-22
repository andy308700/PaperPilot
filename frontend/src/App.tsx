import {useCallback, useEffect, useRef, useState} from 'react'
import {Document, Page, pdfjs} from 'react-pdf'
import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import {ArrowUp, BookOpen, ChevronLeft, ChevronRight, Download, FileText, FlaskConical, Layers, LoaderCircle, Plus, ScanText, Sparkles, X} from 'lucide-react'
import {api, post, streamChat, type Evidence, type Message, type Paper, type Report, type Result, type Task} from './api'

pdfjs.GlobalWorkerOptions.workerSrc = new URL('pdfjs-dist/build/pdf.worker.min.mjs', import.meta.url).toString()
const STATUS: Record<string, string> = {uploaded: '等待解析', parsing: '解析中', ready: '已就绪', failed: '失败', queued: '排队中', waiting: '解析中', running: '执行中', completed: '已完成'}
const KINDS: Record<string, string> = {read: '论文精读', compare: '跨论文对比', reproduce: '复现清单', ideas: '研究启发', chat: '精读问答', ingest: '论文解析'}
const TOPICS = ['研究问题', '核心贡献', '方法', '实验', '局限性']

function ResultView({result, onSource}: {result: Result; onSource: (e: Evidence) => void}) {
  return <div className="result">
    <div className="markdown"><Markdown remarkPlugins={[remarkGfm]}>{result.markdown}</Markdown></div>
    {!!result.evidence.length && <div className="source-list"><span className="eyebrow">引用原文 · {result.evidence.length}</span>{result.evidence.map(e => <button className="source-chip" key={e.id} onClick={() => onSource(e)}><ScanText size={13}/>{e.id} · {e.title.slice(0, 28)}{e.page ? ` · p.${e.page}` : ''}</button>)}</div>}
    <div className="result-footer"><span>{result.metadata.model || '模型'} · {result.metadata.tool_calls} 次工具调用 · {result.metadata.elapsed_seconds}s</span><a className="text-link" href={`/api/reports/${result.report_id}/export`} download><Download size={14}/>导出报告</a></div>
  </div>
}

export default function App() {
  const [papers, setPapers] = useState<Paper[]>([])
  const [selected, setSelected] = useState<string[]>([])
  const [active, setActive] = useState<string>('')
  const [tab, setTab] = useState<'read'|'tasks'|'reports'>('read')
  const [conversation, setConversation] = useState(localStorage.getItem('paperpilot-conversation') || '')
  const [messages, setMessages] = useState<Message[]>([])
  const [question, setQuestion] = useState('')
  const [busy, setBusy] = useState(false)
  const [uploading, setUploading] = useState(false)
  const [progress, setProgress] = useState('')
  const [error, setError] = useState('')
  const [tasks, setTasks] = useState<Task[]>([])
  const [reports, setReports] = useState<Report[]>([])
  const [openedTask, setOpenedTask] = useState<Task | null>(null)
  const [source, setSource] = useState<Evidence | null>(null)
  const [page, setPage] = useState(1)
  const [pdfError, setPdfError] = useState('')
  const [search, setSearch] = useState('')
  const [health, setHealth] = useState<{ragflow_configured: boolean; llm_configured: boolean} | null>(null)
  const fileInput = useRef<HTMLInputElement>(null)
  const chatBottom = useRef<HTMLDivElement>(null)
  const pdfCanvas = useRef<HTMLDivElement>(null)
  const [pdfWidth, setPdfWidth] = useState(580)
  const activePaper = papers.find(p => p.id === active)

  const refresh = useCallback(async () => {
    try {
      const [p, t, r, h] = await Promise.all([api<Paper[]>('/papers'), api<Task[]>('/research-tasks'), api<Report[]>('/reports'), api<any>('/health')])
      setPapers(p); setTasks(t); setReports(r); setHealth(h)
      setOpenedTask(old => old ? t.find(x => x.id === old.id) || old : null)
    } catch (e) {setError((e as Error).message)}
  }, [])
  useEffect(() => {void refresh(); const timer = setInterval(() => void refresh(), 3000); return () => clearInterval(timer)}, [refresh])
  useEffect(() => {setPage(source?.paper_id === active && source.page ? source.page : 1); setPdfError('')}, [active])
  useEffect(() => {
    const element = pdfCanvas.current
    if (!element) return
    const observer = new ResizeObserver(entries => setPdfWidth(Math.max(240, entries[0].contentRect.width)))
    observer.observe(element)
    return () => observer.disconnect()
  }, [active, tab])
  useEffect(() => {const saved = localStorage.getItem('paperpilot-conversation'); if (saved) api<Message[]>(`/conversations/${saved}/messages`).then(setMessages).catch(() => {localStorage.removeItem('paperpilot-conversation'); setConversation('')})}, [])
  useEffect(() => {const panel = chatBottom.current?.parentElement; if (panel) panel.scrollTo({top: panel.scrollHeight, behavior: 'smooth'})}, [messages, progress])

  const showSource = (e: Evidence) => {setSource(e); setActive(e.paper_id); setTab('read'); setPage(e.page || 1)}
  async function upload(files: FileList | null) {
    if (!files?.length) return
    setUploading(true); setError('')
    try {
      for (const file of Array.from(files)) {
        const data = new FormData(); data.append('file', file)
        const tags = window.prompt(`为 ${file.name} 添加主题标签（逗号分隔，可留空）`, '')
        if (tags === null) continue
        data.append('tags', tags)
        const response = await api<{paper: Paper; duplicate: boolean}>('/papers', {method: 'POST', body: data})
        setActive(response.paper.id)
        setSelected(old => old.includes(response.paper.id) ? old : [response.paper.id])
        if (response.duplicate) setProgress('该论文已存在，已打开原记录')
      }
      await refresh()
    } catch (e) {setError((e as Error).message)}
    finally {setUploading(false); if(fileInput.current) fileInput.current.value = ''}
  }
  async function ask(value = question) {
    const scope = selected.length ? selected : active ? [active] : []
    if (!value.trim() || busy || !scope.length) return
    setBusy(true); setError(''); setQuestion(''); setProgress('创建任务…')
    try {
      let id = conversation
      if (!id) {const created = await api<{id: string}>('/conversations', post()); id = created.id; setConversation(id); localStorage.setItem('paperpilot-conversation', id)}
      await streamChat(id, {question: value.trim(), paper_ids: scope}, (event, data) => {
        if (event === 'accepted') {setMessages(old => [...old, {id: data.task_id, role: 'user', content: value, paper_ids: scope}]); setProgress('等待后台执行…')}
        if (event === 'progress') setProgress(`${STATUS[data.status] || data.status} · ${data.progress}`)
        if (event === 'result') setMessages(old => [...old, {id: crypto.randomUUID(), role: 'assistant', content: data.markdown, paper_ids: scope, result: data}])
        if (event === 'error') throw new Error(data.detail)
      })
      await refresh()
    } catch (e) {setError((e as Error).message)}
    finally {setBusy(false); setProgress('')}
  }
  async function research(kind: string) {
    const scope = selected.length ? selected : active ? [active] : []
    setError('')
    if (kind === 'compare' && (scope.length < 2 || scope.length > 5)) {
      setError('跨论文对比需要选择 2～5 篇论文。请勾选左侧论文名前的复选框；点击标题只会打开论文。')
      return
    }
    if (kind !== 'compare' && scope.length !== 1) {
      setError('此任务需要选择一篇论文，请取消左侧多余的勾选。')
      return
    }
    if (scope.some(id => papers.find(p => p.id === id)?.status !== 'ready')) {
      setError('请等待所有选定论文解析完成，状态显示“已就绪”后再创建任务。')
      return
    }
    try {
      const task = await api<Task>('/research-tasks', post({kind, paper_ids: scope, question}))
      setOpenedTask(task); setTab('tasks'); await refresh()
    } catch (e) {setError((e as Error).message)}
  }
  async function retry(url: string) {try {await api(url, post()); await refresh()} catch(e) {setError((e as Error).message)}}
  async function openReport(taskId: string) {try {setOpenedTask(await api<Task>(`/research-tasks/${taskId}`)); setTab('tasks')} catch(e) {setError((e as Error).message)}}
  const configured = health?.ragflow_configured && health?.llm_configured

  return <div className="app-shell">
    <aside className="sidebar">
      <a className="brand" href="/" aria-label="PaperPilot 首页"><span className="brand-icon"><Layers size={23}/></span><span>PaperPilot<small>RESEARCH WORKSPACE</small></span></a>
      <div className="workspace-label">个人科研空间 <span>LOCAL</span></div>
      <nav>{[['read', BookOpen, '论文阅读'], ['tasks', FlaskConical, '科研任务'], ['reports', FileText, '阅读报告']].map(([key, Icon, label]) => {
        const I = Icon as typeof BookOpen
        return <button key={key as string} className={tab === key ? 'nav-item current' : 'nav-item'} onClick={() => setTab(key as typeof tab)}><I size={17}/>{label as string}{key === 'reports' && <span className="count">{reports.length}</span>}</button>
      })}</nav>
      <div className="library-header"><span>论文库</span><span>{papers.length}</span></div>
      <input className="search" aria-label="搜索论文或标签" placeholder="搜索标题、主题标签…" value={search} onChange={e => setSearch(e.target.value)}/>
      <div className="paper-list">{papers.filter(p => (p.title + p.tags.join(' ')).toLowerCase().includes(search.toLowerCase())).map(p => <div key={p.id} className={`paper-card ${active === p.id ? 'active' : ''}`}>
        <input aria-label={`选择 ${p.title}`} type="checkbox" checked={selected.includes(p.id)} onChange={e => {
          if (e.target.checked && selected.length >= 5) {setError('最多选择 5 篇论文'); return}
          setSelected(old => e.target.checked ? [...old, p.id] : old.filter(x => x !== p.id))
        }}/>
        <button className="paper-open" onClick={() => {setActive(p.id); setTab('read')}}><strong>{p.title}</strong><span className={`status ${p.status}`}>{STATUS[p.status]} · {p.page_count} 页</span>{!!p.tags.length && <small>{p.tags.join(' / ')}</small>}</button>
        {p.status === 'failed' && <button title={p.error || '解析失败'} className="retry" onClick={() => void retry(`/papers/${p.id}/retry`)}>重试</button>}
      </div>)}{!papers.length && <p className="library-empty">你的下一次发现，<br/>从一篇论文开始。</p>}</div>
      <input ref={fileInput} type="file" accept="application/pdf,.pdf" multiple hidden onChange={e => void upload(e.target.files)}/>
      <button className="upload-button" disabled={uploading} onClick={() => fileInput.current?.click()}>{uploading ? <LoaderCircle className="spin" size={17}/> : <Plus size={18}/>}导入论文 PDF</button>
      <div className="sidebar-foot"><span className={`dot ${configured ? 'green' : ''}`}/>{configured ? '服务已配置' : '等待服务配置'}<span>v0.1</span></div>
    </aside>

    <main className="main">
      <header className="topbar"><div className="breadcrumb">工作台 <span>/</span> {tab === 'read' ? '论文阅读' : tab === 'tasks' ? '科研任务' : '阅读报告'}</div><span className="topbar-note">让每一个结论，都有原文可循。</span></header>
      {error && <div className="alert" role="alert">{error}<button aria-label="关闭错误" onClick={() => setError('')}><X size={16}/></button></div>}
      {health && !configured && <div className="config-note">请在服务端 .env 配置 RAGFlow 知识库和模型服务，并启动 worker。<a href="/docs" target="_blank" rel="noreferrer">接口文档 ↗</a></div>}

      {tab === 'read' && <>
        <section className="page-heading"><div><span className="eyebrow">READ. QUESTION. DISCOVER.</span><h1>{activePaper ? '深入一篇论文，连接更多想法。' : '为下一次研究，找到依据。'}</h1><p>精读原文、追问细节，让分散的论文成为有据可查的研究线索。</p></div><div className="selection-badge"><Layers size={16}/>{selected.length} 篇已选择</div></section>
        <div className="workspace">
          <section className="pdf-panel"><div className="panel-heading"><span><FileText size={16}/>{activePaper?.title || '原文阅读'}</span>{activePaper && <a href={`/api/papers/${active}/pdf`} target="_blank" rel="noreferrer">打开 PDF ↗</a>}</div>
            {activePaper ? <>
              <div className="pdf-toolbar"><span>{STATUS[activePaper.status]}{activePaper.error ? ` · ${activePaper.error}` : ''}</span><div><button aria-label="上一页" disabled={page <= 1} onClick={() => setPage(p => p - 1)}><ChevronLeft size={16}/></button><span>{page} / {activePaper.page_count}</span><button aria-label="下一页" disabled={page >= activePaper.page_count} onClick={() => setPage(p => p + 1)}><ChevronRight size={16}/></button></div></div>
              <div className="pdf-canvas" ref={pdfCanvas}><Document file={`/api/papers/${active}/pdf`} loading={<p>正在打开原文…</p>} onLoadError={() => setPdfError('PDF 预览失败，可使用上方链接打开原文件。')} error={<p>{pdfError || 'PDF 无法预览'}</p>}><Page pageNumber={page} width={pdfWidth} renderAnnotationLayer={false}/></Document></div>
            </> : <div className="empty-pdf" onDragOver={e => e.preventDefault()} onDrop={e => {e.preventDefault(); void upload(e.dataTransfer.files)}}><div className="document-art"><FileText size={54} strokeWidth={1}/><span/><span/><span/></div><h2>把论文放进你的工作台</h2><p>拖入 PDF，或从左侧导入论文。<br/>解析后即可开始精读和科研问答。</p><button className="outline-button" onClick={() => fileInput.current?.click()}><Plus size={15}/>选择 PDF</button><small>单文件最多 30 MB · 优先支持文字型 PDF</small></div>}
          </section>
          <section className="chat-panel"><div className="panel-heading"><span><Sparkles size={17}/>精读助手</span><button className="text-link" disabled={busy} onClick={() => {setConversation(''); setMessages([]); localStorage.removeItem('paperpilot-conversation')}}>新会话</button></div>
            <div className="chat-scroll">{!messages.length && <div className="chat-welcome"><div className="assistant-mark"><Sparkles size={24}/></div><h2>从理解开始，向发现前进。</h2><p>选择论文，提出你的问题。回答将附上可查看的原文片段；证据不足时，会明确告诉你。</p><div className="topic-grid">{TOPICS.map(t => <button key={t} disabled={!active || busy} onClick={() => void ask(`请解释这篇论文的${t}，并给出原文依据。`)}>{t}<span>↗</span></button>)}</div></div>}
              {messages.map(m => <article key={m.id} className={`message ${m.role}`}><div className="message-label">{m.role === 'user' ? '你' : 'PAPERPILOT'}<span>{m.paper_ids.length} 篇论文</span></div>{m.role === 'assistant' && m.result?.markdown ? <ResultView result={m.result} onSource={showSource}/> : <p>{m.content}</p>}</article>)}
              {busy && <div className="working"><LoaderCircle size={15} className="spin"/>{progress}</div>}<div ref={chatBottom}/>
            </div>
            <div className="composer"><textarea aria-label="论文问题" placeholder="询问研究方法、实验结果，或追问一个细节…" value={question} onChange={e => setQuestion(e.target.value)} onKeyDown={e => {if(e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {e.preventDefault(); void ask()}}}/><div className="composer-bottom"><span>范围：{selected.length || (active ? 1 : 0)} 篇 · 带证据回答</span><button aria-label="发送问题" disabled={busy || !question.trim() || !(selected.length || active)} onClick={() => void ask()}><ArrowUp size={19}/></button></div></div>
            <p className="chat-caption">复杂图表与公式请结合原文核验 · Enter 发送，Shift + Enter 换行</p>
          </section>
        </div>
        <section className="research-actions"><div><span className="eyebrow">FROM READING TO RESEARCH</span><h2>让阅读，再往前一步。</h2></div>{[['read', '生成精读报告', '研究问题到局限性，分维度取证'], ['compare', '跨论文对比', '选择 2–5 篇，逐篇整理异同'], ['reproduce', '提取复现清单', '数据、参数、环境与缺失信息'], ['ideas', '探索研究启发', '区分原文依据、推断与假设']].map(([kind, title, desc]) => <button key={kind} disabled={!(selected.length || active)} onClick={() => void research(kind)}><span className="action-icon">{kind === 'compare' ? <Layers size={18}/> : kind === 'read' ? <BookOpen size={18}/> : <FlaskConical size={18}/>}</span><strong>{title}</strong><small>{desc}</small><span className="action-arrow">↗</span></button>)}</section>
      </>}

      {tab === 'tasks' && <section className="records"><span className="eyebrow">RESEARCH IN PROGRESS</span><h1>科研任务</h1><p>查看执行过程、证据和已保存的结果。关闭页面不会取消后台任务。</p><div className="record-layout"><div className="task-list">{tasks.map(t => <button key={t.id} className={`task-card ${openedTask?.id === t.id ? 'chosen' : ''}`} onClick={() => setOpenedTask(t)}><span className={`status ${t.status}`}>{STATUS[t.status]}</span><h3>{KINDS[t.kind] || t.kind}</h3><p>{t.request.question || t.id.slice(0, 12)}</p><small>{t.progress}</small></button>)}{!tasks.length && <div className="empty-record">还没有科研任务。在阅读工作台选择论文后创建。</div>}</div><div className="task-detail">{openedTask ? <><h2>{KINDS[openedTask.kind]}</h2><div className="trace">{openedTask.trace.map((t, i) => <span key={i}>{t.node}{t.seconds !== undefined ? ` · ${t.seconds}s` : ''}</span>)}</div>{openedTask.error && <div className="task-error">{openedTask.error}{!['ingest', 'chat'].includes(openedTask.kind) && <button className="outline-button" onClick={() => void retry(`/research-tasks/${openedTask.id}/retry`)}>重新执行</button>}</div>}{openedTask.status === 'completed' && 'markdown' in openedTask.result ? <ResultView result={openedTask.result as Result} onSource={showSource}/> : <p>{openedTask.kind === 'ingest' && openedTask.status === 'completed' ? '论文已解析，可返回阅读工作台提问。' : STATUS[openedTask.status]}</p>}</> : <div className="empty-record">选择任务，查看执行详情。</div>}</div></div></section>}
      {tab === 'reports' && <section className="records"><span className="eyebrow">YOUR RESEARCH NOTES</span><h1>阅读报告</h1><p>保留原文证据，让每一次阅读都可以回溯。</p><div className="report-grid">{reports.map(r => <article key={r.id} className="report-card"><FileText size={25}/><h2>{KINDS[r.title] || r.title}</h2><small>{new Date(r.created_at).toLocaleString('zh-CN')}</small><div><button className="text-link" onClick={() => void openReport(r.task_id)}>查看详情 ↗</button><a href={`/api/reports/${r.id}/export`} className="text-link" download><Download size={14}/>Markdown</a></div></article>)}{!reports.length && <div className="empty-record">完成一次精读问答或科研任务后，报告会保存在这里。</div>}</div></section>}
    </main>
    {source && <div className="source-overlay" onClick={() => setSource(null)}><aside className="source-drawer" onClick={e => e.stopPropagation()}><div className="panel-heading"><span><ScanText size={17}/>原文证据 [{source.id}]</span><button aria-label="关闭原文证据" onClick={() => setSource(null)}><X size={19}/></button></div><h2>{source.title}</h2><span className="eyebrow">{source.page ? `PDF 第 ${source.page} 页` : '页码未验证 · 展示原文片段'}</span><blockquote>{source.excerpt}</blockquote><small>chunk：{source.chunk_id}</small><p className="subtle">此片段来自本次检索。引用编号有效不代表结论一定正确，请结合上下文核验。</p><button className="outline-button" onClick={() => setSource(null)}>返回阅读原文</button></aside></div>}
  </div>
}
