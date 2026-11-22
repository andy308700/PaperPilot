export type Paper = {id: string; title: string; filename: string; year: number | null; tags: string[]; status: string; error: string | null; page_count: number}
export type Evidence = {id: string; paper_id: string; title: string; chunk_id: string; excerpt: string; page: number | null}
export type Result = {markdown: string; evidence: Evidence[]; report_id: string; warnings: string[]; metadata: {model: string; tool_calls: number; usage: {total_tokens: number}; elapsed_seconds: number}}
export type Task = {id: string; kind: string; status: string; request: {paper_ids?: string[]; question?: string}; progress: string; error: string | null; result: Result | Record<string, never>; trace: {node: string; seconds?: number; calls?: number}[]}
export type Message = {id: string; role: string; content: string; paper_ids: string[]; result?: Result}
export type Report = {id: string; task_id: string; title: string; created_at: string}

function requestError(body: unknown, status: number): string {
  const detail = body && typeof body === 'object' && 'detail' in body ? body.detail : undefined
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) {
    const messages = detail.flatMap(item => item && typeof item.msg === 'string' ? [item.msg.replace(/^Value error,\s*/, '')] : [])
    if (messages.length) return [...new Set(messages)].join('；')
  }
  return `请求失败 (${status})`
}

export async function api<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch('/api' + url, init)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(requestError(body, response.status))
  }
  return response.json()
}
export const post = (body?: unknown): RequestInit => ({method: 'POST', headers: {'Content-Type': 'application/json'}, body: body === undefined ? undefined : JSON.stringify(body)})

export async function streamChat(id: string, body: unknown, onEvent: (event: string, data: any) => void) {
  const response = await fetch(`/api/conversations/${id}/messages`, post(body))
  if (!response.ok) {
    const error = await response.json().catch(() => ({}))
    throw new Error(requestError(error, response.status))
  }
  if (!response.body) throw new Error('浏览器不支持流式响应')
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let pending = ''
  let terminal = false
  try {
    while (true) {
      const {done, value} = await reader.read()
      if (done) break
      pending += decoder.decode(value, {stream: true})
      let boundary: number
      while ((boundary = pending.indexOf('\n\n')) !== -1) {
        const block = pending.slice(0, boundary)
        pending = pending.slice(boundary + 2)
        const event = block.split('\n').find(x => x.startsWith('event: '))?.slice(7)
        const data = block.split('\n').find(x => x.startsWith('data: '))?.slice(6)
        if (event && data) {
          if (event === 'result' || event === 'error') terminal = true
          onEvent(event, JSON.parse(data))
        }
      }
    }
    if (!terminal) throw new Error('连接中断，后台任务仍会保存；可在任务记录中查看结果')
  } finally {
    reader.releaseLock()
  }
}
