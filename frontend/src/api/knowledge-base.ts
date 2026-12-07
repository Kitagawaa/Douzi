import type { ApprovalResult, CandidateReviewAction, EvalRun, SourceConversation, HistoryQuery, ExtractionResult, CandidateStatus, MiningCandidateList, FileChunks, KnowledgeFile, KnowledgeSearchResult, KnowledgeStatus, UploadResult, VectorStoreAudit, VectorStoreStatus, VectorizeResult } from '../types/knowledge-base'

async function readResponse<T>(response: Response, fallback = '知识库数据加载失败，请稍后重试。'): Promise<T> {
  if (!response.ok) {
    const error = await response.json().catch(() => null) as { detail?: unknown } | null
    throw new Error(typeof error?.detail === 'string' ? error.detail : fallback)
  }
  return response.json() as Promise<T>
}

export async function getKnowledgeStatus(signal?: AbortSignal): Promise<KnowledgeStatus> {
  const response = await fetch('/api/kb/status', { signal })
  return readResponse<KnowledgeStatus>(response, '知识库状态读取失败，请稍后重试。')
}

export async function getEvalRuns(signal?: AbortSignal): Promise<EvalRun[]> {
  return readResponse<EvalRun[]>(await fetch('/api/kb/eval-runs', { signal }), '评估结果读取失败，请刷新重试。')
}

type EvalStatus = 'idle' | 'running' | 'completed' | 'failed'

export async function getEvalStatus(signal: AbortSignal): Promise<EvalStatus> {
  const response = await fetch('/api/kb/eval-runs/status', { signal })
  return (await readResponse<{ status: EvalStatus }>(response, '评估状态读取失败。')).status
}

export async function startEvalRun(): Promise<void> {
  const response = await fetch('/api/kb/eval-runs', { method: 'POST' })
  // 另一个页面已启动时，当前页面也可以直接查看进度。
  if (response.status !== 409) await readResponse(response, '评估启动失败，请重试。')
}

export async function getVectorStoreStatus(signal?: AbortSignal): Promise<VectorStoreStatus> {
  const response = await fetch('/api/kb/vector-status', { signal })
  return readResponse<VectorStoreStatus>(response, '向量库状态读取失败，请稍后重试。')
}

export async function auditVectorStore(signal?: AbortSignal): Promise<VectorStoreAudit> {
  const response = await fetch('/api/kb/vector-audit', { signal })
  return readResponse<VectorStoreAudit>(response, '向量库核对失败，请稍后重试。')
}

export async function vectorizeKnowledge(): Promise<VectorizeResult> {
  const response = await fetch('/api/kb/vectorize', { method: 'POST' })
  return readResponse<VectorizeResult>(response, '无法确认向量化结果，请刷新状态；已完成的块保留。')
}

export async function uploadMarkdown(file: File, contentType: string): Promise<UploadResult> {
  const params = new URLSearchParams({ filename: file.name, content_type: contentType })
  const response = await fetch(`/api/kb/upload?${params}`, {
    method: 'POST', body: file, headers: { 'Content-Type': 'text/markdown' },
  })
  return readResponse<UploadResult>(response, '上传失败，请检查文件和服务状态后重试。')
}

export async function getKnowledgeFiles(signal?: AbortSignal): Promise<KnowledgeFile[]> {
  const response = await fetch('/api/kb/files', { signal })
  const result = await readResponse<{ files: KnowledgeFile[] }>(response)
  return result.files
}

export async function getFileChunks(sourceFile: string, signal?: AbortSignal): Promise<FileChunks> {
  const response = await fetch(`/api/kb/files/${encodeURIComponent(sourceFile)}/chunks`, { signal })
  return readResponse<FileChunks>(response)
}

export async function deleteKnowledgeChunk(sourceFile: string, chunkId: number): Promise<void> {
  const response = await fetch(`/api/kb/files/${encodeURIComponent(sourceFile)}/chunks/${chunkId}`, {
    method: 'DELETE',
  })
  if (!response.ok) {
    await readResponse<void>(response, '删除知识块失败，请稍后重试。')
  }
}

export async function deleteKnowledgeFile(sourceFile: string): Promise<void> {
  const response = await fetch(`/api/kb/files/${encodeURIComponent(sourceFile)}`, {
    method: 'DELETE',
  })
  if (!response.ok) {
    await readResponse<void>(response, '删除知识来源失败，请稍后重试。')
  }
}

export async function searchKnowledge(question: string, topK: number): Promise<KnowledgeSearchResult> {
  const response = await fetch('/api/kb/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ question, top_k: topK }),
  })
  return readResponse<KnowledgeSearchResult>(response, '知识检索失败，请稍后重试。')
}

export async function getMiningCandidates(
  status: CandidateStatus, offset: number, signal?: AbortSignal,
): Promise<MiningCandidateList> {
  const params = new URLSearchParams({ status, offset: String(offset), limit: '20' })
  const response = await fetch(`/api/kb/mining/staging?${params}`, { signal })
  return readResponse<MiningCandidateList>(response, '候选问答加载失败，请稍后重试。')
}

export async function extractHistory(query: HistoryQuery): Promise<ExtractionResult> {
  let response: Response
  try {
    response = await fetch('/api/kb/mining/extract', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(query),
    })
  } catch {
    // 断连不代表后端没保存候选，不能自动重发可能产生重复结果的请求。
    throw new Error('无法确认抽取结果，请刷新候选列表查看；已保存的候选会保留。')
  }
  return readResponse<ExtractionResult>(response, '无法确认抽取结果，请刷新候选列表查看；已保存的候选会保留。')
}

export async function getCandidateConversation(candidateId: number, signal?: AbortSignal): Promise<SourceConversation> {
  const response = await fetch(`/api/kb/mining/staging/${candidateId}/conversation`, { signal })
  return readResponse<SourceConversation>(response, '来源对话加载失败，请稍后重试。')
}

export async function reviewMiningCandidate(candidateId: number, action: CandidateReviewAction): Promise<ApprovalResult | null> {
  const fallback = '无法确认审核结果，请刷新候选状态后再操作；已入库的知识会保留。'
  let response: Response
  try {
    response = await fetch(`/api/kb/mining/staging/${candidateId}/${action}`, { method: 'POST' })
  } catch {
    // 断连时服务端可能已提交，不能自动重发审核请求。
    throw new Error(fallback)
  }
  if (!response.ok) await readResponse<void>(response, fallback)
  return action === 'approve' ? readResponse<ApprovalResult>(response, fallback) : null
}
