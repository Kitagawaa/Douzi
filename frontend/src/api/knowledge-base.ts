import type { SourceMaterial, SourcePreview } from '../types/knowledge-base'

async function readResponse<T>(response: Response): Promise<T> {
  if (!response.ok) {
    const error = await response.json().catch(() => null) as { detail?: unknown } | null
    throw new Error(typeof error?.detail === 'string' ? error.detail : '材料加载失败，请稍后重试。')
  }
  return response.json() as Promise<T>
}

export async function getMaterials(signal?: AbortSignal): Promise<SourceMaterial[]> {
  const response = await fetch('/api/kb/sources', { signal })
  const result = await readResponse<{ sources: SourceMaterial[] }>(response)
  return result.sources
}

export async function getMaterialPreview(file: string, signal?: AbortSignal): Promise<SourcePreview> {
  const response = await fetch(`/api/kb/preview?file=${encodeURIComponent(file)}`, { signal })
  return readResponse<SourcePreview>(response)
}
