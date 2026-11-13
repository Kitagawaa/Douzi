export interface KnowledgeStatus {
  total: number
  pending: number
  done: number
}

export interface VectorStoreStatus {
  collection: string
  exists: boolean
  vector_count: number
  done: number
  pending: number
  difference: number
  counts_match: boolean
}

export interface VectorStoreAudit {
  collection: string
  exists: boolean
  done: number
  vector_count: number
  missing_count: number
  orphan_count: number
  missing_ids: number[]
  orphan_ids: number[]
}

export interface VectorizeResult {
  completed: number
}

export interface UploadResult {
  source_file: string
  imported: number
  skipped: number
  vectorized: number | null
  warning: string | null
}

export interface KnowledgeFile {
  source_file: string
  content_type: string | null
  chars: number
  chunks: number
}

export interface KnowledgeChunk {
  id: number
  source_file: string | null
  category: string
  questions: string
  answer: string
  section_path: string | null
  content_type: string | null
  is_key_clause: boolean
  prev_chunk_id: number | null
  next_chunk_id: number | null
  vector_id: string | null
  vectorize_status: string
}

export interface FileChunks {
  source_file: string
  total: number
  chunks: KnowledgeChunk[]
}

export interface KnowledgeReference {
  id: number
  source_file: string | null
  score: number
  category: string
  section_path: string
  questions: string
  answer: string
}

export interface KnowledgeSearchResult {
  references: KnowledgeReference[]
}

export type CandidateStatus = 'kept' | 'approved' | 'rejected' | 'discarded' | 'extracted'

export interface MiningCandidate {
  id: number
  batch_no: string
  source_ref: string | null
  question: string
  answer: string
  status: CandidateStatus
  created_at: string
}

export interface MiningCandidateList {
  items: MiningCandidate[]
  total: number
}

export interface HistoryQuery {
  start_date?: string
  end_date?: string
  limit?: number
}

export interface ExtractionResult {
  batch_no: string
  selected: number
  processed: number
  skipped_conversations: number[]
  extracted: number
  kept: number
  discarded: number
  warning: string | null
}

export interface SourceMessage {
  id: number
  role: 'user' | 'assistant'
  content: string
  created_at: string
}

export interface SourceConversation {
  conversation_id: number
  messages: SourceMessage[]
}

export type CandidateReviewAction = 'approve' | 'reject'

export interface ApprovalResult {
  imported: number
  vectorized: number | null
  warning: string | null
}

export interface EvalRun {
  id: number
  triggered_by: '定时' | '手动'
  dataset_size: number
  metrics: Record<'recall_at_5' | 'recall_at_10' | 'mrr' | 'faithfulness', number>
  created_at: string
}
