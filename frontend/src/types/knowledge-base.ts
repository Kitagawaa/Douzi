export interface SourceMaterial {
  file: string
  content_type: string
  present: boolean
  chars: number | null
  lines: number | null
  chunks: number | null
  error: string | null
}

export interface PreviewChunk {
  index: number
  category: string
  questions: string
  answer: string
  section_path: string
  content_type: string
  is_key_clause: boolean
  is_table: boolean
  is_long_text_split: boolean
  has_sentence_overlap: boolean
  chars: number
}

export interface SourcePreview {
  file: string
  content_type: string
  markdown: string
  chars: number
  lines: number
  total: number
  chunks: PreviewChunk[]
}
