import assert from 'node:assert/strict'
import { test } from 'node:test'

import { getKnowledgeFiles, getFileChunks, getKnowledgeStatus } from '../src/api/knowledge-base.ts'
import * as knowledgeApi from '../src/api/knowledge-base.ts'

test('starts vectorization with POST and returns the completed count', async (t) => {
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/kb/vectorize')
    assert.equal(options.method, 'POST')
    return Response.json({ completed: 2 })
  })
  assert.deepEqual(await knowledgeApi.vectorizeKnowledge(), { completed: 2 })
})

test('uploads only the selected Markdown file and knowledge type', async (t) => {
  const file = new File(['# 运费\n\n满 99 元包邮。'], '运费.md', { type: 'text/markdown' })
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, `/api/kb/upload?filename=${encodeURIComponent('运费.md')}&content_type=${encodeURIComponent('配送规则')}`)
    assert.equal(options.method, 'POST')
    assert.equal(options.body, file)
    return Response.json({ source_file: '运费.md', imported: 1, skipped: 2, vectorized: 1, warning: null })
  })
  assert.deepEqual(await knowledgeApi.uploadMarkdown(file, '配送规则'), {
    source_file: '运费.md', imported: 1, skipped: 2, vectorized: 1, warning: null,
  })
})

test('returns skipped count when every uploaded chunk already exists', async (t) => {
  const result = { source_file: '运费.md', imported: 0, skipped: 3, vectorized: 0, warning: null }
  t.mock.method(globalThis, 'fetch', async () => Response.json(result))
  assert.deepEqual(await knowledgeApi.uploadMarkdown(new File(['# 运费'], '运费.md'), 'policy'), result)
})

test('shows a vectorization error returned by the backend', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: '向量化失败，已完成的块保留。' }, { status: 502 }))
  await assert.rejects(knowledgeApi.vectorizeKnowledge(), /向量化失败/)
})

test('reads saved knowledge counts from the status endpoint', async (t) => {
  t.mock.method(globalThis, 'fetch', async (url) => {
    assert.equal(url, '/api/kb/status')
    return Response.json({ total: 3, pending: 2, done: 1 })
  })
  assert.deepEqual(await getKnowledgeStatus(), { total: 3, pending: 2, done: 1 })
})

test('status failures are errors rather than zero counts', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: '无法读取知识库状态，请检查 PostgreSQL 服务。' }, { status: 503 }))
  await assert.rejects(getKnowledgeStatus(), /无法读取知识库状态/)
})

test('loads saved files and encodes the selected source name', async (t) => {
  const calls = []
  const controller = new AbortController()
  const files = [{ source_file: '商品与购物 FAQ', content_type: 'faq', chars: 908, chunks: 15 }]
  const detail = { source_file: '商品与购物 FAQ', total: 1, chunks: [{ id: 8, answer: '数据库正文', vectorize_status: 'done' }] }
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    calls.push(url)
    assert.equal(options.signal, controller.signal)
    return Response.json(url === '/api/kb/files' ? { files } : detail)
  })
  assert.deepEqual(await getKnowledgeFiles(controller.signal), files)
  assert.deepEqual(await getFileChunks('商品与购物 FAQ', controller.signal), detail)
  assert.deepEqual(calls, ['/api/kb/files', `/api/kb/files/${encodeURIComponent('商品与购物 FAQ')}/chunks`])
})

test('reports a missing saved file', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: '知识文件不存在。' }, { status: 404 }))
  await assert.rejects(getFileChunks('missing'), /知识文件不存在/)
})

test('shows database failures rather than an empty file list', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: '无法读取知识库数据。' }, { status: 503 }))
  await assert.rejects(getKnowledgeFiles(), /无法读取知识库数据/)
})

test('shows a readable error for a non-JSON service failure', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => new Response('Bad Gateway', { status: 502 }))
  await assert.rejects(getKnowledgeFiles(), /知识库数据加载失败/)
})

test('deletes only the selected knowledge chunk by source and id', async (t) => {
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, `/api/kb/files/${encodeURIComponent('售后政策')}/chunks/42`)
    assert.equal(options.method, 'DELETE')
    return new Response(null, { status: 204 })
  })
  await knowledgeApi.deleteKnowledgeChunk('售后政策', 42)
})

test('reports delete failure from the backend', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: '删除向量失败，知识块未删除。' }, { status: 502 }))
  await assert.rejects(knowledgeApi.deleteKnowledgeChunk('售后政策', 42), /知识块未删除/)
})

test('deletes the selected knowledge file by encoded source name', async (t) => {
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, `/api/kb/files/${encodeURIComponent('商品与购物 FAQ')}`)
    assert.equal(options.method, 'DELETE')
    return new Response(null, { status: 204 })
  })
  await knowledgeApi.deleteKnowledgeFile('商品与购物 FAQ')
})

test('reports file deletion failure from the backend', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: '删除向量失败，文件未删除。' }, { status: 502 }))
  await assert.rejects(knowledgeApi.deleteKnowledgeFile('售后政策'), /文件未删除/)
})

test('searches knowledge with selected top-k and returns references', async (t) => {
  const result = { references: [{ id: 8, source_file: 'shipping.md', score: 0.71 }] }
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/kb/search')
    assert.equal(options.method, 'POST')
    assert.deepEqual(JSON.parse(options.body), { question: '邮费是多少？', top_k: 3 })
    return Response.json(result)
  })
  assert.deepEqual(await knowledgeApi.searchKnowledge('邮费是多少？', 3), result)
})

test('reads actual vector collection status', async (t) => {
  const result = { collection: 'knowledge', exists: true, vector_count: 7,
    done: 7, pending: 0, difference: 0, counts_match: true }
  t.mock.method(globalThis, 'fetch', async (url) => {
    assert.equal(url, '/api/kb/vector-status')
    return Response.json(result)
  })
  assert.deepEqual(await knowledgeApi.getVectorStoreStatus(), result)
})

test('audits vector IDs and surfaces scan failures', async (t) => {
  const result = { missing_count: 1, orphan_count: 1, missing_ids: [3], orphan_ids: [4] }
  t.mock.method(globalThis, 'fetch', async (url) => {
    assert.equal(url, '/api/kb/vector-audit')
    return Response.json(result)
  })
  assert.deepEqual(await knowledgeApi.auditVectorStore(), result)
  globalThis.fetch = async () => Response.json({ detail: '核对失败' }, { status: 502 })
  await assert.rejects(knowledgeApi.auditVectorStore(), /核对失败/)
})

test('loads the selected candidate status and page with cancellation', async (t) => {
  const controller = new AbortController()
  const result = { total: 21, items: [{ id: 9, batch_no: 'mine-test', source_ref: 'conv:3',
    question: '邮费？', answer: '满99元包邮。', status: 'kept', created_at: '2026-10-25T00:00:00Z' }] }
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/kb/mining/staging?status=kept&offset=20&limit=20')
    assert.equal(options.signal, controller.signal)
    return Response.json(result)
  })
  assert.deepEqual(await knowledgeApi.getMiningCandidates('kept', 20, controller.signal), result)
})

test('keeps an empty candidate page distinct from a failed request', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ total: 0, items: [] }))
  assert.deepEqual(await knowledgeApi.getMiningCandidates('approved', 0), { total: 0, items: [] })
  globalThis.fetch = async () => Response.json({ detail: '无法读取候选问答。' }, { status: 503 })
  await assert.rejects(knowledgeApi.getMiningCandidates('approved', 0), /无法读取候选问答/)
})

test('provides a readable candidate error for a non-JSON failure', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => new Response('Bad Gateway', { status: 502 }))
  await assert.rejects(knowledgeApi.getMiningCandidates('kept', 0), /候选问答加载失败/)
})

test('starts full extraction with an empty range and preserves returned counts', async (t) => {
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/kb/mining/extract')
    assert.equal(options.method, 'POST')
    assert.equal(options.headers['Content-Type'], 'application/json')
    assert.deepEqual(JSON.parse(options.body), {})
    return Response.json({ batch_no: 'mine-full', selected: 40, processed: 39,
      skipped_conversations: [8], extracted: 12, kept: 9, discarded: 3, warning: null })
  })
  assert.deepEqual(await knowledgeApi.extractHistory({}), { batch_no: 'mine-full', selected: 40, processed: 39,
    skipped_conversations: [8], extracted: 12, kept: 9, discarded: 3, warning: null })
})

test('submits only the chosen dates and conversation count', async (t) => {
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.deepEqual(JSON.parse(options.body), { start_date: '2026-10-01', end_date: '2026-10-25', limit: 5 })
    return Response.json({ batch_no: 'mine-filter', selected: 0, processed: 0,
      skipped_conversations: [], extracted: 0, kept: 0, discarded: 0, warning: null })
  })
  assert.equal((await knowledgeApi.extractHistory({ start_date: '2026-10-01', end_date: '2026-10-25', limit: 5 })).selected, 0)
})

test('preserves saved partial extraction and its warning', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ batch_no: 'mine-partial', selected: 40, processed: 20,
    skipped_conversations: [], extracted: 2, kept: 0, discarded: 0, warning: '部分完成，已保存候选尚未查重。' }))
  const result = await knowledgeApi.extractHistory({ limit: 40 })
  assert.equal(result.extracted, 2)
  assert.equal(result.kept, 0)
  assert.equal(result.warning, '部分完成，已保存候选尚未查重。')
})

test('reports extraction errors without retrying a request that may have saved candidates', async (t) => {
  let calls = 0
  t.mock.method(globalThis, 'fetch', async () => {
    calls++
    return new Response('Bad Gateway', { status: 502 })
  })
  await assert.rejects(knowledgeApi.extractHistory({}), /无法确认抽取结果/)
  assert.equal(calls, 1)
  globalThis.fetch = async () => Response.json({ detail: '历史对话抽取失败，请检查模型服务。' }, { status: 502 })
  await assert.rejects(knowledgeApi.extractHistory({ limit: 5 }), /请检查模型服务/)
  globalThis.fetch = async () => { throw new TypeError('Failed to fetch') }
  await assert.rejects(knowledgeApi.extractHistory({}), /无法确认抽取结果/)
})

test('loads a candidate source conversation by candidate id with cancellation', async (t) => {
  const controller = new AbortController()
  const result = { conversation_id: 3, messages: [{ id: 8, role: 'user', content: '邮费？', created_at: '2026-10-25T00:00:00Z' }] }
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/kb/mining/staging/9/conversation')
    assert.equal(options.signal, controller.signal)
    return Response.json(result)
  })
  assert.deepEqual(await knowledgeApi.getCandidateConversation(9, controller.signal), result)
})

test('distinguishes a missing source from an empty saved conversation', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ conversation_id: 3, messages: [] }))
  assert.deepEqual(await knowledgeApi.getCandidateConversation(9), { conversation_id: 3, messages: [] })
  globalThis.fetch = async () => Response.json({ detail: '来源会话不存在或已删除。' }, { status: 404 })
  await assert.rejects(knowledgeApi.getCandidateConversation(9), /来源会话不存在或已删除/)
})

test('reports a readable source-conversation service error', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => new Response('Bad Gateway', { status: 502 }))
  await assert.rejects(knowledgeApi.getCandidateConversation(9), /来源对话加载失败/)
})

test('approves only the confirmed candidate and returns vectorization result', async (t) => {
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/kb/mining/staging/9/approve')
    assert.equal(options.method, 'POST')
    return Response.json({ imported: 1, vectorized: 1, warning: null })
  })
  assert.deepEqual(await knowledgeApi.reviewMiningCandidate(9, 'approve'), { imported: 1, vectorized: 1, warning: null })
})

test('rejects a candidate without parsing an empty response', async (t) => {
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/kb/mining/staging/9/reject')
    assert.equal(options.method, 'POST')
    return new Response(null, { status: 204 })
  })
  assert.equal(await knowledgeApi.reviewMiningCandidate(9, 'reject'), null)
})

test('keeps committed approval and its incomplete vectorization warning', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ imported: 1, vectorized: null, warning: '已采纳入库，无法确认向量化完成数。' }))
  assert.deepEqual(await knowledgeApi.reviewMiningCandidate(9, 'approve'), {
    imported: 1, vectorized: null, warning: '已采纳入库，无法确认向量化完成数。',
  })
})

test('surfaces candidate review conflicts for either action', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: '候选不在待审核状态，可能已经处理过。' }, { status: 409 }))
  await assert.rejects(knowledgeApi.reviewMiningCandidate(9, 'approve'), /候选不在待审核状态/)
  await assert.rejects(knowledgeApi.reviewMiningCandidate(9, 'reject'), /候选不在待审核状态/)
})

test('does not automatically retry uncertain review results', async (t) => {
  let calls = 0
  t.mock.method(globalThis, 'fetch', async () => { calls++; throw new TypeError('Failed to fetch') })
  await assert.rejects(knowledgeApi.reviewMiningCandidate(9, 'approve'), /无法确认审核结果/)
  assert.equal(calls, 1)
  globalThis.fetch = async () => new Response('Bad Gateway', { status: 502 })
  await assert.rejects(knowledgeApi.reviewMiningCandidate(9, 'reject'), /无法确认审核结果/)
})
