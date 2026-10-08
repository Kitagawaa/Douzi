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

test('asks knowledge question with selected top-k and returns scored references', async (t) => {
  const result = { answer: '满 99 元包邮。', references: [{ id: 8, source_file: 'shipping.md', score: 0.71 }] }
  t.mock.method(globalThis, 'fetch', async (url, options) => {
    assert.equal(url, '/api/kb/ask')
    assert.equal(options.method, 'POST')
    assert.deepEqual(JSON.parse(options.body), { question: '邮费是多少？', top_k: 2 })
    return Response.json(result)
  })
  assert.deepEqual(await knowledgeApi.askKnowledge('邮费是多少？', 2), result)
})

test('searches knowledge without invoking the answer endpoint', async (t) => {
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
