import assert from 'node:assert/strict'
import { test } from 'node:test'

import { getMaterials, getMaterialPreview } from '../src/api/knowledge-base.ts'

test('loads the material list and encodes the selected filename', async (t) => {
  const calls = []
  t.mock.method(globalThis, 'fetch', async (url) => {
    calls.push(url)
    return Response.json(url === '/api/kb/sources' ? { sources: [] } : { file: '商品 FAQ.md', chunks: [] })
  })

  assert.deepEqual(await getMaterials(), [])
  assert.equal((await getMaterialPreview('商品 FAQ.md')).file, '商品 FAQ.md')
  assert.deepEqual(calls, ['/api/kb/sources', `/api/kb/preview?file=${encodeURIComponent('商品 FAQ.md')}`])
})

test('shows backend errors rather than treating them as an empty material list', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => Response.json({ detail: '材料文件不存在。' }, { status: 404 }))
  await assert.rejects(getMaterialPreview('missing.md'), /材料文件不存在/)
})

test('shows a readable error for a non-JSON service failure', async (t) => {
  t.mock.method(globalThis, 'fetch', async () => new Response('Bad Gateway', { status: 502 }))
  await assert.rejects(getMaterials(), /材料加载失败/)
})
