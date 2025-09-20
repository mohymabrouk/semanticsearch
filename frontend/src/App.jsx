import React, { useState } from 'react'

const API_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000'

export default function App() {
  const [query, setQuery] = useState('conformal prediction')
  const [loading, setLoading] = useState(false)
  const [results, setResults] = useState([])
  const [error, setError] = useState(null)

  const doSearch = async (e) => {
    e?.preventDefault()
    setLoading(true); setError(null)
    try {
      const res = await fetch(`${API_URL}/search`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query, top_k: 5, rerank: false })
      })
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const data = await res.json()
      setResults(data.results || [])
    } catch (err) {
      setError(err.message)
    } finally {
      setLoading(false)
    }
  }

  return (
    <div style={{ maxWidth: 800, margin: '40px auto', fontFamily: 'Inter, system-ui, sans-serif' }}>
      <h1 style={{ marginBottom: 8 }}>Semantic Search Demo</h1>
      <p style={{ color: '#666', marginTop: 0 }}>BM25-like baseline with TF‑IDF & cosine. Swap in an embedding model or a cross‑encoder reranker later.</p>

      <form onSubmit={doSearch} style={{ display: 'flex', gap: 8, marginTop: 16 }}>
        <input
          style={{ flex: 1, padding: 10, border: '1px solid #ddd', borderRadius: 8 }}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="Ask something..."
        />
        <button style={{ padding: '10px 16px', borderRadius: 8, border: 0, background: '#111', color: 'white' }}>
          {loading ? 'Searching…' : 'Search'}
        </button>
      </form>

      {error && <div style={{ marginTop: 12, color: 'crimson' }}>Error: {error}</div>}

      <div style={{ marginTop: 24, display: 'grid', gap: 12 }}>
        {results.map((r) => (
          <div key={r.doc_id} style={{ border: '1px solid #eee', borderRadius: 12, padding: 14 }}>
            <div style={{ fontWeight: 600 }}>{r.title}</div>
            <div style={{ fontSize: 12, color: '#777' }}>Score: {r.score.toFixed(4)}</div>
            <p style={{ marginTop: 8 }}>{r.snippet}</p>
          </div>
        ))}
        {!loading && results.length === 0 && <div style={{ color: '#555' }}>No results yet. Try a query and press Search.</div>}
      </div>

      <footer style={{ marginTop: 32, fontSize: 12, color: '#888' }}>
        Backend: <code>{API_URL}</code>
      </footer>
    </div>
  )
}
