import { useEffect, useState } from "react";

const METHODS = [
  { id: "hybrid", label: "Hybrid", hint: "BM25 + BERT fusion (default)", semantic: true },
  { id: "bert", label: "BERT", hint: "Dense semantic retrieval", semantic: true },
  { id: "bm25", label: "BM25", hint: "Modern lexical ranking" },
  { id: "tfidf", label: "TF-IDF", hint: "Classic ranking, for comparison" },
  { id: "prf", label: "Relevance Feedback", hint: "Mark results relevant, then refine" },
  { id: "wordnet", label: "WordNet", hint: "BM25 + synonym expansion" },
];

// Only allow http(s) links through to href; guards against javascript:/data:
// URLs sneaking in from the dataset (defensive — the dataset is trusted).
function safeUrl(url) {
  return typeof url === "string" && /^https?:\/\//i.test(url) ? url : "#";
}

const EXAMPLES = [
  "covid vaccine health",
  "election president",
  "movie film review",
  "stock market crash",
  "climate change",
];

const ASK_EXAMPLES = [
  "What did Simone Biles say about Larry Nassar?",
  "Why did Starbucks and Subway receive an F rating?",
  "Who won the 2025 Mars Colony World Cup?",
];

export default function App() {
  const [mode, setMode] = useState("search");
  const [query, setQuery] = useState("");
  const [method, setMethod] = useState("hybrid");
  const [topK, setTopK] = useState(10);
  const [category, setCategory] = useState("");
  const [categories, setCategories] = useState([]);
  const [health, setHealth] = useState(null);
  const [data, setData] = useState(null);
  const [askData, setAskData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  // Doc ids the user marked relevant (for true relevance feedback on "prf").
  const [relevantIds, setRelevantIds] = useState(() => new Set());

  useEffect(() => {
    fetch("/api/health")
      .then((r) => r.json())
      .then((d) => {
        setHealth(d);
        // Fall back to BM25 if BERT embeddings weren't built (e.g. `run.bat lite`).
        if (!d.bert_available) setMethod("bm25");
      })
      .catch(() => {});
    fetch("/api/categories")
      .then((r) => r.json())
      .then((d) => setCategories(d.categories || []))
      .catch(() => {});
  }, []);

  // withFeedback=true reuses the marked-relevant docs (the "Refine" action);
  // a fresh search clears them.
  async function runSearch(q = query, withFeedback = false) {
    if (!q.trim()) return;
    if (!withFeedback) setRelevantIds(new Set());
    setLoading(true);
    setError("");
    try {
      const params = new URLSearchParams({ q, method, top_k: topK });
      if (category) params.set("category", category);
      if (method === "prf" && withFeedback) {
        for (const id of relevantIds) params.append("relevant_ids", id);
      }
      const res = await fetch(`/api/search?${params}`);
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Request failed (${res.status})`);
      }
      setData(await res.json());
      setAskData(null);
    } catch (e) {
      setError(e.message);
      setData(null);
    } finally {
      setLoading(false);
    }
  }

  async function runAsk(q = query) {
    if (!q.trim()) return;
    setLoading(true);
    setError("");
    try {
      const res = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q,
          top_k: Math.min(topK, 10),
          category: category || null,
        }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail || `Request failed (${res.status})`);
      }
      setAskData(await res.json());
      setData(null);
    } catch (e) {
      setError(e.message);
      setAskData(null);
    } finally {
      setLoading(false);
    }
  }

  function submitQuery(q = query) {
    if (mode === "ask") {
      runAsk(q);
    } else {
      runSearch(q);
    }
  }

  function toggleRelevant(id) {
    setRelevantIds((prev) => {
      const next = new Set(prev);
      next.has(id) ? next.delete(id) : next.add(id);
      return next;
    });
  }

  const bertDisabled = health && !health.bert_available;
  const ragAvailable = Boolean(health?.rag_available);
  const askMode = ragAvailable && mode === "ask";
  const feedbackMode = !askMode && method === "prf";

  return (
    <div className="app">
      <header className="hero">
        <h1>
          <span className="logo">◆</span> News Search Engine
        </h1>
        <p className="subtitle">
          Lexical (BM25/TF-IDF) &amp; semantic (BERT) retrieval with query expansion
          {health && (
            <span className="stats">
              {" "}· {health.documents.toLocaleString()} docs ·{" "}
              {health.vocabulary.toLocaleString()} terms
            </span>
          )}
        </p>
      </header>

      <section className="searchbar">
        {ragAvailable && (
          <div className="mode-toggle" role="tablist" aria-label="Interaction mode">
            <button
              type="button"
              role="tab"
              aria-selected={!askMode}
              className={`mode-btn ${!askMode ? "active" : ""}`}
              onClick={() => { setMode("search"); setError(""); }}
            >
              Search
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={askMode}
              className={`mode-btn ${askMode ? "active" : ""}`}
              onClick={() => { setMode("ask"); setError(""); }}
            >
              Ask (RAG)
            </button>
          </div>
        )}

        <div className="input-row">
          <input
            type="text"
            value={query}
            placeholder={askMode ? "Ask a question about the news…" : "Search the news…"}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && submitQuery()}
            autoFocus
          />
          <button onClick={() => submitQuery()} disabled={loading}>
            {loading ? (askMode ? "Thinking…" : "Searching…") : (askMode ? "Ask" : "Search")}
          </button>
        </div>

        <div className="examples">
          {(askMode ? ASK_EXAMPLES : EXAMPLES).map((ex) => (
            <button key={ex} className="chip" onClick={() => { setQuery(ex); submitQuery(ex); }}>
              {ex}
            </button>
          ))}
        </div>

        <div className="controls">
          {!askMode ? (
            <div className="methods">
              {METHODS.map((m) => {
                const disabled = m.semantic && bertDisabled;
                return (
                  <button
                    key={m.id}
                    className={`method ${method === m.id ? "active" : ""}`}
                    title={disabled ? "BERT not enabled on this deployment" : m.hint}
                    disabled={disabled}
                    onClick={() => setMethod(m.id)}
                  >
                    {m.label}
                  </button>
                );
              })}
            </div>
          ) : (
            <div className="ask-hint">
              Grounded answers strictly cite retrieved corpus articles or refuse when unsupported.
            </div>
          )}

          <div className="filters">
            <label>
              {askMode ? "Top sources" : "Results"}
              <select
                value={askMode ? Math.min(topK, 10) : topK}
                onChange={(e) => setTopK(Number(e.target.value))}
              >
                {(askMode ? [3, 5, 10] : [5, 10, 20, 30]).map((n) => (
                  <option key={n} value={n}>{n}</option>
                ))}
              </select>
            </label>
            <label>
              Category
              <select value={category} onChange={(e) => setCategory(e.target.value)}>
                <option value="">All</option>
                {categories.map((c) => (
                  <option key={c} value={c}>{c}</option>
                ))}
              </select>
            </label>
          </div>
        </div>

        {feedbackMode && (
          <p className="fb-hint">
            Relevance feedback: tick the results that match what you want, then refine the search.
          </p>
        )}

        <p className="warmup-note">
          {askMode
            ? "Note: The first query may take longer while the embedding model warms up; subsequent queries are much faster (Ask mode also includes live LLM response time)."
            : "Note: The first Hybrid/BERT search may take longer while the embedding model warms up; subsequent searches are much faster."}
        </p>
      </section>

      {error && <div className="error">⚠ {error}</div>}

      {askMode && askData && (
        <section className="results ask-panel">
          <div className="results-meta">
            <span>
              Answer for <em>“{askData.query}”</em>
            </span>
            <span className="timing">{askData.method} · {askData.elapsed_ms} ms</span>
          </div>

          {askData.refused ? (
            <div className="refusal-banner">
              <div className="refusal-head">
                <strong>Refused</strong>
                {askData.refusal_reason && (
                  <span className="refusal-reason">{askData.refusal_reason}</span>
                )}
              </div>
              <p>{askData.answer}</p>
            </div>
          ) : (
            <>
              <div className="ask-answer">{askData.answer}</div>
              {askData.citations?.length > 0 && (
                <ol className="cards">
                  {askData.citations.map((c) => (
                    <li key={c.doc_id} className="card">
                      <div className="card-head">
                        <span className="citation-id">[{c.doc_id}]</span>
                        <a href={safeUrl(c.link)} target="_blank" rel="noreferrer" className="headline">
                          {c.headline}
                        </a>
                      </div>
                      <div className="card-foot">
                        <span className="cat">{c.category}</span>
                        <span className="score">score {c.score}</span>
                      </div>
                    </li>
                  ))}
                </ol>
              )}
            </>
          )}
        </section>
      )}

      {!askMode && data && (
        <section className="results">
          <div className="results-meta">
            <span>
              <strong>{data.total_hits}</strong> result{data.total_hits !== 1 ? "s" : ""} for{" "}
              <em>“{data.query}”</em>
            </span>
            <span className="timing">{data.method} · {data.elapsed_ms} ms</span>
          </div>

          {data.expansion_terms?.length > 0 && (
            <div className="expansion">
              <span className="exp-label">Expanded with:</span>
              {data.expansion_terms.map((t) => (
                <span key={t} className="exp-term">{t}</span>
              ))}
            </div>
          )}

          {feedbackMode && data.results.length > 0 && (
            <div className="feedback-bar">
              <span>{relevantIds.size} marked relevant</span>
              <button
                onClick={() => runSearch(query, true)}
                disabled={loading || relevantIds.size === 0}
              >
                Refine with feedback
              </button>
            </div>
          )}

          {data.results.length === 0 && (
            <div className="empty">No documents matched this query.</div>
          )}

          <ol className="cards">
            {data.results.map((r) => (
              <li key={r.id} className={`card ${relevantIds.has(r.id) ? "marked" : ""}`}>
                <div className="card-head">
                  {feedbackMode && (
                    <input
                      type="checkbox"
                      className="relevant-check"
                      title="Mark relevant"
                      checked={relevantIds.has(r.id)}
                      onChange={() => toggleRelevant(r.id)}
                    />
                  )}
                  <span className="rank">#{r.rank}</span>
                  <a href={safeUrl(r.link)} target="_blank" rel="noreferrer" className="headline">
                    {r.headline}
                  </a>
                </div>
                <p className="desc">{r.short_description}</p>
                <div className="card-foot">
                  <span className="cat">{r.category}</span>
                  <span className="date">{r.date}</span>
                  <span className="score">score {r.score}</span>
                </div>
              </li>
            ))}
          </ol>
        </section>
      )}

      <footer className="foot">
        Built with FastAPI + React · inverted index, BM25 &amp; TF-IDF ranking, dense BERT
        retrieval, PRF / WordNet expansion &amp; relevance feedback
      </footer>
    </div>
  );
}
