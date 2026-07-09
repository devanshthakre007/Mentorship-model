"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  ChatResponse,
  Citation,
  getHealth,
  getSources,
  IndexStats,
  sendChat,
} from "@/lib/api";

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  meta?: ChatResponse;
};

const STARTERS = [
  "How do I build a grand slam offer?",
  "What's the value equation?",
  "How should I get my first leads?",
  "What's a money model and why does it matter?",
  "I'm stuck at $10k/month — what's the constraint?",
];

function uid() {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

function formatAnswer(text: string) {
  const withBold = text.split(/(\*\*[^*]+\*\*)/g).map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    return <span key={i}>{part}</span>;
  });
  return withBold;
}

function NotionFace({ size = 20 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden>
      <rect x="2" y="2" width="28" height="28" rx="6" fill="#141414" stroke="rgba(255,255,255,0.18)" />
      <path
        d="M9.5 12.5c0-.8.6-1.5 1.4-1.5.8 0 1.4.7 1.4 1.5S11.7 14 10.9 14c-.8 0-1.4-.7-1.4-1.5zm10.2 0c0-.8.6-1.5 1.4-1.5.8 0 1.4.7 1.4 1.5s-.6 1.5-1.4 1.5c-.8 0-1.4-.7-1.4-1.5zM10 19.2c1.4 1.6 3.4 2.5 6 2.5s4.6-.9 6-2.5"
        stroke="#ebebeb"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
    </svg>
  );
}

function IconSources() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden>
      <path
        d="M3 3.5h10M3 8h10M3 12.5h7"
        stroke="currentColor"
        strokeWidth="1.4"
        strokeLinecap="round"
      />
    </svg>
  );
}

function IconSend() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" fill="none" aria-hidden>
      <path
        d="M3 8h10M9 4l4 4-4 4"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function IconClose() {
  return (
    <svg width="14" height="14" viewBox="0 0 14 14" fill="none" aria-hidden>
      <path d="M3 3l8 8M11 3L3 11" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" />
    </svg>
  );
}

export default function MentorApp() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<{ mentor: string; figure: string; chunks: number } | null>(null);
  const [stats, setStats] = useState<IndexStats | null>(null);
  const [activeSources, setActiveSources] = useState<Citation[]>([]);
  const [panelOpen, setPanelOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    getHealth()
      .then((h) =>
        setHealth({
          mentor: h.mentor_name,
          figure: h.style_figure,
          chunks: h.total_chunks,
        })
      )
      .catch(() =>
        setHealth({
          mentor: "Signal Mentor",
          figure: "Alex Hormozi",
          chunks: 0,
        })
      );
    getSources()
      .then(setStats)
      .catch(() => setStats(null));
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  useEffect(() => {
    if (inputRef.current) {
      inputRef.current.style.height = "auto";
      inputRef.current.style.height = `${Math.min(inputRef.current.scrollHeight, 160)}px`;
    }
  }, [input]);

  const sourceSummary = useMemo(() => {
    if (!stats) return null;
    return {
      books: stats.book_chunks,
      youtube: stats.youtube_chunks,
      total: stats.total_chunks,
      top: stats.sources.slice(0, 12),
    };
  }, [stats]);

  async function ask(question: string) {
    const q = question.trim();
    if (!q || loading) return;
    setError(null);
    setLoading(true);
    const userMsg: Message = { id: uid(), role: "user", content: q };
    setMessages((prev) => [...prev, userMsg]);
    setInput("");

    try {
      const history = [...messages, userMsg].map((m) => ({
        role: m.role,
        content: m.content,
      }));
      const res = await sendChat(q, history);
      const assistant: Message = {
        id: uid(),
        role: "assistant",
        content: res.answer,
        meta: res,
      };
      setMessages((prev) => [...prev, assistant]);
      setActiveSources(res.retrieved_sources || []);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Chat failed";
      setError(msg);
      setMessages((prev) => [
        ...prev,
        {
          id: uid(),
          role: "assistant",
          content:
            "The mentor backend is unreachable. Start the API on port 8000, then try again.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function newChat() {
    setMessages([]);
    setActiveSources([]);
    setError(null);
    setPanelOpen(false);
    inputRef.current?.focus();
  }

  const empty = messages.length === 0 && !loading;

  return (
    <div className="notion-app">
      {/* Left sidebar — Notion style */}
      <aside className={`notion-sidebar ${sidebarOpen ? "open" : "collapsed"}`}>
        <div className="sidebar-top">
          <button type="button" className="workspace-btn" onClick={() => setSidebarOpen((v) => !v)}>
            <span className="workspace-icon">S</span>
            {sidebarOpen && (
              <span className="workspace-name">{health?.mentor || "Signal Mentor"}</span>
            )}
          </button>
        </div>

        {sidebarOpen && (
          <>
            <button type="button" className="sidebar-item primary" onClick={newChat}>
              <span className="ai-pill">
                <NotionFace size={14} />
              </span>
              New AI chat
            </button>

            <div className="sidebar-section-label">Knowledge</div>
            <div className="sidebar-meta">
              <div className="sidebar-stat">
                <span>Indexed</span>
                <strong>{health?.chunks ? health.chunks.toLocaleString() : "—"}</strong>
              </div>
              {sourceSummary && (
                <>
                  <div className="sidebar-stat">
                    <span>Books</span>
                    <strong>{sourceSummary.books.toLocaleString()}</strong>
                  </div>
                  <div className="sidebar-stat">
                    <span>YouTube</span>
                    <strong>{sourceSummary.youtube.toLocaleString()}</strong>
                  </div>
                </>
              )}
            </div>

            <div className="sidebar-section-label">Sources</div>
            <ul className="sidebar-sources">
              {(sourceSummary?.top || []).slice(0, 8).map((s) => (
                <li key={s.source} title={s.source}>
                  <span className="src-dot" />
                  <span className="src-name">{s.source}</span>
                </li>
              ))}
            </ul>

            <div className="sidebar-footer">
              Inspired by {health?.figure || "Alex Hormozi"} — not the person.
            </div>
          </>
        )}
      </aside>

      {/* Main Notion AI canvas */}
      <div className="notion-main">
        <header className="notion-topbar">
          <div className="topbar-left">
            {!sidebarOpen && (
              <button type="button" className="icon-btn" onClick={() => setSidebarOpen(true)} aria-label="Open sidebar">
                ☰
              </button>
            )}
            <div className="topbar-title">
              <NotionFace size={18} />
              <span>AI</span>
            </div>
          </div>
          <div className="topbar-right">
            <button
              type="button"
              className={`ghost-chip ${panelOpen ? "active" : ""}`}
              onClick={() => setPanelOpen((v) => !v)}
            >
              <IconSources />
              Sources
            </button>
          </div>
        </header>

        <div className={`notion-body ${panelOpen ? "with-panel" : ""}`}>
          <section className="notion-chat">
            {empty ? (
              <div className="notion-empty">
                <div className="empty-face">
                  <NotionFace size={40} />
                </div>
                <h1>How can I help you today?</h1>
                <p className="empty-sub">
                  Ask about offers, leads, money models, pricing, or constraints — grounded in your
                  knowledge base.
                </p>
                <div className="suggestion-grid">
                  {STARTERS.map((s) => (
                    <button key={s} type="button" className="suggestion" onClick={() => ask(s)}>
                      {s}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="notion-thread">
                {messages.map((m) => (
                  <article key={m.id} className={`msg ${m.role}`}>
                    {m.role === "assistant" ? (
                      <div className="msg-avatar">
                        <NotionFace size={22} />
                      </div>
                    ) : (
                      <div className="msg-avatar user-av">You</div>
                    )}
                    <div className="msg-content">
                      <div className="msg-author">{m.role === "user" ? "You" : "AI"}</div>
                      <div className="msg-text">{formatAnswer(m.content)}</div>
                      {m.meta && (
                        <div className="msg-meta">
                          <span className={`status-chip ${m.meta.grounded ? "ok" : "warn"}`}>
                            {m.meta.grounded ? "Grounded" : "Insufficient evidence"}
                          </span>
                          <span className="status-chip muted">
                            {(m.meta.confidence * 100).toFixed(0)}% confidence
                          </span>
                          {m.meta.citations?.length > 0 && (
                            <span className="status-chip muted">{m.meta.citations.length} citations</span>
                          )}
                        </div>
                      )}
                      {m.meta?.retrieved_sources?.length ? (
                        <div className="cite-row">
                          {m.meta.retrieved_sources.slice(0, 5).map((c) => (
                            <button
                              key={c.id}
                              type="button"
                              className="cite-link"
                              onClick={() => {
                                setActiveSources(m.meta?.retrieved_sources || []);
                              }}
                              title={c.excerpt || c.id}
                            >
                              {c.source}
                              {c.page != null ? ` · p.${c.page}` : ""}
                            </button>
                          ))}
                        </div>
                      ) : null}
                    </div>
                  </article>
                ))}
                {loading && (
                  <article className="msg assistant">
                    <div className="msg-avatar">
                      <NotionFace size={22} />
                    </div>
                    <div className="msg-content">
                      <div className="msg-author">AI</div>
                      <div className="typing">
                        <span />
                        <span />
                        <span />
                      </div>
                    </div>
                  </article>
                )}
                <div ref={bottomRef} />
              </div>
            )}

            {error && <div className="notion-error">{error}</div>}

            <div className="composer-wrap">
              <form
                className="notion-composer"
                onSubmit={(e) => {
                  e.preventDefault();
                  ask(input);
                }}
              >
                <textarea
                  ref={inputRef}
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  placeholder="Ask, write, or search for anything…"
                  rows={1}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      ask(input);
                    }
                  }}
                />
                <div className="composer-bar">
                  <span className="composer-hint">Enter to send · Shift+Enter for newline</span>
                  <button type="submit" className="send-btn" disabled={loading || !input.trim()} aria-label="Send">
                    <IconSend />
                  </button>
                </div>
              </form>
              <p className="composer-disclaimer">
                Style-inspired mentor. Not {health?.figure || "Alex Hormozi"}. Answers use your uploaded sources only.
              </p>
            </div>
          </section>

          {panelOpen && (
            <aside className="notion-panel">
              <div className="panel-head">
                <h3>Sources</h3>
                <button type="button" className="icon-btn" onClick={() => setPanelOpen(false)} aria-label="Close">
                  <IconClose />
                </button>
              </div>
              <p className="panel-sub">Retrieved for the latest answer</p>

              {activeSources.length > 0 ? (
                <div className="panel-list">
                  {activeSources.map((s) => (
                    <div key={s.id} className="panel-card">
                      <div className="panel-card-title">{s.source}</div>
                      <div className="panel-card-id">{s.id}</div>
                      {s.chapter_title && <div className="panel-card-meta">{s.chapter_title}</div>}
                      <div className="panel-card-meta">
                        {s.page != null && <span>p.{s.page}</span>}
                        {s.speaker && <span>{s.speaker}</span>}
                        {s.score != null && <span>{s.score.toFixed(2)}</span>}
                      </div>
                      {s.excerpt && <p className="panel-excerpt">{s.excerpt}</p>}
                    </div>
                  ))}
                </div>
              ) : (
                <div className="panel-empty">Ask a question to see cited chunks and pages.</div>
              )}

              {sourceSummary && (
                <div className="panel-corpus">
                  <h4>Knowledge base</h4>
                  <div className="panel-stats">
                    <div>
                      <strong>{sourceSummary.total.toLocaleString()}</strong>
                      <span>chunks</span>
                    </div>
                    <div>
                      <strong>{sourceSummary.books.toLocaleString()}</strong>
                      <span>book</span>
                    </div>
                    <div>
                      <strong>{sourceSummary.youtube.toLocaleString()}</strong>
                      <span>youtube</span>
                    </div>
                  </div>
                </div>
              )}
            </aside>
          )}
        </div>
      </div>
    </div>
  );
}
