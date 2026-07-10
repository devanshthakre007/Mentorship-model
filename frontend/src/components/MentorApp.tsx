"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import {
  ChatResponse,
  Citation,
  getHealth,
  getSources,
  IndexStats,
  sendChat,
  sendLlmChat,
} from "@/lib/api";

type ChatMode = "mentor" | "llm";

type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  meta?: ChatResponse;
};

const MENTOR_STARTERS = [
  "How do I build a grand slam offer?",
  "What's the value equation?",
  "How should I get my first leads?",
  "What's a money model and why does it matter?",
  "I'm stuck at $10k/month — what's the constraint?",
];

const LLM_STARTERS = [
  "Summarize this idea in simple terms",
  "Help me brainstorm a product name",
  "Explain the pros and cons of two options",
  "Write a short email draft",
  "What should I ask before making this decision?",
];

function uid() {
  return `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
}

/** Hide retrieval chrome like [chunk_abc123] from the conversation. */
function stripCitationIds(text: string) {
  return text
    .replace(/\s*\[(?:yt_|book_|chunk_)[^\]]+\]/gi, "")
    .replace(/\s{2,}/g, " ")
    .replace(/\s+([.,;:!?])/g, "$1")
    .trim();
}

function formatAnswer(text: string, stripCitations = false) {
  const cleaned = stripCitations ? stripCitationIds(text) : text;
  return cleaned.split(/(\*\*[^*]+\*\*)/g).map((part, i) => {
    if (part.startsWith("**") && part.endsWith("**")) {
      return <strong key={i}>{part.slice(2, -2)}</strong>;
    }
    return <span key={i}>{part}</span>;
  });
}

function MentorMark({ size = 20 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden>
      <rect x="2" y="2" width="28" height="28" rx="8" fill="#141414" stroke="rgba(255,255,255,0.18)" />
      <path
        d="M10 21V11l6 7.2L22 11v10"
        stroke="#ebebeb"
        strokeWidth="1.8"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function LlmMark({ size = 20 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" fill="none" aria-hidden>
      <rect x="2" y="2" width="28" height="28" rx="8" fill="#141414" stroke="rgba(255,255,255,0.18)" />
      <text
        x="16"
        y="21"
        textAnchor="middle"
        fill="#ebebeb"
        fontSize="14"
        fontWeight="600"
        fontFamily="ui-sans-serif, system-ui, sans-serif"
      >
        L
      </text>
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
  const [mode, setMode] = useState<ChatMode>("mentor");
  const [mentorMessages, setMentorMessages] = useState<Message[]>([]);
  const [llmMessages, setLlmMessages] = useState<Message[]>([]);
  const [mentorInput, setMentorInput] = useState("");
  const [llmInput, setLlmInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [health, setHealth] = useState<{ mentor: string; figure: string; chunks: number } | null>(null);
  const [stats, setStats] = useState<IndexStats | null>(null);
  const [activeSources, setActiveSources] = useState<Citation[]>([]);
  const [panelOpen, setPanelOpen] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const bottomRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  const mentorName = health?.mentor || "Mentorship";
  const figure = health?.figure || "Alex Hormozi";
  const messages = mode === "mentor" ? mentorMessages : llmMessages;
  const input = mode === "mentor" ? mentorInput : llmInput;
  const setInput = mode === "mentor" ? setMentorInput : setLlmInput;
  const setMessages = mode === "mentor" ? setMentorMessages : setLlmMessages;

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
          mentor: "Mentorship",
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
  }, [messages, loading, mode]);

  useEffect(() => {
    if (inputRef.current) {
      inputRef.current.style.height = "auto";
      inputRef.current.style.height = `${Math.min(inputRef.current.scrollHeight, 160)}px`;
    }
  }, [input, mode]);

  useEffect(() => {
    if (mode === "llm") {
      setPanelOpen(false);
    }
  }, [mode]);

  const sourceSummary = useMemo(() => {
    if (!stats) return null;
    return {
      books: stats.book_chunks,
      youtube: stats.youtube_chunks,
      total: stats.total_chunks,
      top: stats.sources.slice(0, 12),
    };
  }, [stats]);

  function switchMode(next: ChatMode) {
    if (next === mode) return;
    setMode(next);
    setError(null);
    if (next === "llm") {
      setPanelOpen(false);
    }
    inputRef.current?.focus();
  }

  function openSources(sources: Citation[]) {
    setActiveSources(sources);
    setPanelOpen(true);
  }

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

      if (mode === "mentor") {
        const res = await sendChat(q, history);
        const assistant: Message = {
          id: uid(),
          role: "assistant",
          content: res.answer,
          meta: res,
        };
        setMentorMessages((prev) => [...prev, assistant]);
        setActiveSources(res.retrieved_sources || []);
      } else {
        const res = await sendLlmChat(q, history);
        const assistant: Message = {
          id: uid(),
          role: "assistant",
          content: res.answer,
        };
        setLlmMessages((prev) => [...prev, assistant]);
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Chat failed";
      setError(msg);
      setMessages((prev) => [
        ...prev,
        {
          id: uid(),
          role: "assistant",
          content:
            mode === "mentor"
              ? "I can't reach the mentor right now. Start the API on port 8000, then try again."
              : "I can't reach the LLM right now. Start the API on port 8000, then try again.",
        },
      ]);
    } finally {
      setLoading(false);
    }
  }

  function newChat() {
    setMessages([]);
    setError(null);
    if (mode === "mentor") {
      setActiveSources([]);
      setPanelOpen(false);
    }
    inputRef.current?.focus();
  }

  const empty = messages.length === 0 && !loading;
  const starters = mode === "mentor" ? MENTOR_STARTERS : LLM_STARTERS;
  const isMentor = mode === "mentor";

  return (
    <div className="notion-app">
      <aside className={`notion-sidebar ${sidebarOpen ? "open" : "collapsed"}`}>
        <div className="sidebar-top">
          <div className="sidebar-modes">
            <button
              type="button"
              className={`mode-btn ${isMentor ? "active" : ""}`}
              onClick={() => switchMode("mentor")}
              title="Mentor"
            >
              <span className="mode-icon">M</span>
              {sidebarOpen && <span className="mode-label">{mentorName}</span>}
            </button>
            <button
              type="button"
              className={`mode-btn ${!isMentor ? "active" : ""}`}
              onClick={() => switchMode("llm")}
              title="LLM"
            >
              <span className="mode-icon">L</span>
              {sidebarOpen && <span className="mode-label">LLM</span>}
            </button>
          </div>
        </div>

        {sidebarOpen && (
          <>
            <button type="button" className="sidebar-item primary" onClick={newChat}>
              <span className="ai-pill">{isMentor ? <MentorMark size={14} /> : <LlmMark size={14} />}</span>
              New chat
            </button>

            {isMentor ? (
              <>
                <div className="sidebar-section-label">Library</div>
                <div className="sidebar-meta">
                  <div className="sidebar-stat">
                    <span>Teaching clips</span>
                    <strong>
                      {sourceSummary ? sourceSummary.youtube.toLocaleString() : health?.chunks ? "…" : "—"}
                    </strong>
                  </div>
                  <div className="sidebar-stat">
                    <span>Books</span>
                    <strong>{sourceSummary ? sourceSummary.books.toLocaleString() : "—"}</strong>
                  </div>
                </div>

                <div className="sidebar-section-label">From the library</div>
                <ul className="sidebar-sources">
                  {(sourceSummary?.top || []).slice(0, 8).map((s) => (
                    <li key={s.source} title={s.source}>
                      <span className="src-dot" />
                      <span className="src-name">{s.source}</span>
                    </li>
                  ))}
                </ul>

                <div className="sidebar-footer">Trained on {figure}&apos;s public teaching.</div>
              </>
            ) : (
              <>
                <div className="sidebar-section-label">Mode</div>
                <div className="sidebar-meta">
                  <div className="sidebar-stat">
                    <span>Chat</span>
                    <strong>Direct LLM</strong>
                  </div>
                  <div className="sidebar-stat">
                    <span>Data</span>
                    <strong>None</strong>
                  </div>
                </div>
                <div className="sidebar-footer">Plain LLM chat — no mentor knowledge base.</div>
              </>
            )}
          </>
        )}
      </aside>

      <div className="notion-main">
        <header className="notion-topbar">
          <div className="topbar-left">
            {!sidebarOpen && (
              <button
                type="button"
                className="icon-btn"
                onClick={() => setSidebarOpen(true)}
                aria-label="Open sidebar"
              >
                ☰
              </button>
            )}
            <div className="topbar-title">
              {isMentor ? <MentorMark size={18} /> : <LlmMark size={18} />}
              <span>{isMentor ? "Mentor" : "LLM"}</span>
            </div>
          </div>
          {isMentor && (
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
          )}
        </header>

        <div className={`notion-body ${panelOpen && isMentor ? "with-panel" : ""}`}>
          <section className="notion-chat">
            {empty ? (
              <div className="notion-empty">
                <div className="empty-face">
                  {isMentor ? <MentorMark size={40} /> : <LlmMark size={40} />}
                </div>
                <h1>{isMentor ? "What's the constraint?" : "What do you want to work on?"}</h1>
                <p className="empty-sub">
                  {isMentor
                    ? "Talk through offers, leads, money, sales, or growth — like a session with a sharp business mentor."
                    : "Chat directly with the LLM — no mentor knowledge base, just a clean conversation."}
                </p>
                <div className="suggestion-grid">
                  {starters.map((s) => (
                    <button key={s} type="button" className="suggestion" onClick={() => ask(s)}>
                      {s}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              <div className="notion-thread">
                {messages.map((m) => {
                  const sourceCount = m.meta?.retrieved_sources?.length || 0;
                  return (
                    <article key={m.id} className={`msg ${m.role}`}>
                      {m.role === "assistant" && (
                        <div className="msg-avatar">
                          {isMentor ? <MentorMark size={22} /> : <LlmMark size={22} />}
                        </div>
                      )}
                      <div className="msg-content">
                        {m.role === "assistant" && (
                          <div className="msg-author">{isMentor ? "Mentor" : "LLM"}</div>
                        )}
                        <div className="msg-text">{formatAnswer(m.content, isMentor)}</div>
                        {isMentor && m.meta && (
                          <div className="msg-meta">
                            <span className="status-chip muted">
                              {(m.meta.confidence * 100).toFixed(0)}% confidence
                            </span>
                          </div>
                        )}
                        {isMentor && m.role === "assistant" && sourceCount > 0 && (
                          <button
                            type="button"
                            className="sources-inline"
                            onClick={() => openSources(m.meta?.retrieved_sources || [])}
                          >
                            View {sourceCount} source{sourceCount === 1 ? "" : "s"}
                          </button>
                        )}
                      </div>
                    </article>
                  );
                })}
                {loading && (
                  <article className="msg assistant">
                    <div className="msg-avatar">
                      {isMentor ? <MentorMark size={22} /> : <LlmMark size={22} />}
                    </div>
                    <div className="msg-content">
                      <div className="msg-author">{isMentor ? "Mentor" : "LLM"}</div>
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
                  placeholder={isMentor ? "Ask your mentor…" : "Message the LLM…"}
                  rows={1}
                  onKeyDown={(e) => {
                    if (e.key === "Enter" && !e.shiftKey) {
                      e.preventDefault();
                      ask(input);
                    }
                  }}
                />
                <div className="composer-bar">
                  <span className="composer-hint">Enter to send</span>
                  <button
                    type="submit"
                    className="send-btn"
                    disabled={loading || !input.trim()}
                    aria-label="Send"
                  >
                    <IconSend />
                  </button>
                </div>
              </form>
              <p className="composer-disclaimer">
                {isMentor
                  ? `Mentorship inspired by ${figure}'s public frameworks — not the person.`
                  : "Direct LLM chat — answers are not grounded in the mentor knowledge base."}
              </p>
            </div>
          </section>

          {isMentor && panelOpen && (
            <aside className="notion-panel">
              <div className="panel-head">
                <h3>Sources</h3>
                <button
                  type="button"
                  className="icon-btn"
                  onClick={() => setPanelOpen(false)}
                  aria-label="Close"
                >
                  <IconClose />
                </button>
              </div>
              <p className="panel-sub">What this answer drew from</p>

              {activeSources.length > 0 ? (
                <div className="panel-list">
                  {activeSources.map((s) => (
                    <div key={s.id} className="panel-card">
                      <div className="panel-card-title">{s.source}</div>
                      {s.chapter_title && <div className="panel-card-meta">{s.chapter_title}</div>}
                      <div className="panel-card-meta">
                        {s.page != null && <span>p.{s.page}</span>}
                        {s.speaker && <span>{s.speaker}</span>}
                      </div>
                      {s.excerpt && <p className="panel-excerpt">{s.excerpt}</p>}
                    </div>
                  ))}
                </div>
              ) : (
                <div className="panel-empty">Ask something — sources show up here when used.</div>
              )}

              {sourceSummary && (
                <div className="panel-corpus">
                  <h4>Library</h4>
                  <div className="panel-stats">
                    <div>
                      <strong>{sourceSummary.total.toLocaleString()}</strong>
                      <span>clips</span>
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
