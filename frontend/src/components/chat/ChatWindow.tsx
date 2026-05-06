"use client";

import React, { useState, useRef, useEffect, useCallback } from "react";
import type { ChatMessage, PipelineStep } from "@/lib/api";
import { connectSSE, SSEEvent } from "@/lib/sse";
import MessageBubble from "./MessageBubble";
import ChatComposer from "./ChatComposer";

function generateId(): string {
  return Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
}

const STORAGE_KEY = "tools-orchestration-session";

function saveSession(sessionId: string, messages: ChatMessage[]) {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify({ sessionId, messages }));
  } catch {}
}

function loadSession(): { sessionId?: string; messages: ChatMessage[] } | null {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;
    const data = JSON.parse(raw);
    if (data.sessionId && Array.isArray(data.messages)) return data;
  } catch {}
  return null;
}

function clearSession() {
  try { localStorage.removeItem(STORAGE_KEY); } catch {}
}

export default function ChatWindow() {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [isStreaming, setIsStreaming] = useState(false);
  const [conversationId, setConversationId] = useState<string | undefined>();
  const [error, setError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const cancelRef = useRef<(() => void) | null>(null);

  // Restore session from localStorage on mount
  useEffect(() => {
    const saved = loadSession();
    if (saved) {
      setMessages(saved.messages);
      setConversationId(saved.sessionId);
    }
  }, []);

  // Save session to localStorage whenever messages change
  useEffect(() => {
    if (conversationId && messages.length > 0) {
      saveSession(conversationId, messages);
    }
  }, [messages, conversationId]);

  // Auto-scroll when messages change
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const appendAssistantToken = useCallback(
    (token: string) => {
      setMessages((prev) => {
        const last = prev[prev.length - 1];
        if (last && last.role === "assistant" && last.id.endsWith("-stream")) {
          return [
            ...prev.slice(0, -1),
            { ...last, content: last.content + token },
          ];
        }
        return prev;
      });
    },
    []
  );

  const updatePipelineProgress = useCallback(
    (steps: PipelineStep[]) => {
      setMessages((prev) => {
        const last = prev[prev.length - 1];
        if (last && last.role === "assistant") {
          return [
            ...prev.slice(0, -1),
            { ...last, pipeline_progress: steps },
          ];
        }
        return prev;
      });
    },
    []
  );

  const handleSend = useCallback(
    (message: string, attachments: File[]) => {
      if (!message.trim() && attachments.length === 0) return;
      setError(null);

      // Cancel any existing stream
      if (cancelRef.current) {
        cancelRef.current();
        cancelRef.current = null;
      }

      // Add user message
      const userMsg: ChatMessage = {
        id: generateId(),
        role: "user",
        content: message,
        timestamp: new Date().toISOString(),
        attachments: attachments.map((f) => ({
          name: f.name,
          type: f.type,
          size: f.size,
        })),
      };

      // Add placeholder assistant message
      const assistantMsg: ChatMessage = {
        id: generateId() + "-stream",
        role: "assistant",
        content: "",
        timestamp: new Date().toISOString(),
      };

      setMessages((prev) => [...prev, userMsg, assistantMsg]);
      setIsStreaming(true);

      // If there are attachments, use non-streaming endpoint
      if (attachments.length > 0) {
        const formData = new FormData();
        formData.append("message", message);
        if (conversationId)
          formData.append("conversation_id", conversationId);
        attachments.forEach((f) => formData.append("attachments", f));

        fetch("/api/chat", { method: "POST", body: formData })
          .then(async (res) => {
            if (!res.ok) throw new Error(`API error: ${res.status}`);
            return res.json();
          })
          .then((data) => {
            setConversationId(data.conversation_id);
            setMessages((prev) => {
              const withoutPlaceholder = prev.slice(0, -1);
              return [
                ...withoutPlaceholder,
                {
                  ...data.message,
                  id: data.message.id || generateId(),
                  timestamp:
                    data.message.timestamp || new Date().toISOString(),
                },
              ];
            });
          })
          .catch((err) => {
            setError(err.message);
            setMessages((prev) => {
              const withoutPlaceholder = prev.slice(0, -1);
              return [
                ...withoutPlaceholder,
                {
                  ...assistantMsg,
                  id: generateId(),
                  content:
                    "Sorry, I encountered an error processing your request. Please check that the backend is running.",
                },
              ];
            });
          })
          .finally(() => setIsStreaming(false));
        return;
      }

      // Use SSE streaming
      const cancel = connectSSE("/api/chat/stream", {
        method: "POST",
        body: JSON.stringify({
          message,
          conversation_id: conversationId,
        }),
        onEvent(evt: SSEEvent) {
          switch (evt.event) {
            case "token":
              appendAssistantToken(
                typeof evt.json === "object" &&
                  evt.json !== null &&
                  "token" in (evt.json as Record<string, unknown>)
                  ? String(
                      (evt.json as Record<string, unknown>).token
                    )
                  : evt.data
              );
              break;

            case "message":
              // Full or partial message replacement
              if (evt.json && typeof evt.json === "object") {
                const payload = evt.json as Record<string, unknown>;
                if (payload.content) {
                  setMessages((prev) => {
                    const last = prev[prev.length - 1];
                    if (last?.role === "assistant") {
                      return [
                        ...prev.slice(0, -1),
                        {
                          ...last,
                          content: String(payload.content),
                          id: String(payload.id || last.id).replace(
                            "-stream",
                            ""
                          ),
                        },
                      ];
                    }
                    return prev;
                  });
                }
                if (payload.conversation_id) {
                  setConversationId(String(payload.conversation_id));
                }
              }
              break;

            case "pipeline_progress":
              if (Array.isArray(evt.json)) {
                updatePipelineProgress(evt.json as PipelineStep[]);
              } else if (
                evt.json &&
                typeof evt.json === "object" &&
                "steps" in (evt.json as Record<string, unknown>)
              ) {
                updatePipelineProgress(
                  (evt.json as Record<string, unknown>)
                    .steps as PipelineStep[]
                );
              }
              break;

            case "error":
              setError(evt.data);
              break;

            case "session":
              if (
                evt.json &&
                typeof evt.json === "object" &&
                "session_id" in (evt.json as Record<string, unknown>)
              ) {
                setConversationId(
                  String((evt.json as Record<string, unknown>).session_id)
                );
              }
              break;

            case "done":
              // Stream complete
              if (
                evt.json &&
                typeof evt.json === "object" &&
                "conversation_id" in (evt.json as Record<string, unknown>)
              ) {
                setConversationId(
                  String(
                    (evt.json as Record<string, unknown>).conversation_id
                  )
                );
              }
              break;

            case "tools_selected":
            case "plan_created":
            case "step_start":
            case "step_completed":
            case "step_failed":
            case "step_skipped":
            case "plan_start":
            case "plan_complete":
              // Status events — don't render as text
              break;

            case "error":
              // Show error as assistant message
              if (evt.json && typeof evt.json === "object") {
                const errPayload = evt.json as Record<string, unknown>;
                const errMsg = String(errPayload.message || evt.data);
                setMessages((prev) => {
                  const last = prev[prev.length - 1];
                  if (last?.role === "assistant") {
                    return [
                      ...prev.slice(0, -1),
                      { ...last, content: errMsg, id: last.id.replace("-stream", "") },
                    ];
                  }
                  return prev;
                });
              }
              break;

            default:
              break;
          }
        },
        onClose() {
          setIsStreaming(false);
          setMessages((prev) => {
            const last = prev[prev.length - 1];
            if (last?.role === "assistant") {
              return [
                ...prev.slice(0, -1),
                { ...last, id: last.id.replace("-stream", "") },
              ];
            }
            return prev;
          });
        },
        onError(err) {
          setIsStreaming(false);
          setError(err.message);
          setMessages((prev) => {
            const last = prev[prev.length - 1];
            if (last?.role === "assistant" && last.content === "") {
              return [
                ...prev.slice(0, -1),
                {
                  ...last,
                  id: generateId(),
                  content:
                    "Unable to connect to the backend. Please ensure the server is running on port 8001.",
                },
              ];
            }
            return prev;
          });
        },
      });

      cancelRef.current = cancel;
    },
    [conversationId, appendAssistantToken, updatePipelineProgress]
  );

  const handleClearChat = () => {
    if (cancelRef.current) {
      cancelRef.current();
      cancelRef.current = null;
    }
    setMessages([]);
    setConversationId(undefined);
    setIsStreaming(false);
    setError(null);
    clearSession();
  };

  return (
    <div className="flex flex-col h-full">
      {/* Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-border bg-card">
        <div>
          <h2 className="text-sm font-semibold">AI Assistant</h2>
          <p className="text-xs text-muted-foreground">
            Describe your computational pathology analysis task
          </p>
        </div>
        <div className="flex items-center gap-2">
          {isStreaming && (
            <span className="text-xs text-blue-400 flex items-center gap-1">
              <div className="w-2 h-2 rounded-full bg-blue-400 animate-pulse" />
              Thinking...
            </span>
          )}
          <button
            onClick={handleClearChat}
            className="text-xs px-3 py-1.5 rounded-lg text-muted-foreground hover:text-foreground hover:bg-accent transition-colors"
          >
            Clear
          </button>
        </div>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-y-auto p-4">
        {messages.length === 0 ? (
          <div className="flex flex-col items-center justify-center h-full text-center">
            <div className="w-16 h-16 rounded-2xl bg-primary/10 flex items-center justify-center mb-4">
              <svg
                className="w-8 h-8 text-primary"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M19.428 15.428a2 2 0 00-1.022-.547l-2.387-.477a6 6 0 00-3.86.517l-.318.158a6 6 0 01-3.86.517L6.05 15.21a2 2 0 00-1.806.547M8 4h8l-1 1v5.172a2 2 0 00.586 1.414l5 5c1.26 1.26.367 3.414-1.415 3.414H4.828c-1.782 0-2.674-2.154-1.414-3.414l5-5A2 2 0 009 10.172V5L8 4z"
                />
              </svg>
            </div>
            <h3 className="text-lg font-semibold mb-2">
              Tools Orchestration Assistant
            </h3>
            <p className="text-muted-foreground text-sm max-w-md">
              Ask me to run computational pathology tools, build analysis
              pipelines, or process whole slide images. I can orchestrate
              multiple tools together.
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 mt-6 max-w-lg">
              {[
                "Run cell segmentation on slide TCGA-A1-001",
                "Build a pipeline for tissue classification",
                "What tools are available for nuclei detection?",
                "Analyze cohort survival data with KM curves",
              ].map((suggestion) => (
                <button
                  key={suggestion}
                  onClick={() => handleSend(suggestion, [])}
                  className="text-left text-xs p-3 rounded-lg border border-border hover:bg-accent/50 hover:border-primary/30 transition-colors text-muted-foreground"
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        ) : (
          <>
            {messages.map((msg, idx) => (
              <MessageBubble
                key={msg.id}
                message={msg}
                isStreaming={
                  isStreaming &&
                  idx === messages.length - 1 &&
                  msg.role === "assistant"
                }
              />
            ))}
          </>
        )}

        {/* Error banner */}
        {error && (
          <div className="mx-auto max-w-md bg-destructive/10 border border-destructive/20 text-destructive rounded-lg px-4 py-2 text-sm mt-2">
            {error}
          </div>
        )}

        <div ref={bottomRef} />
      </div>

      {/* Composer */}
      <ChatComposer onSend={handleSend} disabled={isStreaming} />
    </div>
  );
}
