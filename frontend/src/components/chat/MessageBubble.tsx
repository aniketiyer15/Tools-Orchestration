"use client";

import React from "react";
import type { ChatMessage } from "@/lib/api";
import PipelineProgress from "./PipelineProgress";

/* ------------------------------------------------------------------ */
/*  Lightweight markdown-ish renderer                                 */
/*  Handles: **bold**, *italic*, `code`, ```code blocks```, newlines, */
/*  and unordered lists (- or *).                                     */
/* ------------------------------------------------------------------ */

function renderMarkdown(text: string): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const lines = text.split("\n");
  let inCodeBlock = false;
  let codeBlockLines: string[] = [];
  let codeBlockLang = "";

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];

    // Toggle fenced code blocks
    if (line.trim().startsWith("```")) {
      if (!inCodeBlock) {
        inCodeBlock = true;
        codeBlockLang = line.trim().slice(3).trim();
        codeBlockLines = [];
        continue;
      } else {
        inCodeBlock = false;
        nodes.push(
          <pre
            key={`cb-${i}`}
            className="bg-black/30 rounded-lg p-3 my-2 overflow-x-auto text-sm font-mono"
          >
            {codeBlockLang && (
              <div className="text-xs text-muted-foreground mb-1">
                {codeBlockLang}
              </div>
            )}
            <code>{codeBlockLines.join("\n")}</code>
          </pre>
        );
        continue;
      }
    }

    if (inCodeBlock) {
      codeBlockLines.push(line);
      continue;
    }

    // Heading lines
    if (line.startsWith("### ")) {
      nodes.push(
        <h3 key={i} className="text-base font-semibold mt-3 mb-1">
          {line.slice(4)}
        </h3>
      );
      continue;
    }
    if (line.startsWith("## ")) {
      nodes.push(
        <h2 key={i} className="text-lg font-semibold mt-3 mb-1">
          {line.slice(3)}
        </h2>
      );
      continue;
    }
    if (line.startsWith("# ")) {
      nodes.push(
        <h1 key={i} className="text-xl font-bold mt-3 mb-1">
          {line.slice(2)}
        </h1>
      );
      continue;
    }

    // Unordered list item
    if (/^[\-\*]\s/.test(line.trim())) {
      nodes.push(
        <div key={i} className="flex gap-2 ml-2">
          <span className="text-muted-foreground select-none">{"--"}</span>
          <span>{renderInline(line.trim().slice(2))}</span>
        </div>
      );
      continue;
    }

    // Empty line
    if (line.trim() === "") {
      nodes.push(<div key={i} className="h-2" />);
      continue;
    }

    // Regular paragraph line
    nodes.push(
      <p key={i} className="leading-relaxed">
        {renderInline(line)}
      </p>
    );
  }

  // If code block was never closed, flush it
  if (inCodeBlock && codeBlockLines.length > 0) {
    nodes.push(
      <pre
        key="cb-end"
        className="bg-black/30 rounded-lg p-3 my-2 overflow-x-auto text-sm font-mono"
      >
        <code>{codeBlockLines.join("\n")}</code>
      </pre>
    );
  }

  return nodes;
}

function renderInline(text: string): React.ReactNode {
  // Process inline formatting: **bold**, *italic*, `code`
  const parts: React.ReactNode[] = [];
  let remaining = text;
  let keyIdx = 0;

  while (remaining.length > 0) {
    // Inline code
    const codeMatch = remaining.match(/^`([^`]+)`/);
    if (codeMatch) {
      parts.push(
        <code
          key={keyIdx++}
          className="bg-black/20 text-pink-300 px-1.5 py-0.5 rounded text-sm font-mono"
        >
          {codeMatch[1]}
        </code>
      );
      remaining = remaining.slice(codeMatch[0].length);
      continue;
    }

    // Bold
    const boldMatch = remaining.match(/^\*\*(.+?)\*\*/);
    if (boldMatch) {
      parts.push(
        <strong key={keyIdx++} className="font-semibold">
          {boldMatch[1]}
        </strong>
      );
      remaining = remaining.slice(boldMatch[0].length);
      continue;
    }

    // Italic
    const italicMatch = remaining.match(/^\*(.+?)\*/);
    if (italicMatch) {
      parts.push(
        <em key={keyIdx++} className="italic">
          {italicMatch[1]}
        </em>
      );
      remaining = remaining.slice(italicMatch[0].length);
      continue;
    }

    // Plain text - consume until next special char
    const nextSpecial = remaining.search(/[`*]/);
    if (nextSpecial === -1) {
      parts.push(remaining);
      break;
    } else if (nextSpecial === 0) {
      // Special char that didn't match a pattern -- consume it literally
      parts.push(remaining[0]);
      remaining = remaining.slice(1);
    } else {
      parts.push(remaining.slice(0, nextSpecial));
      remaining = remaining.slice(nextSpecial);
    }
  }

  return <>{parts}</>;
}

/* ------------------------------------------------------------------ */
/*  MessageBubble component                                           */
/* ------------------------------------------------------------------ */

interface Props {
  message: ChatMessage;
  isStreaming?: boolean;
}

export default function MessageBubble({ message, isStreaming }: Props) {
  const isUser = message.role === "user";

  return (
    <div className={`flex ${isUser ? "justify-end" : "justify-start"} mb-4`}>
      <div
        className={`max-w-[80%] lg:max-w-[70%] ${
          isUser ? "order-1" : "order-1"
        }`}
      >
        {/* Avatar + name */}
        <div
          className={`flex items-center gap-2 mb-1 ${isUser ? "justify-end" : "justify-start"}`}
        >
          <div
            className={`w-6 h-6 rounded-full flex items-center justify-center text-xs font-bold ${
              isUser
                ? "bg-primary text-primary-foreground"
                : "bg-secondary text-secondary-foreground"
            }`}
          >
            {isUser ? "U" : "A"}
          </div>
          <span className="text-xs text-muted-foreground">
            {isUser ? "You" : "Assistant"}
          </span>
          <span className="text-xs text-muted-foreground">
            {formatTime(message.timestamp)}
          </span>
        </div>

        {/* Bubble */}
        <div
          className={`rounded-2xl px-4 py-3 ${
            isUser
              ? "bg-primary text-primary-foreground rounded-tr-md"
              : "bg-card border border-border text-card-foreground rounded-tl-md"
          }`}
        >
          <div className="text-sm space-y-1">
            {renderMarkdown(message.content)}
          </div>

          {/* Streaming indicator */}
          {isStreaming && (
            <div className="streaming-dots mt-2 flex gap-1">
              <span className="w-1.5 h-1.5 rounded-full bg-current inline-block" />
              <span className="w-1.5 h-1.5 rounded-full bg-current inline-block" />
              <span className="w-1.5 h-1.5 rounded-full bg-current inline-block" />
            </div>
          )}
        </div>

        {/* Attachments */}
        {message.attachments && message.attachments.length > 0 && (
          <div className="flex flex-wrap gap-2 mt-2">
            {message.attachments.map((a, idx) => (
              <div
                key={idx}
                className="flex items-center gap-1.5 px-2 py-1 rounded bg-accent text-xs text-muted-foreground"
              >
                <svg
                  className="w-3.5 h-3.5"
                  fill="none"
                  stroke="currentColor"
                  viewBox="0 0 24 24"
                >
                  <path
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    strokeWidth={2}
                    d="M15.172 7l-6.586 6.586a2 2 0 102.828 2.828l6.414-6.586a4 4 0 00-5.656-5.656l-6.415 6.585a6 6 0 108.486 8.486L20.5 13"
                  />
                </svg>
                <span>{a.name}</span>
              </div>
            ))}
          </div>
        )}

        {/* Pipeline progress (for assistant messages that trigger a pipeline) */}
        {message.pipeline_progress && message.pipeline_progress.length > 0 && (
          <div className="mt-3">
            <PipelineProgress steps={message.pipeline_progress} />
          </div>
        )}
      </div>
    </div>
  );
}

function formatTime(ts: string): string {
  try {
    const d = new Date(ts);
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  } catch {
    return "";
  }
}
