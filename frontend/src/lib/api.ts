/* ------------------------------------------------------------------ */
/*  Type definitions                                                  */
/* ------------------------------------------------------------------ */

export interface Tool {
  name: string;
  category: string;
  summary: string;
  description?: string;
  inputs?: Record<string, ToolParam>;
  outputs?: Record<string, ToolParam>;
}

export interface ToolParam {
  type: string;
  description?: string;
  required?: boolean;
  default?: unknown;
}

export interface Pipeline {
  id: string;
  name: string;
  description?: string;
  status?: string;
  steps?: PipelineStep[];
  created_at?: string;
}

export interface PipelineStep {
  id: string;
  name: string;
  tool: string;
  status: "pending" | "running" | "completed" | "failed";
  params?: Record<string, unknown>;
  result?: unknown;
  error?: string;
}

export interface Cohort {
  id: string;
  name: string;
  description?: string;
  slides: Slide[];
}

export interface Slide {
  id: string;
  name: string;
  dzi_url?: string;
  thumbnail_url?: string;
  metadata?: Record<string, unknown>;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant" | "system";
  content: string;
  timestamp: string;
  pipeline_progress?: PipelineStep[];
  attachments?: FileAttachment[];
}

export interface FileAttachment {
  name: string;
  type: string;
  size: number;
  url?: string;
}

export interface ChatRequest {
  message: string;
  attachments?: File[];
  conversation_id?: string;
}

export interface ChatResponse {
  message: ChatMessage;
  conversation_id: string;
}

/* ------------------------------------------------------------------ */
/*  API base URL                                                      */
/* ------------------------------------------------------------------ */

const API_BASE = "/api";

/* ------------------------------------------------------------------ */
/*  Generic helpers                                                   */
/* ------------------------------------------------------------------ */

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE}${path}`;
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json", ...init?.headers },
    ...init,
  });

  if (!res.ok) {
    const text = await res.text().catch(() => "Unknown error");
    throw new Error(`API ${res.status}: ${text}`);
  }

  return res.json() as Promise<T>;
}

/* ------------------------------------------------------------------ */
/*  Tools                                                             */
/* ------------------------------------------------------------------ */

export async function fetchTools(): Promise<Tool[]> {
  const res = await apiFetch<{ tools: Tool[]; total: number }>("/tools");
  return res.tools || [];
}

/* ------------------------------------------------------------------ */
/*  Cohorts                                                           */
/* ------------------------------------------------------------------ */

export async function fetchCohorts(): Promise<Cohort[]> {
  const res = await apiFetch<{ cohorts: { id: string; path: string; exists: boolean }[] }>("/cohorts");
  const cohorts: Cohort[] = [];
  for (const c of res.cohorts || []) {
    try {
      const wsiRes = await apiFetch<{ wsis: { name: string; path: string; size_mb: number }[] }>(
        `/cohorts/${c.id}/wsis`
      );
      cohorts.push({
        id: c.id,
        name: c.id,
        slides: (wsiRes.wsis || []).map((w) => ({
          id: w.path,
          name: w.name,
        })),
      });
    } catch {
      cohorts.push({ id: c.id, name: c.id, slides: [] });
    }
  }
  return cohorts;
}

/* ------------------------------------------------------------------ */
/*  Pipelines                                                         */
/* ------------------------------------------------------------------ */

export async function fetchPipelines(): Promise<Pipeline[]> {
  const res = await apiFetch<{ pipelines: Pipeline[] }>("/pipelines");
  return res.pipelines || [];
}

/* ------------------------------------------------------------------ */
/*  Chat (request/response)                                           */
/* ------------------------------------------------------------------ */

export async function sendChat(
  message: string,
  conversationId?: string,
  attachments?: File[]
): Promise<ChatResponse> {
  if (attachments && attachments.length > 0) {
    const formData = new FormData();
    formData.append("message", message);
    if (conversationId) formData.append("conversation_id", conversationId);
    attachments.forEach((f) => formData.append("attachments", f));

    const res = await fetch(`${API_BASE}/chat`, {
      method: "POST",
      body: formData,
    });

    if (!res.ok) {
      const text = await res.text().catch(() => "Unknown error");
      throw new Error(`API ${res.status}: ${text}`);
    }

    return res.json() as Promise<ChatResponse>;
  }

  return apiFetch<ChatResponse>("/chat", {
    method: "POST",
    body: JSON.stringify({ message, conversation_id: conversationId }),
  });
}

/* ------------------------------------------------------------------ */
/*  Chat (streaming)                                                  */
/* ------------------------------------------------------------------ */

export function streamChat(
  message: string,
  conversationId?: string
): { url: string; body: string } {
  return {
    url: `${API_BASE}/chat/stream`,
    body: JSON.stringify({ message, conversation_id: conversationId }),
  };
}
