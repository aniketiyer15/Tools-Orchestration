"use client";

import React, { useEffect, useState } from "react";
import { fetchPipelines } from "@/lib/api";
import type { Pipeline } from "@/lib/api";

function statusBadge(status?: string) {
  const normalized = (status || "template").toLowerCase();
  const styles: Record<string, string> = {
    template: "bg-secondary text-secondary-foreground",
    running: "bg-blue-500/20 text-blue-400",
    completed: "bg-green-500/20 text-green-400",
    failed: "bg-red-500/20 text-red-400",
    pending: "bg-yellow-500/20 text-yellow-400",
  };

  return (
    <span
      className={`text-xs px-2.5 py-1 rounded-full font-medium ${styles[normalized] || styles.template}`}
    >
      {normalized.charAt(0).toUpperCase() + normalized.slice(1)}
    </span>
  );
}

function PipelineCard({ pipeline }: { pipeline: Pipeline }) {
  const [expanded, setExpanded] = useState(false);
  const stepCount = pipeline.steps?.length || 0;

  return (
    <div className="bg-card border border-border rounded-xl overflow-hidden hover:border-primary/30 transition-colors">
      {/* Card header */}
      <div className="p-5">
        <div className="flex items-start justify-between gap-3">
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-2 flex-wrap">
              <h3 className="text-base font-semibold">{pipeline.name}</h3>
              {statusBadge(pipeline.status)}
            </div>
            {pipeline.description && (
              <p className="text-sm text-muted-foreground mt-1.5 line-clamp-2">
                {pipeline.description}
              </p>
            )}
          </div>
          <div className="text-right flex-shrink-0">
            <p className="text-2xl font-bold">{stepCount}</p>
            <p className="text-xs text-muted-foreground">
              step{stepCount !== 1 ? "s" : ""}
            </p>
          </div>
        </div>

        {/* Meta info */}
        <div className="flex items-center gap-4 mt-3 text-xs text-muted-foreground">
          {pipeline.created_at && (
            <span>
              Created{" "}
              {new Date(pipeline.created_at).toLocaleDateString(undefined, {
                year: "numeric",
                month: "short",
                day: "numeric",
              })}
            </span>
          )}
          <span>ID: {pipeline.id}</span>
        </div>
      </div>

      {/* Steps (expandable) */}
      {stepCount > 0 && (
        <>
          <button
            onClick={() => setExpanded(!expanded)}
            className="w-full px-5 py-2.5 border-t border-border text-xs text-muted-foreground hover:bg-accent/50 transition-colors flex items-center justify-between"
          >
            <span>
              {expanded ? "Hide" : "Show"} pipeline steps
            </span>
            <svg
              className={`w-4 h-4 transition-transform ${expanded ? "rotate-180" : ""}`}
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M19 9l-7 7-7-7"
              />
            </svg>
          </button>

          {expanded && (
            <div className="px-5 pb-4 border-t border-border pt-3">
              <div className="space-y-2">
                {pipeline.steps!.map((step, idx) => (
                  <div
                    key={step.id}
                    className="flex items-center gap-3 p-2.5 rounded-lg bg-accent/30"
                  >
                    {/* Step number */}
                    <div className="w-7 h-7 rounded-full bg-primary/10 text-primary text-xs font-bold flex items-center justify-center flex-shrink-0">
                      {idx + 1}
                    </div>

                    {/* Step info */}
                    <div className="flex-1 min-w-0">
                      <p className="text-sm font-medium truncate">
                        {step.name}
                      </p>
                      <p className="text-xs text-muted-foreground">
                        Tool: {step.tool}
                      </p>
                    </div>

                    {/* Status */}
                    <div className="flex-shrink-0">
                      {step.status === "completed" && (
                        <div className="w-5 h-5 rounded-full bg-green-500/20 flex items-center justify-center">
                          <svg
                            className="w-3 h-3 text-green-500"
                            fill="none"
                            stroke="currentColor"
                            viewBox="0 0 24 24"
                          >
                            <path
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              strokeWidth={3}
                              d="M5 13l4 4L19 7"
                            />
                          </svg>
                        </div>
                      )}
                      {step.status === "running" && (
                        <div className="w-5 h-5 rounded-full border-2 border-blue-500 border-t-transparent animate-spin" />
                      )}
                      {step.status === "failed" && (
                        <div className="w-5 h-5 rounded-full bg-red-500/20 flex items-center justify-center">
                          <svg
                            className="w-3 h-3 text-red-500"
                            fill="none"
                            stroke="currentColor"
                            viewBox="0 0 24 24"
                          >
                            <path
                              strokeLinecap="round"
                              strokeLinejoin="round"
                              strokeWidth={3}
                              d="M6 18L18 6M6 6l12 12"
                            />
                          </svg>
                        </div>
                      )}
                      {step.status === "pending" && (
                        <div className="w-5 h-5 rounded-full bg-muted border border-muted-foreground/20" />
                      )}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </>
      )}
    </div>
  );
}

export default function PipelinesPage() {
  const [pipelines, setPipelines] = useState<Pipeline[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    async function load() {
      setLoading(true);
      try {
        const data = await fetchPipelines();
        setPipelines(data);
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Failed to load pipelines"
        );
      } finally {
        setLoading(false);
      }
    }
    load();
  }, []);

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      {/* Header */}
      <div className="flex items-start justify-between">
        <div>
          <h1 className="text-3xl font-bold">Pipelines</h1>
          <p className="text-muted-foreground mt-1">
            Analysis pipeline templates and executions
          </p>
        </div>
        <a
          href="/chat"
          className="px-4 py-2 text-sm rounded-xl bg-primary text-primary-foreground hover:bg-primary/90 transition-colors"
        >
          Create via Chat
        </a>
      </div>

      {/* Loading */}
      {loading && (
        <div className="flex items-center justify-center py-16">
          <div className="flex flex-col items-center gap-3">
            <div className="w-8 h-8 rounded-full border-2 border-primary border-t-transparent animate-spin" />
            <span className="text-sm text-muted-foreground">
              Loading pipelines...
            </span>
          </div>
        </div>
      )}

      {/* Error */}
      {error && (
        <div className="bg-destructive/10 border border-destructive/20 text-destructive rounded-xl p-4 text-center">
          <p className="text-sm">{error}</p>
          <p className="text-xs mt-1 text-muted-foreground">
            Make sure the backend is running on localhost:8000
          </p>
        </div>
      )}

      {/* Empty state */}
      {!loading && !error && pipelines.length === 0 && (
        <div className="text-center py-16">
          <div className="w-16 h-16 rounded-2xl bg-primary/10 flex items-center justify-center mx-auto mb-4">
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
                d="M9 17V7m0 10a2 2 0 01-2 2H5a2 2 0 01-2-2V7a2 2 0 012-2h2a2 2 0 012 2m0 10a2 2 0 002 2h2a2 2 0 002-2M9 7a2 2 0 012-2h2a2 2 0 012 2m0 10V7"
              />
            </svg>
          </div>
          <h3 className="text-lg font-semibold mb-2">No pipelines yet</h3>
          <p className="text-muted-foreground text-sm max-w-md mx-auto">
            Pipeline templates define reusable analysis workflows. You can
            create them through the Chat interface or directly via the API.
          </p>
          <a
            href="/chat"
            className="inline-block mt-4 px-4 py-2 text-sm rounded-xl bg-primary text-primary-foreground hover:bg-primary/90 transition-colors"
          >
            Go to Chat
          </a>
        </div>
      )}

      {/* Pipeline grid */}
      {!loading && !error && pipelines.length > 0 && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {pipelines.map((pipeline) => (
            <PipelineCard key={pipeline.id} pipeline={pipeline} />
          ))}
        </div>
      )}
    </div>
  );
}
