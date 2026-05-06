"use client";

import React from "react";
import type { PipelineStep } from "@/lib/api";

interface Props {
  steps: PipelineStep[];
}

function StatusIcon({ status }: { status: PipelineStep["status"] }) {
  switch (status) {
    case "completed":
      return (
        <div className="w-6 h-6 rounded-full bg-green-500/20 border-2 border-green-500 flex items-center justify-center">
          <svg
            className="w-3.5 h-3.5 text-green-500"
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
      );
    case "running":
      return (
        <div className="w-6 h-6 rounded-full bg-blue-500/20 border-2 border-blue-500 flex items-center justify-center">
          <div className="w-3 h-3 rounded-full border-2 border-blue-500 border-t-transparent animate-spin" />
        </div>
      );
    case "failed":
      return (
        <div className="w-6 h-6 rounded-full bg-red-500/20 border-2 border-red-500 flex items-center justify-center">
          <svg
            className="w-3.5 h-3.5 text-red-500"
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
      );
    case "pending":
    default:
      return (
        <div className="w-6 h-6 rounded-full bg-muted border-2 border-muted-foreground/30 flex items-center justify-center">
          <div className="w-2 h-2 rounded-full bg-muted-foreground/30" />
        </div>
      );
  }
}

function statusLabel(status: PipelineStep["status"]): string {
  switch (status) {
    case "completed":
      return "Completed";
    case "running":
      return "Running...";
    case "failed":
      return "Failed";
    case "pending":
    default:
      return "Pending";
  }
}

function statusColor(status: PipelineStep["status"]): string {
  switch (status) {
    case "completed":
      return "text-green-400";
    case "running":
      return "text-blue-400";
    case "failed":
      return "text-red-400";
    case "pending":
    default:
      return "text-muted-foreground";
  }
}

export default function PipelineProgress({ steps }: Props) {
  return (
    <div className="bg-accent/50 rounded-xl p-4 border border-border">
      <div className="flex items-center gap-2 mb-3">
        <svg
          className="w-4 h-4 text-primary"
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
        <span className="text-xs font-semibold uppercase tracking-wider text-muted-foreground">
          Pipeline Progress
        </span>
      </div>

      <div className="relative">
        {steps.map((step, idx) => {
          const isLast = idx === steps.length - 1;

          return (
            <div key={step.id} className="flex gap-3">
              {/* Timeline column */}
              <div className="flex flex-col items-center">
                <StatusIcon status={step.status} />
                {!isLast && (
                  <div
                    className={`w-0.5 flex-1 my-1 ${
                      step.status === "completed"
                        ? "bg-green-500/50"
                        : "bg-border"
                    }`}
                  />
                )}
              </div>

              {/* Content column */}
              <div className={`pb-4 ${isLast ? "pb-0" : ""} flex-1 min-w-0`}>
                <div className="flex items-center justify-between gap-2">
                  <p className="text-sm font-medium truncate">{step.name}</p>
                  <span
                    className={`text-xs flex-shrink-0 ${statusColor(step.status)}`}
                  >
                    {statusLabel(step.status)}
                  </span>
                </div>
                <p className="text-xs text-muted-foreground mt-0.5">
                  Tool: {step.tool}
                </p>
                {step.error && (
                  <p className="text-xs text-red-400 mt-1 bg-red-500/10 rounded px-2 py-1">
                    {step.error}
                  </p>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
