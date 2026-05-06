"use client";

import React, { useEffect, useState } from "react";
import Link from "next/link";
import { fetchTools, fetchPipelines } from "@/lib/api";
import type { Tool, Pipeline } from "@/lib/api";

interface SystemHealth {
  backend: "online" | "offline" | "checking";
  toolCount: number;
  pipelineCount: number;
}

function StatCard({
  title,
  value,
  subtitle,
  icon,
  href,
}: {
  title: string;
  value: string | number;
  subtitle: string;
  icon: React.ReactNode;
  href: string;
}) {
  return (
    <Link href={href}>
      <div className="bg-card border border-border rounded-xl p-6 hover:border-primary/50 transition-all cursor-pointer group">
        <div className="flex items-start justify-between">
          <div>
            <p className="text-sm text-muted-foreground">{title}</p>
            <p className="text-3xl font-bold mt-1">{value}</p>
            <p className="text-xs text-muted-foreground mt-1">{subtitle}</p>
          </div>
          <div className="p-3 rounded-lg bg-primary/10 text-primary group-hover:bg-primary/20 transition-colors">
            {icon}
          </div>
        </div>
      </div>
    </Link>
  );
}

function HealthIndicator({ status }: { status: "online" | "offline" | "checking" }) {
  const colors = {
    online: "bg-green-500",
    offline: "bg-red-500",
    checking: "bg-yellow-500 animate-pulse",
  };
  const labels = {
    online: "Online",
    offline: "Offline",
    checking: "Checking...",
  };

  return (
    <div className="flex items-center gap-2">
      <div className={`w-2.5 h-2.5 rounded-full ${colors[status]}`} />
      <span className="text-sm">{labels[status]}</span>
    </div>
  );
}

export default function DashboardPage() {
  const [tools, setTools] = useState<Tool[]>([]);
  const [pipelines, setPipelines] = useState<Pipeline[]>([]);
  const [health, setHealth] = useState<SystemHealth>({
    backend: "checking",
    toolCount: 0,
    pipelineCount: 0,
  });

  useEffect(() => {
    async function loadData() {
      try {
        const [toolsData, pipelinesData] = await Promise.allSettled([
          fetchTools(),
          fetchPipelines(),
        ]);

        const loadedTools =
          toolsData.status === "fulfilled" ? toolsData.value : [];
        const loadedPipelines =
          pipelinesData.status === "fulfilled" ? pipelinesData.value : [];

        setTools(loadedTools);
        setPipelines(loadedPipelines);
        setHealth({
          backend: "online",
          toolCount: loadedTools.length,
          pipelineCount: loadedPipelines.length,
        });
      } catch {
        setHealth((prev) => ({ ...prev, backend: "offline" }));
      }
    }

    loadData();
  }, []);

  const categories = tools.reduce(
    (acc, tool) => {
      const cat = tool.category || "Uncategorized";
      acc[cat] = (acc[cat] || 0) + 1;
      return acc;
    },
    {} as Record<string, number>
  );

  return (
    <div className="max-w-7xl mx-auto space-y-8">
      {/* Page Header */}
      <div>
        <h1 className="text-3xl font-bold">Dashboard</h1>
        <p className="text-muted-foreground mt-1">
          Computational pathology tool orchestration overview
        </p>
      </div>

      {/* System Health */}
      <div className="bg-card border border-border rounded-xl p-6">
        <h2 className="text-lg font-semibold mb-4">System Health</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div className="flex items-center justify-between p-3 rounded-lg bg-accent/50">
            <span className="text-sm text-muted-foreground">
              Backend API
            </span>
            <HealthIndicator status={health.backend} />
          </div>
          <div className="flex items-center justify-between p-3 rounded-lg bg-accent/50">
            <span className="text-sm text-muted-foreground">
              Tool Registry
            </span>
            <HealthIndicator
              status={health.toolCount > 0 ? "online" : health.backend === "checking" ? "checking" : "offline"}
            />
          </div>
          <div className="flex items-center justify-between p-3 rounded-lg bg-accent/50">
            <span className="text-sm text-muted-foreground">
              Pipeline Engine
            </span>
            <HealthIndicator
              status={health.pipelineCount > 0 ? "online" : health.backend === "checking" ? "checking" : "offline"}
            />
          </div>
        </div>
      </div>

      {/* Stats Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard
          title="Registered Tools"
          value={health.toolCount}
          subtitle="Available for orchestration"
          href="/tools"
          icon={
            <svg
              className="w-6 h-6"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.066 2.573c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.573 1.066c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.066-2.573c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z"
              />
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"
              />
            </svg>
          }
        />
        <StatCard
          title="Pipeline Templates"
          value={health.pipelineCount}
          subtitle="Ready to execute"
          href="/pipelines"
          icon={
            <svg
              className="w-6 h-6"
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
          }
        />
        <StatCard
          title="Categories"
          value={Object.keys(categories).length}
          subtitle="Tool categories"
          href="/tools"
          icon={
            <svg
              className="w-6 h-6"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M7 7h.01M7 3h5c.512 0 1.024.195 1.414.586l7 7a2 2 0 010 2.828l-7 7a2 2 0 01-2.828 0l-7-7A1.994 1.994 0 013 12V7a4 4 0 014-4z"
              />
            </svg>
          }
        />
        <StatCard
          title="Chat"
          value="AI"
          subtitle="Natural language interface"
          href="/chat"
          icon={
            <svg
              className="w-6 h-6"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z"
              />
            </svg>
          }
        />
      </div>

      {/* Recent Tools and Pipelines */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Recent Tools */}
        <div className="bg-card border border-border rounded-xl p-6">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-lg font-semibold">Recent Tools</h2>
            <Link
              href="/tools"
              className="text-sm text-primary hover:underline"
            >
              View all
            </Link>
          </div>
          {tools.length === 0 ? (
            <p className="text-sm text-muted-foreground py-8 text-center">
              {health.backend === "checking"
                ? "Loading tools..."
                : "No tools registered yet. Connect a backend to get started."}
            </p>
          ) : (
            <div className="space-y-3">
              {tools.slice(0, 5).map((tool) => (
                <div
                  key={tool.name}
                  className="flex items-center justify-between p-3 rounded-lg bg-accent/30 hover:bg-accent/50 transition-colors"
                >
                  <div>
                    <p className="text-sm font-medium">{tool.name}</p>
                    <p className="text-xs text-muted-foreground">
                      {tool.summary}
                    </p>
                  </div>
                  <span className="text-xs px-2 py-1 rounded-full bg-primary/10 text-primary">
                    {tool.category || "General"}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Pipeline Templates */}
        <div className="bg-card border border-border rounded-xl p-6">
          <div className="flex items-center justify-between mb-4">
            <h2 className="text-lg font-semibold">Pipeline Templates</h2>
            <Link
              href="/pipelines"
              className="text-sm text-primary hover:underline"
            >
              View all
            </Link>
          </div>
          {pipelines.length === 0 ? (
            <p className="text-sm text-muted-foreground py-8 text-center">
              {health.backend === "checking"
                ? "Loading pipelines..."
                : "No pipelines configured. Create one via Chat or the API."}
            </p>
          ) : (
            <div className="space-y-3">
              {pipelines.slice(0, 5).map((pipeline) => (
                <div
                  key={pipeline.id}
                  className="flex items-center justify-between p-3 rounded-lg bg-accent/30 hover:bg-accent/50 transition-colors"
                >
                  <div>
                    <p className="text-sm font-medium">{pipeline.name}</p>
                    <p className="text-xs text-muted-foreground">
                      {pipeline.steps?.length || 0} steps
                    </p>
                  </div>
                  <span className="text-xs px-2 py-1 rounded-full bg-secondary text-secondary-foreground">
                    {pipeline.status || "template"}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>

      {/* Quick Actions */}
      <div className="bg-card border border-border rounded-xl p-6">
        <h2 className="text-lg font-semibold mb-4">Quick Actions</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          <Link href="/chat">
            <div className="p-4 rounded-lg border border-border hover:border-primary/50 hover:bg-accent/50 transition-all text-center cursor-pointer">
              <svg
                className="w-8 h-8 mx-auto mb-2 text-primary"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M8 12h.01M12 12h.01M16 12h.01M21 12c0 4.418-4.03 8-9 8a9.863 9.863 0 01-4.255-.949L3 20l1.395-3.72C3.512 15.042 3 13.574 3 12c0-4.418 4.03-8 9-8s9 3.582 9 8z"
                />
              </svg>
              <p className="text-sm font-medium">Start Chat</p>
              <p className="text-xs text-muted-foreground mt-1">
                Ask AI to run analyses
              </p>
            </div>
          </Link>
          <Link href="/viewer">
            <div className="p-4 rounded-lg border border-border hover:border-primary/50 hover:bg-accent/50 transition-all text-center cursor-pointer">
              <svg
                className="w-8 h-8 mx-auto mb-2 text-primary"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0zM10 7v3m0 0v3m0-3h3m-3 0H7"
                />
              </svg>
              <p className="text-sm font-medium">Open Viewer</p>
              <p className="text-xs text-muted-foreground mt-1">
                Browse whole slide images
              </p>
            </div>
          </Link>
          <Link href="/tools">
            <div className="p-4 rounded-lg border border-border hover:border-primary/50 hover:bg-accent/50 transition-all text-center cursor-pointer">
              <svg
                className="w-8 h-8 mx-auto mb-2 text-primary"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M12 6V4m0 2a2 2 0 100 4m0-4a2 2 0 110 4m-6 8a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4m6 6v10m6-2a2 2 0 100-4m0 4a2 2 0 110-4m0 4v2m0-6V4"
                />
              </svg>
              <p className="text-sm font-medium">Browse Tools</p>
              <p className="text-xs text-muted-foreground mt-1">
                View registered tools
              </p>
            </div>
          </Link>
          <Link href="/pipelines">
            <div className="p-4 rounded-lg border border-border hover:border-primary/50 hover:bg-accent/50 transition-all text-center cursor-pointer">
              <svg
                className="w-8 h-8 mx-auto mb-2 text-primary"
                fill="none"
                stroke="currentColor"
                viewBox="0 0 24 24"
              >
                <path
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  strokeWidth={2}
                  d="M4 4v5h.582m15.356 2A8.001 8.001 0 004.582 9m0 0H9m11 11v-5h-.581m0 0a8.003 8.003 0 01-15.357-2m15.357 2H15"
                />
              </svg>
              <p className="text-sm font-medium">Run Pipeline</p>
              <p className="text-xs text-muted-foreground mt-1">
                Execute analysis workflows
              </p>
            </div>
          </Link>
        </div>
      </div>
    </div>
  );
}
