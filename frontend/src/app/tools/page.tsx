"use client";

import React, { useEffect, useState, useMemo } from "react";
import { fetchTools } from "@/lib/api";
import type { Tool } from "@/lib/api";

function ParamTable({
  title,
  params,
}: {
  title: string;
  params: Record<string, { type: string; description?: string; required?: boolean }>;
}) {
  const entries = Object.entries(params);
  if (entries.length === 0) return null;

  return (
    <div className="mt-3">
      <p className="text-xs font-semibold text-muted-foreground uppercase tracking-wider mb-1.5">
        {title}
      </p>
      <div className="border border-border rounded-lg overflow-hidden">
        <table className="w-full text-xs">
          <thead>
            <tr className="bg-accent/50">
              <th className="text-left px-3 py-1.5 font-medium">Name</th>
              <th className="text-left px-3 py-1.5 font-medium">Type</th>
              <th className="text-left px-3 py-1.5 font-medium hidden sm:table-cell">
                Description
              </th>
            </tr>
          </thead>
          <tbody>
            {entries.map(([name, param]) => (
              <tr key={name} className="border-t border-border">
                <td className="px-3 py-1.5 font-mono">
                  {name}
                  {param.required && (
                    <span className="text-destructive ml-1">*</span>
                  )}
                </td>
                <td className="px-3 py-1.5 text-muted-foreground">
                  {param.type}
                </td>
                <td className="px-3 py-1.5 text-muted-foreground hidden sm:table-cell">
                  {param.description || "--"}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ToolCard({
  tool,
  isExpanded,
  onToggle,
}: {
  tool: Tool;
  isExpanded: boolean;
  onToggle: () => void;
}) {
  return (
    <div className="bg-card border border-border rounded-xl overflow-hidden hover:border-primary/30 transition-colors">
      {/* Header (always visible) */}
      <button
        onClick={onToggle}
        className="w-full text-left px-5 py-4 flex items-start justify-between gap-4"
      >
        <div className="min-w-0 flex-1">
          <div className="flex items-center gap-2 flex-wrap">
            <h3 className="text-sm font-semibold">{tool.name}</h3>
            <span className="text-xs px-2 py-0.5 rounded-full bg-primary/10 text-primary">
              {tool.category || "General"}
            </span>
          </div>
          <p className="text-sm text-muted-foreground mt-1 line-clamp-2">
            {tool.summary}
          </p>
        </div>
        <svg
          className={`w-5 h-5 flex-shrink-0 text-muted-foreground transition-transform ${isExpanded ? "rotate-180" : ""}`}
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

      {/* Expanded detail */}
      {isExpanded && (
        <div className="px-5 pb-4 border-t border-border pt-3">
          {tool.description && (
            <p className="text-sm text-muted-foreground mb-3">
              {tool.description}
            </p>
          )}

          {tool.inputs && Object.keys(tool.inputs).length > 0 && (
            <ParamTable title="Inputs" params={tool.inputs} />
          )}

          {tool.outputs && Object.keys(tool.outputs).length > 0 && (
            <ParamTable title="Outputs" params={tool.outputs} />
          )}

          {(!tool.inputs || Object.keys(tool.inputs).length === 0) &&
            (!tool.outputs || Object.keys(tool.outputs).length === 0) && (
              <p className="text-xs text-muted-foreground italic">
                No input/output parameters defined.
              </p>
            )}
        </div>
      )}
    </div>
  );
}

export default function ToolsPage() {
  const [tools, setTools] = useState<Tool[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [expandedTool, setExpandedTool] = useState<string | null>(null);
  const [search, setSearch] = useState("");
  const [categoryFilter, setCategoryFilter] = useState<string>("all");

  useEffect(() => {
    async function load() {
      setLoading(true);
      try {
        const data = await fetchTools();
        setTools(data);
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Failed to load tools"
        );
      } finally {
        setLoading(false);
      }
    }
    load();
  }, []);

  const categories = useMemo(() => {
    const cats = new Set(tools.map((t) => t.category || "Uncategorized"));
    return ["all", ...Array.from(cats).sort()];
  }, [tools]);

  const filteredTools = useMemo(() => {
    return tools.filter((tool) => {
      const matchesSearch =
        !search ||
        tool.name.toLowerCase().includes(search.toLowerCase()) ||
        tool.summary.toLowerCase().includes(search.toLowerCase()) ||
        (tool.description || "").toLowerCase().includes(search.toLowerCase());

      const matchesCategory =
        categoryFilter === "all" ||
        (tool.category || "Uncategorized") === categoryFilter;

      return matchesSearch && matchesCategory;
    });
  }, [tools, search, categoryFilter]);

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-3xl font-bold">Tools</h1>
        <p className="text-muted-foreground mt-1">
          Browse and explore registered computational pathology tools
        </p>
      </div>

      {/* Filters */}
      <div className="flex flex-col sm:flex-row gap-3">
        <div className="flex-1">
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search tools by name or description..."
            className="w-full px-4 py-2.5 text-sm rounded-xl border border-border bg-background placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-ring"
          />
        </div>
        <select
          value={categoryFilter}
          onChange={(e) => setCategoryFilter(e.target.value)}
          className="px-4 py-2.5 text-sm rounded-xl border border-border bg-background focus:outline-none focus:ring-2 focus:ring-ring"
        >
          {categories.map((cat) => (
            <option key={cat} value={cat}>
              {cat === "all" ? "All Categories" : cat}
            </option>
          ))}
        </select>
      </div>

      {/* Loading */}
      {loading && (
        <div className="flex items-center justify-center py-16">
          <div className="flex flex-col items-center gap-3">
            <div className="w-8 h-8 rounded-full border-2 border-primary border-t-transparent animate-spin" />
            <span className="text-sm text-muted-foreground">
              Loading tools...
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

      {/* Results count */}
      {!loading && !error && (
        <p className="text-sm text-muted-foreground">
          {filteredTools.length} tool{filteredTools.length !== 1 ? "s" : ""}{" "}
          found
          {search && ` matching "${search}"`}
          {categoryFilter !== "all" && ` in ${categoryFilter}`}
        </p>
      )}

      {/* Tool list */}
      {!loading && !error && filteredTools.length === 0 && (
        <div className="text-center py-16 text-muted-foreground">
          <svg
            className="w-12 h-12 mx-auto mb-3 opacity-30"
            fill="none"
            stroke="currentColor"
            viewBox="0 0 24 24"
          >
            <path
              strokeLinecap="round"
              strokeLinejoin="round"
              strokeWidth={2}
              d="M21 21l-6-6m2-5a7 7 0 11-14 0 7 7 0 0114 0z"
            />
          </svg>
          <p className="text-sm">
            {tools.length === 0
              ? "No tools registered. Connect to the backend to see available tools."
              : "No tools match your current filters."}
          </p>
        </div>
      )}

      <div className="space-y-3">
        {filteredTools.map((tool) => (
          <ToolCard
            key={tool.name}
            tool={tool}
            isExpanded={expandedTool === tool.name}
            onToggle={() =>
              setExpandedTool(expandedTool === tool.name ? null : tool.name)
            }
          />
        ))}
      </div>
    </div>
  );
}
