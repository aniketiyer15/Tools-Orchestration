"use client";

import React, { useEffect, useState } from "react";
import { fetchCohorts } from "@/lib/api";
import type { Cohort, Slide } from "@/lib/api";

interface Props {
  onSelectSlide: (slide: Slide, cohortId?: string) => void;
  selectedSlideId?: string;
}

export default function CohortBrowser({ onSelectSlide, selectedSlideId }: Props) {
  const [cohorts, setCohorts] = useState<Cohort[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [expandedCohorts, setExpandedCohorts] = useState<Set<string>>(
    new Set()
  );
  const [searchQuery, setSearchQuery] = useState("");

  useEffect(() => {
    async function load() {
      setLoading(true);
      setError(null);
      try {
        const data = await fetchCohorts();
        setCohorts(data);
        // Auto-expand first cohort
        if (data.length > 0) {
          setExpandedCohorts(new Set([data[0].id]));
        }
      } catch (err) {
        setError(
          err instanceof Error ? err.message : "Failed to load cohorts"
        );
      } finally {
        setLoading(false);
      }
    }
    load();
  }, []);

  const toggleCohort = (id: string) => {
    setExpandedCohorts((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const filteredCohorts = cohorts
    .map((cohort) => {
      if (!searchQuery) return cohort;
      const q = searchQuery.toLowerCase();
      const matchesCohort = cohort.name.toLowerCase().includes(q);
      const filteredSlides = cohort.slides.filter((s) =>
        s.name.toLowerCase().includes(q)
      );
      if (matchesCohort) return cohort;
      if (filteredSlides.length > 0)
        return { ...cohort, slides: filteredSlides };
      return null;
    })
    .filter(Boolean) as Cohort[];

  return (
    <div className="flex flex-col h-full bg-card border-r border-border">
      {/* Header */}
      <div className="p-3 border-b border-border">
        <h3 className="text-sm font-semibold mb-2">Cohorts</h3>
        <input
          type="text"
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          placeholder="Search slides..."
          className="w-full px-3 py-1.5 text-sm rounded-lg border border-border bg-background placeholder:text-muted-foreground focus:outline-none focus:ring-2 focus:ring-ring"
        />
      </div>

      {/* Content */}
      <div className="flex-1 overflow-y-auto p-2">
        {loading && (
          <div className="flex items-center justify-center py-8">
            <div className="w-6 h-6 rounded-full border-2 border-primary border-t-transparent animate-spin" />
          </div>
        )}

        {error && (
          <div className="text-center py-8 px-3">
            <p className="text-sm text-destructive mb-2">{error}</p>
            <button
              onClick={() => window.location.reload()}
              className="text-xs px-3 py-1 rounded bg-accent hover:bg-accent/80 transition-colors"
            >
              Retry
            </button>
          </div>
        )}

        {!loading && !error && filteredCohorts.length === 0 && (
          <div className="text-center py-8 text-sm text-muted-foreground">
            {searchQuery ? "No matching slides" : "No cohorts available"}
          </div>
        )}

        {filteredCohorts.map((cohort) => {
          const isExpanded = expandedCohorts.has(cohort.id);
          return (
            <div key={cohort.id} className="mb-1">
              {/* Cohort header */}
              <button
                onClick={() => toggleCohort(cohort.id)}
                className="w-full flex items-center justify-between px-2 py-2 rounded-lg hover:bg-accent/50 transition-colors text-left"
              >
                <div className="flex items-center gap-2 min-w-0">
                  <svg
                    className={`w-4 h-4 flex-shrink-0 transition-transform ${isExpanded ? "rotate-90" : ""}`}
                    fill="none"
                    stroke="currentColor"
                    viewBox="0 0 24 24"
                  >
                    <path
                      strokeLinecap="round"
                      strokeLinejoin="round"
                      strokeWidth={2}
                      d="M9 5l7 7-7 7"
                    />
                  </svg>
                  <div className="min-w-0">
                    <p className="text-sm font-medium truncate">
                      {cohort.name}
                    </p>
                    <p className="text-xs text-muted-foreground">
                      {cohort.slides.length} slide
                      {cohort.slides.length !== 1 ? "s" : ""}
                    </p>
                  </div>
                </div>
              </button>

              {/* Slides list */}
              {isExpanded && (
                <div className="ml-4 mt-1 space-y-0.5">
                  {cohort.slides.map((slide) => {
                    const isSelected = slide.id === selectedSlideId;
                    return (
                      <button
                        key={slide.id}
                        onClick={() => onSelectSlide(slide, cohort.id)}
                        className={`w-full flex items-center gap-2 px-3 py-2 rounded-lg text-left text-sm transition-colors ${
                          isSelected
                            ? "bg-primary/10 text-primary border border-primary/20"
                            : "hover:bg-accent/50 text-foreground"
                        }`}
                      >
                        {/* Thumbnail or icon */}
                        {slide.thumbnail_url ? (
                          <img
                            src={slide.thumbnail_url}
                            alt=""
                            className="w-8 h-8 rounded object-cover flex-shrink-0"
                          />
                        ) : (
                          <div className="w-8 h-8 rounded bg-accent flex items-center justify-center flex-shrink-0">
                            <svg
                              className="w-4 h-4 text-muted-foreground"
                              fill="none"
                              stroke="currentColor"
                              viewBox="0 0 24 24"
                            >
                              <path
                                strokeLinecap="round"
                                strokeLinejoin="round"
                                strokeWidth={2}
                                d="M4 16l4.586-4.586a2 2 0 012.828 0L16 16m-2-2l1.586-1.586a2 2 0 012.828 0L20 14m-6-6h.01M6 20h12a2 2 0 002-2V6a2 2 0 00-2-2H6a2 2 0 00-2 2v12a2 2 0 002 2z"
                              />
                            </svg>
                          </div>
                        )}
                        <span className="truncate">{slide.name}</span>
                      </button>
                    );
                  })}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
