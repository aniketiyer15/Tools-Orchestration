"use client";

import React, { useState } from "react";
import dynamic from "next/dynamic";
import CohortBrowser from "@/components/viewer/CohortBrowser";
import type { Slide } from "@/lib/api";

// ssr:false required — OpenSeadragon accesses document/window at import time
const WSIViewer = dynamic(() => import("@/components/viewer/WSIViewer"), {
  ssr: false,
});

type SelectedSlide = Slide & { cohortId: string };

export default function ViewerPage() {
  const [selectedSlide, setSelectedSlide] = useState<SelectedSlide | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);

  const dziUrl = selectedSlide
    ? `/api/viewer/dzi/${selectedSlide.cohortId}/${selectedSlide.id}.dzi`
    : null;

  return (
    <div className="h-[calc(100vh-3rem)] -m-6 flex">
      {/* Mobile sidebar toggle */}
      <button
        onClick={() => setSidebarOpen(!sidebarOpen)}
        className="fixed bottom-4 right-4 z-50 lg:hidden p-3 rounded-full bg-primary text-primary-foreground shadow-lg"
        aria-label="Toggle cohort browser"
      >
        <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
          <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6h16M4 12h16M4 18h16" />
        </svg>
      </button>

      {/* Cohort browser sidebar */}
      <div className={`${sidebarOpen ? "w-72" : "w-0"} transition-all duration-300 overflow-hidden flex-shrink-0`}>
        <CohortBrowser
          onSelectSlide={(slide, cohortId) =>
            setSelectedSlide({ ...slide, cohortId: cohortId || "" })
          }
          selectedSlideId={selectedSlide?.id}
        />
      </div>

      {/* Main viewer area */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Toolbar */}
        <div className="flex items-center justify-between px-4 py-2 border-b border-border bg-card">
          <div className="flex items-center gap-3">
            <button
              onClick={() => setSidebarOpen(!sidebarOpen)}
              className="p-1.5 rounded hover:bg-accent transition-colors"
              aria-label="Toggle sidebar"
            >
              <svg className="w-4 h-4" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M4 6h16M4 12h16M4 18h7" />
              </svg>
            </button>
            <div>
              {selectedSlide ? (
                <>
                  <p className="text-sm font-medium truncate max-w-md">{selectedSlide.name}</p>
                  <p className="text-xs text-muted-foreground">Whole Slide Image</p>
                </>
              ) : (
                <p className="text-sm text-muted-foreground">No slide selected</p>
              )}
            </div>
          </div>

          {selectedSlide && (
            <div className="flex items-center gap-2">
              <button className="text-xs px-3 py-1.5 rounded-lg bg-accent hover:bg-accent/80 transition-colors">
                Annotations
              </button>
              <button className="text-xs px-3 py-1.5 rounded-lg bg-accent hover:bg-accent/80 transition-colors">
                Metadata
              </button>
            </div>
          )}
        </div>

        {/* Viewer — key forces clean remount per slide */}
        <div className="flex-1" style={{ minHeight: 0 }}>
          {dziUrl ? (
            <WSIViewer key={selectedSlide!.id} dziUrl={dziUrl} cohortId={selectedSlide!.cohortId} slideId={selectedSlide!.id} />
          ) : (
            <div className="flex items-center justify-center h-full bg-black/50">
              <p className="text-muted-foreground">Select a slide to view</p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
