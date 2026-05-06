"use client";

import React, { useEffect, useRef, useState } from "react";

interface GeoJSONFeature {
  type: string;
  geometry: { type: string; coordinates: number[][][] };
  properties: Record<string, unknown>;
}

interface ChannelInfo {
  index: number;
  name: string;
  color_rgb: [number, number, number];
  color_hex: string;
}

interface BaseOverlay {
  name: string;
  tool: string;
  visible: boolean;
}

interface GeoJSONOverlay extends BaseOverlay {
  kind: "geojson";
  url: string;
  features: GeoJSONFeature[];
}

interface ChannelState {
  visible: boolean;
  opacity: number;
  // Reference to the OSD TiledImage so we can remove/update it without
  // re-fetching tiles. `any` because OSD has no first-class TS types.
  tiledImage: any | null;
}

interface RasterOverlay extends BaseOverlay {
  kind: "raster";
  ome_path: string;
  width: number;
  height: number;
  tile_size: number;
  dzi_levels: number;
  channels: ChannelInfo[];
  dzi_url_template: string; // contains literal "{channel}"
  channelStates: ChannelState[];
}

type Overlay = GeoJSONOverlay | RasterOverlay;

interface Props {
  dziUrl: string;
  cohortId: string;
  slideId: string;
}

const initOverlay = (raw: any): Overlay => {
  const kind = raw.kind || "geojson";
  if (kind === "raster") {
    return {
      kind: "raster",
      name: raw.name,
      tool: raw.tool,
      visible: false,
      ome_path: raw.ome_path,
      width: raw.width,
      height: raw.height,
      tile_size: raw.tile_size,
      dzi_levels: raw.dzi_levels,
      channels: raw.channels || [],
      dzi_url_template: raw.dzi_url_template,
      channelStates: (raw.channels || []).map(() => ({
        visible: false,
        opacity: 0.7,
        tiledImage: null,
      })),
    };
  }
  return {
    kind: "geojson",
    name: raw.name,
    tool: raw.tool,
    url: raw.url,
    visible: false,
    features: [],
  };
};

export default function WSIViewer({ dziUrl, cohortId, slideId }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const viewerRef = useRef<any>(null);
  const [zoom, setZoom] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [overlays, setOverlays] = useState<Overlay[]>([]);
  const [showPanel, setShowPanel] = useState(false);

  // Fetch available overlays
  useEffect(() => {
    if (!cohortId || !slideId) return;
    fetch(`/api/viewer/overlays/${cohortId}/${slideId}`)
      .then((r) => r.json())
      .then((data) => {
        setOverlays((data.overlays || []).map(initOverlay));
      })
      .catch(() => {});
  }, [cohortId, slideId]);

  // Toggle a GeoJSON overlay (visibility + lazy feature fetch).
  const toggleGeoJSON = (idx: number) => {
    setOverlays((prev) => {
      const next = [...prev];
      const o = next[idx];
      if (o.kind !== "geojson") return prev;
      const updated: GeoJSONOverlay = { ...o, visible: !o.visible };
      next[idx] = updated;
      if (updated.visible && updated.features.length === 0) {
        fetch(updated.url)
          .then((r) => r.json())
          .then((data) => {
            setOverlays((p) => {
              const copy = [...p];
              const cur = copy[idx];
              if (cur.kind !== "geojson") return p;
              copy[idx] = { ...cur, features: data.features || [] };
              return copy;
            });
          });
      }
      return next;
    });
  };

  // Per-channel generation token. Each toggle bumps the token; the
  // addTiledImage success callback compares against the current token to
  // detect rapid ON→OFF cycles. Without this, the in-flight add can
  // resolve after a removeItem and orphan a TiledImage in OSD's world.
  const toggleTokenRef = useRef<Map<string, number>>(new Map());

  const toggleRasterChannel = (overlayIdx: number, channelIdx: number) => {
    const viewer = viewerRef.current;
    if (!viewer) return;

    const tokenKey = `${overlayIdx}:${channelIdx}`;
    const myToken = (toggleTokenRef.current.get(tokenKey) ?? 0) + 1;
    toggleTokenRef.current.set(tokenKey, myToken);

    setOverlays((prev) => {
      const next = [...prev];
      const o = next[overlayIdx];
      if (o.kind !== "raster") return prev;

      const states = [...o.channelStates];
      const cs = { ...states[channelIdx] };

      if (cs.visible) {
        if (cs.tiledImage) {
          try {
            viewer.world.removeItem(cs.tiledImage);
          } catch (e) {
            // already removed (destroy, etc.)
          }
        }
        cs.visible = false;
        cs.tiledImage = null;
      } else {
        const dziUrl = o.dzi_url_template.replace(
          "{channel}",
          String(channelIdx),
        );
        viewer.addTiledImage({
          tileSource: dziUrl,
          opacity: cs.opacity,
          success: (event: any) => {
            // Stale callback (channel toggled off in the meantime, or
            // toggled off-then-on which bumps the token again) — drop
            // the just-added item to keep the world clean.
            if (toggleTokenRef.current.get(tokenKey) !== myToken) {
              try {
                viewer.world.removeItem(event.item);
              } catch (e) {}
              return;
            }
            setOverlays((p) => {
              const copy = [...p];
              const cur = copy[overlayIdx];
              if (cur.kind !== "raster") return p;
              const ss = [...cur.channelStates];
              if (!ss[channelIdx].visible) {
                try {
                  viewer.world.removeItem(event.item);
                } catch (e) {}
                return p;
              }
              ss[channelIdx] = { ...ss[channelIdx], tiledImage: event.item };
              copy[overlayIdx] = { ...cur, channelStates: ss };
              return copy;
            });
          },
        });
        cs.visible = true;
      }
      states[channelIdx] = cs;
      next[overlayIdx] = { ...o, channelStates: states };
      return next;
    });
  };

  const setRasterOpacity = (
    overlayIdx: number,
    channelIdx: number,
    opacity: number,
  ) => {
    setOverlays((prev) => {
      const next = [...prev];
      const o = next[overlayIdx];
      if (o.kind !== "raster") return prev;
      const states = [...o.channelStates];
      const cs = { ...states[channelIdx], opacity };
      if (cs.tiledImage) {
        try {
          cs.tiledImage.setOpacity(opacity);
        } catch (e) {
          // ignore — image may have been removed mid-update
        }
      }
      states[channelIdx] = cs;
      next[overlayIdx] = { ...o, channelStates: states };
      return next;
    });
  };

  // Initialize OpenSeadragon
  useEffect(() => {
    if (!containerRef.current) return;

    let cancelled = false;
    let viewer: any = null;

    import("openseadragon").then((mod) => {
      if (cancelled || !containerRef.current) return;

      const OSD = (mod.default || mod) as any;
      viewer = OSD({
        element: containerRef.current,
        prefixUrl:
          "https://cdn.jsdelivr.net/npm/openseadragon@4.1.1/build/openseadragon/images/",
        showNavigationControl: true,
        showNavigator: true,
        navigatorPosition: "BOTTOM_RIGHT",
        navigatorSizeRatio: 0.15,
        animationTime: 0.3,
        constrainDuringPan: false,
        maxZoomPixelRatio: 40,
        minZoomImageRatio: 0.05,
        visibilityRatio: 0.2,
        zoomPerScroll: 1.4,
        zoomPerClick: 2,
        gestureSettingsMouse: { clickToZoom: true },
        crossOriginPolicy: "Anonymous",
      });

      viewerRef.current = viewer;
      viewer.addHandler("zoom", (e: any) => setZoom(e.zoom || 0));
      viewer.addHandler("open-failed", () => {
        setError("Failed to load slide");
        setLoading(false);
      });
      viewer.addHandler("open", () => setLoading(false));

      // Redraw GeoJSON overlays on viewport change. Raster overlays are
      // tile-served by OSD itself and need no canvas redraw.
      viewer.addHandler("animation", () => drawOverlays());
      viewer.addHandler("animation-finish", () => drawOverlays());
      viewer.addHandler("resize", () => drawOverlays());

      viewer.open(dziUrl);
    });

    return () => {
      cancelled = true;
      if (viewer) {
        viewer.destroy();
        viewer = null;
      }
    };
  }, []); // eslint-disable-line react-hooks/exhaustive-deps

  // Redraw GeoJSON overlays when their visibility or features change.
  useEffect(() => {
    drawOverlays();
  }, [overlays]); // eslint-disable-line react-hooks/exhaustive-deps

  const drawOverlays = () => {
    const viewer = viewerRef.current;
    const canvas = canvasRef.current;
    if (!viewer || !canvas || !viewer.viewport || !viewer.world.getItemCount())
      return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const rect = canvas.parentElement?.getBoundingClientRect();
    if (rect) {
      canvas.width = rect.width;
      canvas.height = rect.height;
    }

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Always project against the base image (index 0 = H&E).
    const tiledImage = viewer.world.getItemAt(0);
    if (!tiledImage) return;

    for (const overlay of overlays) {
      if (overlay.kind !== "geojson") continue;
      if (!overlay.visible || overlay.features.length === 0) continue;

      for (const feature of overlay.features) {
        const props = feature.properties || {};
        const color = String(props.color || "rgba(255, 0, 0, 0.3)");
        const coords = feature.geometry?.coordinates?.[0];
        if (!coords || coords.length < 4) continue;

        const points = coords.map((c: number[]) => {
          const vp = tiledImage.imageToViewportCoordinates(c[0], c[1]);
          return viewer.viewport.viewportToViewerElementCoordinates(vp);
        });

        ctx.beginPath();
        ctx.moveTo(points[0].x, points[0].y);
        for (let i = 1; i < points.length; i++) {
          ctx.lineTo(points[i].x, points[i].y);
        }
        ctx.closePath();

        ctx.fillStyle = color;
        ctx.fill();
        ctx.strokeStyle = color.replace(/[\d.]+\)$/, "0.8)");
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
  };

  const visibleOverlayCount = overlays.filter((o) => {
    if (o.kind === "geojson") return o.visible;
    return o.channelStates.some((c) => c.visible);
  }).length;

  return (
    <div
      style={{
        width: "100%",
        height: "100%",
        minHeight: 400,
        position: "relative",
        background: "#0a0a0a",
      }}
    >
      {loading && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 5,
            pointerEvents: "none",
          }}
        >
          <div style={{ color: "#666", fontSize: 14 }}>Loading slide…</div>
        </div>
      )}

      <div ref={containerRef} style={{ width: "100%", height: "100%" }} />

      <canvas
        ref={canvasRef}
        style={{
          position: "absolute",
          inset: 0,
          pointerEvents: "none",
          zIndex: 5,
        }}
      />

      {zoom > 0 && (
        <div
          style={{
            position: "absolute",
            bottom: 16,
            left: 16,
            padding: "4px 10px",
            background: "rgba(0,0,0,0.75)",
            color: "#fff",
            fontSize: 12,
            borderRadius: 4,
            zIndex: 10,
          }}
        >
          {zoom.toFixed(2)}x
        </div>
      )}

      {overlays.length > 0 && (
        <div
          style={{
            position: "absolute",
            top: 8,
            right: 8,
            zIndex: 20,
            maxHeight: "calc(100% - 16px)",
            display: "flex",
            flexDirection: "column",
          }}
        >
          <button
            onClick={() => setShowPanel(!showPanel)}
            style={{
              padding: "6px 12px",
              background: showPanel ? "rgba(59,130,246,0.8)" : "rgba(0,0,0,0.6)",
              color: "#fff",
              border: "1px solid rgba(255,255,255,0.2)",
              borderRadius: 6,
              fontSize: 12,
              cursor: "pointer",
              alignSelf: "flex-end",
            }}
          >
            Overlays ({visibleOverlayCount}/{overlays.length})
          </button>

          {showPanel && (
            <div
              style={{
                marginTop: 4,
                padding: 8,
                background: "rgba(0,0,0,0.85)",
                border: "1px solid rgba(255,255,255,0.1)",
                borderRadius: 8,
                minWidth: 240,
                maxWidth: 320,
                overflow: "auto",
                color: "#ccc",
                fontSize: 12,
              }}
            >
              {overlays.map((o, i) =>
                o.kind === "geojson" ? (
                  <label
                    key={i}
                    style={{
                      display: "flex",
                      alignItems: "center",
                      gap: 8,
                      padding: "4px 0",
                      cursor: "pointer",
                    }}
                  >
                    <input
                      type="checkbox"
                      checked={o.visible}
                      onChange={() => toggleGeoJSON(i)}
                    />
                    <span>{o.name}</span>
                    <span style={{ color: "#666", marginLeft: "auto" }}>
                      {o.tool}
                    </span>
                  </label>
                ) : (
                  <div
                    key={i}
                    style={{
                      borderTop: "1px solid rgba(255,255,255,0.08)",
                      paddingTop: 6,
                      marginTop: 6,
                    }}
                  >
                    <div
                      style={{
                        fontWeight: 600,
                        color: "#eee",
                        marginBottom: 4,
                      }}
                    >
                      {o.name}
                    </div>
                    {o.channels.map((ch, ci) => {
                      const state = o.channelStates[ci];
                      return (
                        <div
                          key={ci}
                          style={{
                            display: "flex",
                            alignItems: "center",
                            gap: 6,
                            padding: "2px 0",
                          }}
                        >
                          <input
                            type="checkbox"
                            checked={state.visible}
                            onChange={() => toggleRasterChannel(i, ci)}
                          />
                          <span
                            style={{
                              display: "inline-block",
                              width: 10,
                              height: 10,
                              background: ch.color_hex,
                              borderRadius: 2,
                              border: "1px solid rgba(255,255,255,0.2)",
                            }}
                          />
                          <span style={{ minWidth: 70 }}>{ch.name}</span>
                          <input
                            type="range"
                            min={0}
                            max={1}
                            step={0.05}
                            value={state.opacity}
                            disabled={!state.visible}
                            onChange={(e) =>
                              setRasterOpacity(
                                i,
                                ci,
                                parseFloat(e.target.value),
                              )
                            }
                            style={{ flex: 1, opacity: state.visible ? 1 : 0.4 }}
                          />
                        </div>
                      );
                    })}
                  </div>
                ),
              )}
            </div>
          )}
        </div>
      )}

      {error && (
        <div
          style={{
            position: "absolute",
            inset: 0,
            display: "flex",
            alignItems: "center",
            justifyContent: "center",
            zIndex: 10,
          }}
        >
          <div
            style={{
              background: "rgba(100,0,0,0.85)",
              border: "1px solid #f44",
              borderRadius: 8,
              padding: "16px 24px",
              color: "#fcc",
            }}
          >
            {error}
          </div>
        </div>
      )}
    </div>
  );
}
