#!/usr/bin/env python3
"""Integration tests for the orchestration pipeline (v2 — fixed SSE parsing)."""

import json
import os
import sys

import httpx
import pytest

BACKEND_URL = os.environ.get("TEST_BACKEND_URL", "http://localhost:8001")
PATCHES_DIR = os.environ.get(
    "TEST_PATCHES_DIR",
    "/storage/home/abc/1/user/scratch/patch_output",
)
TIMEOUT = 120


def send_chat(message: str) -> list[dict]:
    """Send a chat message and collect all SSE events using line-by-line streaming."""
    events = []
    current_event = {}
    
    with httpx.Client(timeout=TIMEOUT) as client:
        with client.stream(
            "POST",
            f"{BACKEND_URL}/api/chat/stream",
            json={"message": message},
            headers={"Accept": "text/event-stream"},
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                line = line.strip()
                if not line:
                    if current_event:
                        events.append(current_event)
                        current_event = {}
                    continue
                if line.startswith("event:"):
                    current_event["event"] = line[6:].strip()
                elif line.startswith("data:"):
                    raw = line[5:].strip()
                    try:
                        current_event["data"] = json.loads(raw)
                    except (json.JSONDecodeError, ValueError):
                        current_event["data"] = raw
            if current_event:
                events.append(current_event)
    return events


def get_event(events, event_type):
    for e in events:
        if e.get("event") == event_type:
            return e
    return None


# ============================================================
# Health Check
# ============================================================

class TestHealthCheck:
    def test_backend_reachable(self):
        r = httpx.get(f"{BACKEND_URL}/docs", timeout=10)
        assert r.status_code == 200

    def test_tools_endpoint(self):
        r = httpx.get(f"{BACKEND_URL}/api/tools", timeout=10)
        assert r.status_code == 200
        data = r.json()
        tools = data.get("tools", data) if isinstance(data, dict) else data
        assert len(tools) >= 14, f"Expected >= 14 tools, got {len(tools)}"


# ============================================================
# Router
# ============================================================

class TestRouter:
    @pytest.mark.parametrize("query,expected_tool", [
        ("run collagen analysis on my patches", "collagen"),
        ("detect mitosis in tumor patches", "mitosis"),
        ("segment nuclei using hovernet", "hovernet"),
        ("extract patches from my WSI slide", "patch_extraction"),
        ("run tumor detection on the patches", "tumor_detection"),
        ("predict spatial transcriptomics from H&E", "path2space"),
        ("predict virtual multiplex IF staining", "miphei_vit"),
        ("extract foundation model features from slides", "trident"),
    ])
    def test_router_selection(self, query, expected_tool):
        events = send_chat(query)
        event_types = [e.get("event") for e in events]
        print(f"Events: {event_types}")
        
        selected = get_event(events, "tools_selected")
        assert selected is not None, f"No tools_selected event for: {query}. Got events: {event_types}"
        tools = selected["data"].get("tools", [])
        assert expected_tool in tools, f"Expected {expected_tool} in {tools}"


# ============================================================
# Planner
# ============================================================

class TestPlanner:
    def test_collagen_params(self):
        events = send_chat(f"run collagen analysis on patches at {PATCHES_DIR}")
        plan = get_event(events, "plan_created")
        assert plan is not None, f"No plan_created event. Events: {[e.get('event') for e in events]}"

    def test_hovernet_params(self):
        events = send_chat(f"run hovernet on patches at {PATCHES_DIR}")
        plan = get_event(events, "plan_created")
        assert plan is not None, f"No plan_created event. Events: {[e.get('event') for e in events]}"

    def test_tumor_detection_with_path(self):
        events = send_chat(f"run tumor detection on patches at {PATCHES_DIR}")
        plan = get_event(events, "plan_created")
        assert plan is not None, f"No plan_created event. Events: {[e.get('event') for e in events]}"


# ============================================================
# Pipeline Flow
# ============================================================

class TestPipelineFlow:
    def test_event_order(self):
        events = send_chat(f"run collagen analysis on patches at {PATCHES_DIR}")
        event_types = [e.get("event") for e in events]
        print(f"Events: {event_types}")

        assert "tools_selected" in event_types, f"Missing tools_selected. Got: {event_types}"
        assert "plan_created" in event_types or "message" in event_types, f"Missing plan/message. Got: {event_types}"

    def test_conversational_fallback(self):
        events = send_chat("what tools are available?")
        assert len(events) > 0, "No events returned"
        event_types = [e.get("event") for e in events]
        assert "message" in event_types or "done" in event_types


if __name__ == "__main__":
    print(f"Backend: {BACKEND_URL}")
    print(f"Patches: {PATCHES_DIR}")
    try:
        r = httpx.get(f"{BACKEND_URL}/docs", timeout=5)
        print(f"Backend: {r.status_code}")
    except Exception as e:
        print(f"Backend NOT reachable: {e}")
        sys.exit(1)
    sys.exit(pytest.main([__file__, "-v", "--tb=short"]))
