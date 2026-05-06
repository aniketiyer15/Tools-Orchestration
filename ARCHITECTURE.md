# Architecture

## System Overview

```mermaid
graph TB
    subgraph Frontend
        UI[Chat UI]
        Viewer[WSI Viewer]
        Dashboard[Dashboard]
    end

    subgraph Backend
        API[API Layer]
        Router[Router]
        Planner[Planner]
        Executor[DAG Executor]
        Registry[Tool Registry]
        Recovery[Recovery Engine]
        Session[Session Memory]
    end

    subgraph Tools
        T1[patch_extraction]
        T2[tumor_detection]
        T3[mitosis]
        T4[tubules]
        T5[hovernet]
        T6[trident]
        T7[path2space]
        T9[miphei_vit]
        TN[... 15 tools]
    end



    UI -- SSE stream --> API
    Viewer -- REST --> API
    API --> Router
    Router --> Planner
    Planner --> Executor
    Executor --> Recovery
    Registry -. discovers .-> Tools
    Router -- L1 index --> Registry
    Planner -- L2 specs --> Registry
    Executor -- python --> Tools
```

---

## Request Flow

```mermaid
sequenceDiagram
    participant U as User
    participant F as Frontend
    participant A as API
    participant R as Router
    participant P as Planner
    participant E as Executor
    participant T as Tool

    U->>F: Describe analysis task
    F->>A: POST /api/chat/stream
    A->>R: select_tools(query)
    R-->>A: selected tool names
    A-->>F: SSE tools_selected
    A->>P: plan(query, tools)
    P-->>A: ExecutionPlan JSON
    A-->>F: SSE plan_created

    loop For each step in DAG
        A->>E: execute(step)
        E->>T: python tool.py
        A-->>F: SSE step_start
        T-->>E: stdout/stderr
        A-->>F: SSE step_completed
    end

    A-->>F: SSE plan_complete + summary
    F->>U: Display results
```

---

## Layered Context Loading

The registry parses each SKILL.md into 3 layers so the LLM only sees what it needs:

| Layer | Content | Tokens/tool | Used by |
|-------|---------|-------------|---------|
| L1: Index | name + summary | ~20 | Router (all tools) |
| L2: Spec | frontmatter + first section | ~100 | Planner (selected only) |
| L3: Full | entire SKILL.md | ~500+ | On-demand |

---

## Tool Plugin Architecture

```mermaid
graph LR
    SK[SKILL.md] --> D[discovery.py]
    D --> V[validation.py]
    V --> L[loader.py]
    L --> RO[Router]
    L --> PL[Planner]
    PL --> EX[Executor]
    EX --> SC[tool script]
```

Adding a tool = drop a folder with SKILL.md + scripts. No backend code changes.

All tools run in a single `.venv` — no conda, no separate environments.

---

## Error Handling and Recovery

```mermaid
flowchart TD
    FAIL[Step Failed] --> CLASSIFY[Classify Error]
    CLASSIFY --> ENV[Environment]
    CLASSIFY --> GPU[Runtime/GPU]
    CLASSIFY --> INPUT[Input]
    CLASSIFY --> LLM[LLM]
    CLASSIFY --> OTHER[Other]

    ENV --> AF1[Auto: create env or pip install]
    GPU --> AF2[Auto: retry CPU or halve batch]
    LLM --> AF3[Auto: wait and retry]
    INPUT --> SUG1[Suggest: check paths]
    OTHER --> SUG2[Suggest: show diagnosis]

    AF1 --> RETRY[Retry Step]
    AF2 --> RETRY
    AF3 --> RETRY
    RETRY --> OK[Success]
    RETRY --> REPORT[Report to User]
    SUG1 --> REPORT
    SUG2 --> REPORT
```

---

## Pipeline DAG Example

Handcrafted feature + spatial transcriptomics pipeline:

```mermaid
graph LR
    PE[patch_extraction] --> TD[tumor_detection]
    PE --> MI[mitosis]
    PE --> TU[tubules]
    PE --> NU[nuclei]
    PE --> CO[collagen]
    PE --> P2S[path2space]
    PE --> MV[miphei_vit]
    TD --> CF[combine_features]
    MI --> CF
    TU --> CF
    NU --> CF
    CO --> CF
    P2S --> CF
    CF --> SA[survival_analysis]
```

---

## Multi-Agent Design

```mermaid
graph TB
    USER[User Query] --> META[Meta-Agent]
    META --> HISTO[Histopathology Agent]
    META --> RADIO[Radiomics Agent - future]
    META --> GENOMIC[Genomics Agent - future]

    subgraph Workspace
        W1[input/]
        W2[output/histopathology/]
        W3[output/radiomics/]
    end

    HISTO --> W2
    RADIO --> W3
```

---

## Directory Map

```
tools-orchestration/
├── backend/src/
│   ├── main.py                 FastAPI entry point
│   ├── config.py               env settings
│   ├── errors.py               error taxonomy
│   ├── recovery.py             auto-fix engine
│   ├── session.py              session memory
│   ├── registry/               tool discovery + layered loading
│   ├── orchestrator/           router, planner, executor
│   ├── executors/              local subprocess execution
│   └── api/routes/             REST + SSE endpoints
│
├── frontend/src/
│   ├── app/                    pages: chat, viewer, tools, pipelines
│   ├── components/             chat, WSI viewer, pipeline progress
│   └── lib/                    API client, SSE helpers
│
├── tools/
│   ├── {tool_name}/SKILL.md    tool definition + scripts
│   └── _shared/                shared utilities
│
├── agents/                     agent configs + prompts
├── requirements.txt            single unified dependency file
└── scripts/
    ├── setup_envs.sh           create .venv (auto-detects Python 3.10+)
    └── create_tool.py          scaffold new tool
```
