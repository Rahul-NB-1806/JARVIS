# JARVIS — Locally Operated Multi-Agent Personal Assistant

> **Just A Rather Very Intelligent System**  
> An autonomous, private, local-first multi-agent AI assistant powered by a dedicated Qwen 2.5 3B Supervisor running entirely on consumer hardware.

---

## 1. Project Vision & Architecture

JARVIS is local-first: Qwen reasoning runs through local Ollama. Web research uses Tavily, and configuring `JEV_API_KEY` sends the user message and conversation context to the external JEV routing service. Leave that key unset to keep intent routing local. Offline operation is available for workflows that do not require external search.

### Core Architectural Principle: Closed-Loop Supervision
Unlike naive AI frameworks that expose individual agent outputs directly to the user, JARVIS enforces a strict hierarchical supervisor topology:

```
                  ┌──────────────┐
                  │     USER     │
                  └──────┬───────┘
                         │ 1. Natural Language Request
                         ▼
                  ┌──────────────┐
                  │    JARVIS    │
                  └──────┬───────┘
                         │ 2. Contextual Routing
                         ▼
            ┌──────────────────────────┐
            │   BRAIN / SUPERVISOR     │◄─────────────┐
            │       (qwen2.5:3b)       │              │
            └────────────┬─────────────┘              │
                         │ 3. Structured DAG Plan     │
                         ▼                            │
            ┌──────────────────────────┐              │
            │      TASK EXECUTOR       │              │
            └────────────┬─────────────┘              │
                         │ 4. Scheduled Delegation    │
                         ▼                            │
 ┌──────────────────────────────────────────────────┐ │
 │                SPECIALIZED AGENTS                │ │
 │  ┌──────────────┐ ┌──────────────┐ ┌───────────┐ │ │
 │  │   Research   │ │ File Handler │ │  Coding*  │ │ │
 │  │    Agent     │ │    Agent     │ │   Agent   │ │ │
 │  └──────────────┘ └──────────────┘ └───────────┘ │ │
 │  ┌──────────────┐ ┌──────────────┐               │ │
 │  │  Computer*   │ │    Phone*    │  *Phase 2/3   │ │
 │  │    Agent     │ │    Agent     │    Roadmap    │ │
 │  └──────────────┘ └──────────────┘               │ │
 └───────────────────────┬──────────────────────────┘ │
                         │ 5. Raw Structured Results  │
                         └────────────────────────────┘
                         │
                         ▼
            ┌──────────────────────────┐
            │     RESULT EVALUATOR     │
            │   (Grounding/Synthesis)  │
            └────────────┬─────────────┘
                         │ 6. Grounded Final Response
                         ▼
                  ┌──────────────┐
                  │     USER     │
                  └──────────────┘
```

### Supervisory Responsibilities of the Brain
1. **Intent Interpretation**: Translates conversational or ambiguous user prompts into actionable intents.
2. **Task Decomposition**: Breaks complex multi-step goals into a Directed Acyclic Graph (DAG) of discrete tasks.
3. **Agent Delegation**: Assigns subtasks strictly to domain-specialized agents.
4. **Execution Supervision**: Dispatches tasks through a priority-aware model scheduler.
5. **Result Evaluation & Synthesis**: Inspects raw agent outputs, verifies sufficiency, detects errors, and synthesizes a single, cohesive, grounded response for the user.
6. **No Direct Agent Exposure**: Specialized agents cannot communicate directly with the end user.

---

## 2. Permanent LLM & Hardware Specification

JARVIS is permanently calibrated and optimized for execution on local consumer laptop GPUs:

| Attribute | Specification |
|---|---|
| **Primary GPU** | NVIDIA GeForce RTX 3050 Laptop GPU (6,144 MB VRAM) |
| **System RAM** | 16 GB DDR4/DDR5 |
| **LLM Runtime** | [Ollama](https://ollama.com/) (Local REST API on `localhost:11434`) |
| **Supervisor Brain Model** | **`qwen2.5:3b`** *(Permanent, Non-Negotiable)* |
| **Deep Research Model** | **`deepresearcher:latest`** |
| **Vector Embedding Model**| **`nomic-embed-text:latest`** |

### The 6 GB VRAM Challenge & The Model Scheduler
On a 6 GB VRAM GPU, models cannot safely run in parallel without triggering severe CUDA Out-of-Memory (OOM) errors or spilling weights into system RAM (causing a 10x–30x drop in token generation speed):
- `qwen2.5:3b`: ~2.25 GB VRAM footprint
- `deepresearcher:latest`: ~5.20 GB VRAM footprint
- Combined concurrent footprint: ~7.45 GB (exceeds physical 6 GB limit)

**Solution (`jarvis/common/model_scheduler.py`):**
A thread-safe, priority-queued **Model Scheduler** arbitrates access to the GPU:
- **Priority 10 (`CRITICAL_SUPERVISOR`)**: Intent classification and fast-path conversational routing.
- **Priority 20 (`HIGH_SUPERVISOR`)**: DAG task planning and result evaluation synthesis.
- **Priority 30 (`STANDARD_AGENT`)**: Specialized agent research tasks (`deepresearcher:latest`).
- **Priority 40 (`BACKGROUND_EMBEDDING`)**: Asynchronous vector embedding (`nomic-embed-text:latest`).
- **Warm Keep-Alive**: `qwen2.5:3b` uses `keep_alive: "10m"` to remain hot in VRAM during dialogue. When a heavy research task is granted access, weights are cleanly transitioned without memory thrashing.

---

## 3. Specialized Agents

| Agent | Module | Status | Capabilities |
|---|---|---|---|
| **Research Agent** | `jarvis/agents/research/` | **ACTIVE** | Web search (DuckDuckGo, SearXNG), deep research scraping, multi-source synthesis, research report generation with source attribution. |
| **File Handling Agent** | `jarvis/agents/file/` | **ACTIVE** | Sandboxed document read/write/edit/delete, PDF & plain text parsing, markdown manipulation, directory organization, safety deletion guards. |
| **Coding Agent** | `jarvis/agents/coding/` | *Roadmap (Phase 2)* | Codebase exploration, syntax validation, AST inspection, test runner execution, patch application. *(Honest stub in Phase 1)* |
| **Computer Agent** | `jarvis/agents/computer/` | *Roadmap (Phase 3)* | Desktop automation, keyboard/mouse actions, active window control, shell execution under user consent. *(Honest stub in Phase 1)* |
| **Phone Agent** | `jarvis/agents/phone/` | *Roadmap (Phase 3)* | Smartphone interaction via KDE Connect / ADB gateway, SMS/call notifications, battery monitoring. *(Honest stub in Phase 1)* |

---

## 4. Core Subsystems

### A. Brain Subsystem (`jarvis/brain/`)
- **`JarvisBrain` (`brain.py`)**: The central coordinator connecting memory, routing, planning, execution, and evaluation.
- **`DecisionRouter` (`decision_router.py`)**: Hybrid router featuring keyword fast-paths (voice commands, greetings) and semantic classification using `qwen2.5:3b`.
- **`BrainPlanner` (`planner.py`)**: Generates structured JSON task DAGs for single or compound multi-agent workflows with automatic JSON syntax self-repair.
- **`BrainExecutor` (`executor.py`)**: Manages task lifecycle, delegates to specialized agents via `ModelScheduler`, and returns structured `AgentResponse` objects.
- **`ResultEvaluator` (`evaluator.py`)**: Grounds raw agent outputs into clean natural language using the conversation context and `qwen2.5:3b`.
- **`OllamaBrainLLM` (`brain_llm.py`)**: Handles Ollama REST calls, distinguishes HTTP 404 missing model errors from network timeouts, and applies context parameters.

### B. Memory Subsystem (`jarvis/memory/` & `jarvis/brain/memory.py`)
- **Short-Term Memory Buffer**: In-memory FIFO queue preserving recent turns for conversational continuity.
- **Working Memory**: Dynamic scratchpad tracking active goals, intermediate agent outputs, and step dependencies.
- **Long-Term Memory**: Authoritative SQLite database (`memory.db`) storing:
  - User preferences and factual assertions.
  - Conversation histories with timestamps and metadata.
  - Semantic vector embeddings generated by `nomic-embed-text:latest` for cosine-similarity retrieval.

### C. Communication Subsystem (`jarvis/communication/`)
- **Voice-to-Text (`voice_to_text.py`)**: Offline speech recognition via local Whisper or Vosk engines.
- **Text-to-Speech (`text_to_speech.py`)**: Natural vocal synthesis via `pyttsx3` or `edge-tts`.
- **Unified Interface (`communication.py`)**: Clean abstraction bridging audio I/O with the supervisor.

### D. API & Control Center (`jarvis/api/` & `jarvis/control_center/`)
- **FastAPI Server (`jarvis/api/server.py`)**: Exposes REST endpoints for chat, health, task status, and memory management. WebSocket streaming is on the roadmap and is not currently implemented.
- **Control Center**: Web-based frontend dashboard displaying real-time agent execution states, GPU scheduler load, and memory tables.

---

## 5. Codebase Directory Structure

```
Jarvis/
├── jarvis/
│   ├── main.py                     # Main application entry point (CLI)
│   ├── common/
│   │   ├── config.py               # Centralized configuration & model defaults
│   │   ├── models.py               # Core Pydantic models & Enums (TargetAgent, IntentCategory)
│   │   ├── model_scheduler.py      # GPU VRAM priority arbiter & scheduler
│   │   ├── events.py               # Internal Pub/Sub event bus
│   │   └── logger.py               # Structured application logging
│   ├── brain/
│   │   ├── brain.py                # JarvisBrain supervisor class
│   │   ├── brain_llm.py            # Ollama Brain LLM client & diagnostics
│   │   ├── decision_router.py      # Semantic & fast-path intent classifier
│   │   ├── planner.py              # Multi-agent DAG task planner
│   │   ├── executor.py             # Agent execution coordinator
│   │   ├── evaluator.py            # Grounded result synthesizer
│   │   └── memory.py               # Brain system memory interface
│   ├── agents/
│   │   ├── research/               # Research Agent implementation
│   │   │   ├── agent.py            # Main ResearchAgent
│   │   │   ├── search.py           # DuckDuckGo & search providers
│   │   │   └── scraper.py          # Web scraper & markdown extractor
│   │   ├── file/                   # File Handling Agent implementation
│   │   │   ├── file_agent.py       # Main FileAgent
│   │   │   └── tools.py            # File system sandboxed operations
│   │   ├── coding/                 # Coding Agent (Phase 2 stub)
│   │   ├── computer/               # Computer Agent (Phase 3 stub)
│   │   └── phone/                  # Phone Agent (Phase 3 stub)
│   ├── memory/
│   │   ├── db.py                   # SQLite database manager
│   │   ├── service.py              # Long-term memory query service
│   │   └── vector_store.py         # nomic-embed-text semantic search
│   ├── communication/
│   │   ├── communication.py        # Audio pipeline bridge
│   │   ├── voice_to_text.py        # Whisper / Vosk STT engine
│   │   └── text_to_speech.py       # Pyttsx3 / Edge-TTS engine
│   ├── api/
│   │   └── server.py               # FastAPI REST & WebSocket server
│   ├── control_center/             # Monitoring Dashboard (Backend + Frontend)
│   └── tests/
│       ├── brain/                  # Brain, router, memory & timeout test suite (132 tests)
│       ├── file/                   # File Agent test suite (38 tests)
│       ├── api/                    # API server & security test suite (19 tests)
│       └── research/               # Research Agent test suite (15 tests)
├── .env.example                    # Environment variable template
├── requirements.txt                # Python project dependencies
└── README.md                       # Complete Project Documentation (This File)
```

---

## 6. Setup & Installation Guide

### Prerequisites
1. **Windows 10/11, Linux, or macOS**.
2. **Python 3.10+** (Python 3.11 recommended).
3. **Ollama** installed and running locally ([Download Ollama](https://ollama.com)).
4. **NVIDIA GPU Drivers** with CUDA support (for GPU acceleration on RTX 3050).

### Step 1: Clone & Create Virtual Environment
```bash
git clone <repo-url> Jarvis
cd Jarvis
python -m venv venv

# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1

# On Linux/macOS:
source venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r jarvis/requirements.txt
```

### Step 3: Pull Required Local Ollama Models
Ensure Ollama is running (`ollama serve`), then pull the designated models:
```bash
# 1. Main Supervisor Brain Model (~2.2 GB)
ollama pull qwen2.5:3b

# 2. Specialized Deep Research Model (~5.2 GB)
ollama pull deepresearcher:latest

# 3. Memory Embedding Model (~300 MB)
ollama pull nomic-embed-text:latest
```

### Step 4: Configure Environment Variables
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
Default `.env` configuration:
```ini
# Permanent Supervisor Model
BRAIN_MODEL=qwen2.5:3b

# Specialized Agent Models
RESEARCH_MODEL=deepresearcher:latest
EMBEDDING_MODEL=nomic-embed-text:latest

# Ollama Endpoint
OLLAMA_BASE_URL=http://localhost:11434

# Server Configuration
PORT=8000
HOST=127.0.0.1
DEBUG=false
```

---

## 7. Running JARVIS

### Interactive CLI Mode
Run the conversational assistant directly in your terminal:
```bash
python -m jarvis.main
```
You can converse with Jarvis, request web research, or ask it to read and organize files.

### REST API Server
Launch the FastAPI backend service:
```bash
python -m jarvis.api.server
```
- Interactive API Docs (Swagger UI): `http://localhost:8000/docs`
- Health Endpoint: `http://localhost:8000/api/health`

---

## 8. Verification & Test Suite

Tests include both `unittest` and pytest-style cases. Install pytest, then run the complete backend suite:
```bash
python -m pip install pytest
python -m pytest jarvis/tests
```

The root packaging security tests are included by running `python -m pytest` from the project root. Test counts and results are not hardcoded here; use the current test run output.

---

## 9. Development Phases & Roadmap

### Phase 1: Model Alignment & Core Bug Fixes (COMPLETED)
- [x] Permanently bind Supervisor to `qwen2.5:3b` across all configuration, prompts, and runtimes.
- [x] Eliminate all obsolete `qwen3.5:latest` references and resolve HTTP 404 Ollama diagnostic bugs.
- [x] Fix `TargetAgent` enum divergence (`FILE` vs `FILES`).
- [x] Implement thread-safe, priority-queued `ModelScheduler` for 6 GB VRAM GPU arbitration.
- [x] Build DAG-based `BrainPlanner` with JSON repair and fallback handling.
- [x] Build `ResultEvaluator` to ground agent outputs into unified Supervisor responses.
- [x] Re-architect `JarvisBrain.llm` property propagation for mock injection in test suites.
- [x] Add supervisor, memory, routing, and agent test coverage.

### Phase 2: Memory Consolidation & Multi-Agent Parallelism (UPCOMING)
- [ ] Retire legacy `.jarvis_memory.json` in favor of an authoritative SQLite repository pattern.
- [ ] Implement sliding-window context compression and auto-summarization for `qwen2.5:3b`.
- [ ] Implement parallel DAG task execution for agents with non-overlapping GPU requirements (e.g. File I/O concurrent with Research HTTP requests).
- [ ] Build **Coding Agent** with AST analysis, sandboxed execution, and automated test runners.

### Phase 3: Hardware & Device Autonomy (FUTURE)
- [ ] Build **Computer Agent** for GUI automation and desktop window control.
- [ ] Build **Phone Agent** with KDE Connect / Android ADB communication.
- [ ] Enable streaming response generation from `ResultEvaluator` through WebSockets.

---

## 10. Security & Safety Principles

1. **Sandboxed File Operations**: The File Agent restricts modifications strictly to authorized workspace directories and requires explicit confirmation for destructive actions.
2. **Local Data Isolation**: Zero telemetry, zero external cloud LLM API calls. Your personal documents, memories, and search queries stay on your local machine.
3. **Structured Execution Validation**: Agent commands are never generated via unconstrained bash execution. Every task follows validated Pydantic schemas.

#   J A R V I S  
 