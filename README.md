# Multi-Agent Storyboarding for Personalized Short-Video Generation

**COMP 4221: Introduction to NLP — Fall 2026 (HKUST)**  
**Team:** Charles Dupouy · Antoine Lepin · Max Robertson  
**Final Report (LaTeX):** [`Assignment/report.tex`](Assignment/report.tex) ([`references.bib`](Assignment/references.bib)) · **Proposal:** [`docs/proposal.pdf`](docs/proposal.pdf)  
**Live Watch-History Collector:** [https://charlesdupouy.github.io/nlp-multiagent-storyboarding/](https://charlesdupouy.github.io/nlp-multiagent-storyboarding/)

---

## Overview

This repository contains the complete codebase, versioned prompt registry, controlled single-agent baseline, automated `gpt-4o` $AB/BA$ LLM-as-a-judge framework, blind human evaluation packager, and neural video sketch renderer for our COMP 4221 capstone project.

Given a user's YouTube Shorts watch history, a **7-phase sequential blackboard multi-agent pipeline** (hybrid `deepseek-chat` + `deepseek-reasoner` routing) synthesizes a personalized, factually anchored, visually grounded 60-second short-video storyboard and renders it into a narrated MP4 video sketch.

---

## Quick Start & Reproduction (For TAs)

```bash
# 1. Install dependencies (Python 3.10+, ffmpeg required for MP4 rendering)
pip install -r requirements.txt

# 2. Configure API keys (copy template and fill in keys)
cp .env.example .env
# Required for generation: DEEPSEEK_API_KEY, SERPER_API_KEY
# Optional / Evaluation:   OPENAI_API_KEY (for gpt-4o judge), NEWSAPI_KEY

# 3. Run the offline unit test suite (49 tests, zero API calls)
python3 -m unittest discover tests

# 4. Generate a paired Multi-Agent vs. Single-Agent Baseline comparison on example.json
python3 main.py --history data/user_histories/example.json
python3 main.py --history data/user_histories/example.json --baseline

# 5. Render storyboard JSONs into 60s narrated MP4 video sketches (Edge-TTS + subtitles/footer)
python3 storyboard_to_video.py outputs/example/agentic/agentic_storyboard_*.json
python3 storyboard_to_video.py outputs/example/baseline/baseline_storyboard_*.json

# 6. Run the automated AB/BA position-debiased LLM-as-a-Judge
python3 evaluation/llm_judge.py --dry-run          # zero-cost plumbing verification
python3 evaluation/llm_judge.py --preset gpt4o     # reproduces the paper's GPT-4o benchmark
```

> **Privacy Note:** Real participant watch histories (`data/user_histories/*.json`) and rendered participant outputs (`outputs/*`) are excluded from version control via `.gitignore` to protect participant privacy. [`data/user_histories/example.json`](data/user_histories/example.json) is included for full end-to-end reproduction.

---

## Repository Structure

```text
.
├── main.py                              # CLI entry point (--history, --baseline, --config)
├── storyboard_to_video.py               # Renders storyboard JSON -> 60s MP4 sketch (neural TTS + visual footer)
├── requirements.txt                     # Pinned Python dependencies
├── .env.example                         # Environment variable template (API keys)
├── configs/
│   └── config.yaml                      # Model routing (DeepSeek V3/R1), reasoning_effort, pipeline settings
├── prompts/                             # Versioned plain-text prompt registry (12 .txt files)
│   ├── profiler_r1_macro.txt            # Phase 1A: Macro clustering & transcript video selection
│   ├── profiler_r2_synthesis.txt        # Phase 1B: Fine-grained UserProfile synthesis
│   ├── writers_room.txt                 # Phase 2: 3 orthogonal candidate pitches
│   ├── director.txt                     # Phase 3: Showrunner critique, selection & directorial notes
│   ├── news_targeted_research.txt       # Phase 4: Domain-targeted research queries ([news]/[encyclopedia]/[technical])
│   ├── news_brainstorm.txt              # Phase 4: Fallback query generator
│   ├── scriptwriter_draft.txt           # Phase 5: Initial 5-6 scene 60s narrative draft
│   ├── image_query.txt                  # Phase 6: Concrete physical stock-query generation
│   ├── art_director_selection.txt       # Phase 6: 4-candidate semantic photo re-ranking
│   ├── scriptwriter_refine.txt          # Phase 7: Visually grounded narrative refinement
│   ├── baseline.txt                     # Neutral capability-matched single-agent baseline prompt
│   └── judge.txt                        # Standalone single-storyboard reference rubric
├── src/
│   ├── orchestrator.py                  # Coordinates the 7-phase sequential blackboard loop
│   ├── core/
│   │   ├── state.py                     # SharedState blackboard (UserProfile, Storyboard, token/cost audit)
│   │   └── llm_client.py                # Unified OpenAI-compatible client, headroom & JSON extraction
│   ├── agents/                          # Autonomous phase agents (plus backward-compatible shims)
│   │   ├── base_agent.py
│   │   ├── profiler_agent.py            # Phase 1
│   │   ├── writers_room_agent.py        # Phase 2
│   │   ├── director_agent.py            # Phase 3
│   │   ├── knowledge_retriever_agent.py # Phase 4
│   │   ├── scriptwriter_agent.py        # Phase 5 & 7
│   │   └── art_director_agent.py        # Phase 6
│   └── tools/                           # External APIs & ingestion helpers
│       ├── youtube_tool.py              # YouTube spoken transcripts & oEmbed metadata
│       ├── knowledge_tool.py            # Tri-tier search (Serper Web + MediaWiki + NewsAPI + LLM fallback)
│       ├── image_tool.py                # Serper Google Images search, query sanitization & reachability filter
│       └── import_user_history.py       # History ingestion, oEmbed title resolution & deterministic --split
├── baseline/
│   └── single_agent_baseline.py         # Zero-shot DeepSeek-R1 baseline with naive Top-1 Serper visual parity
├── evaluation/
│   ├── llm_judge.py                     # Automated 5D absolute & AB/BA pairwise judge (gpt-4o / deepseek / sonnet)
│   └── prepare_human_eval.py            # Blind A/B zip packager & CSV unblinding/Wilcoxon statistical analyzer
├── data/
│   └── user_histories/
│       └── example.json                 # Sample watch history for reproduction
├── Assignment/
│   ├── report.tex                       # Final 6-page LaTeX report
│   ├── references.bib                   # Verified BibTeX bibliography
│   ├── main.tex                         # Official course assignment brief
│   └── report_template.tex              # Official LaTeX template
├── docs/
│   ├── proposal.pdf                     # Original project proposal
│   ├── project_tracker.md               # Living research log (decisions, costs, error case studies)
│   ├── index.html & collector.js        # Live GitHub Pages client-side watch-history collector
│   └── human_eval/                      # Bilingual EN/FR participant guides & researcher study protocol
├── tools/
│   ├── benchmark_image_apis.py          # Visual search API benchmark script (Openverse vs. Wikimedia vs. Serper)
│   └── history_collector/               # Source copy of the bookmarklet collector
└── tests/
    ├── test_pipeline.py                 # 49 unit tests (state, tools, agents, baseline, judge, human eval)
    └── test_image_api_benchmark.py      # Unit tests for image API benchmarking utilities
```

---

## System Architecture

```mermaid
flowchart TD
    I["Watch History (30 Shorts)"] --> P1["Phase 1: ProfilerAgent (DeepSeek-V3)<br/>Clustering + YouTube Transcripts"]
    P1 --> WR["Phase 2: WritersRoomAgent (DeepSeek-R1)<br/>3 Orthogonal Candidate Pitches"]
    WR --> DIR["Phase 3: DirectorAgent (DeepSeek-R1)<br/>Critique, Selection & Directorial Notes"]
    DIR --> K["Phase 4: KnowledgeRetrieverAgent (DeepSeek-V3)<br/>Serper Web + Wikipedia + NewsAPI"]
    K --> S1["Phase 5: ScriptwriterAgent Draft (DeepSeek-R1)<br/>5-6 Scene 60s Verbatim Script"]
    S1 --> ART["Phase 6: ArtDirectorAgent (DeepSeek-V3)<br/>Query Cleaning + 4-Cand. Serper Re-Ranking"]
    ART --> S2["Phase 7: ScriptwriterAgent Refine (DeepSeek-R1)<br/>Visually Grounded Final Storyboard"]
```
