# 🏛️ NagarSetu — Multilingual Municipal Complaint Intelligence Engine

**BharatGen Embeddathon 2026 · Techfest, IIT Bombay**

> **Can a municipality take hundreds of citizen complaints written naturally across Indian languages and turn them into a reliable, deduplicated, region-scoped operational picture—without a single LLM?**

**NagarSetu** converts free-text civic grievances across **English, Hindi, Marathi, Hinglish (`hi-en`), and Tamil** (extensible to all 22 Indian languages supported by Param 2 Embedding) into **structured, categorized, deduplicated, priority-scored, and department-routed municipal cases**.

It uses **BharatGen's `param2-embedding` as the sole AI model** inside the product—paired with classical linear algebra (**ABTT-1 isotropy correction**) and deterministic software engineering (**6-gate deduplication, regex duration extraction, rule-based priority scoring, and medoid clustering**).

---

## Table of Contents
1. [Problem & Solution](#1-problem--solution)
2. [System Architecture & Repository Structure](#2-system-architecture--repository-structure)
3. [Core Mathematical & Algorithmic Design](#3-core-mathematical--algorithmic-design)
4. [UI Architecture & Visual Walkthrough](#4-ui-architecture--visual-walkthrough)
5. [Explicit Model-Call Inventory (100% `param2-embedding`)](#5-explicit-model-call-inventory-100-param2-embedding)
6. [Dataset & Hybrid Grounding](#6-dataset--hybrid-grounding)
7. [Evaluation & Mathematical Benchmark](#7-evaluation--mathematical-benchmark)
8. [Run Locally & Offline Judge Mode](#8-run-locally--offline-judge-mode)
9. [Limitations & Credits](#9-limitations--credits)

---

## 1. Problem & Solution

### The Problem
Indian municipal corporations (e.g., BMC, NMMC, CPGRAMS) process thousands of grievances daily across multiple languages, scripts, and channels (mobile apps, web portals, 1916 helplines). Existing workflows break down in four ways:
1. **Language & Script Silos:** Citizens describe urgent civic failures in Marathi, Hindi, Hinglish, or Tamil, whereas municipal search tools and queues rely on formal English keywords.
2. **Broken Category Dropdowns:** Citizens routinely misclassify their own complaints. In our stratified 400-row slice of real BMC monsoon grievances, **117 / 400 records** disagreed between the citizen's selected dropdown and the actual complaint text (e.g., knee-deep flooding filed under *Pothole*).
3. **Cross-Lingual Duplicate Flooding:** When a water pipeline bursts or streetlights fail in a locality, dozens of citizens report the same incident in different languages—creating isolated tickets that mask urgency and clog queues.
4. **Vector-Space Channel Bias (Anisotropy):** Raw embeddings of formal 1916 Helpline logs (`"As per caller..."`, `"Complainant states..."`) separate sharply from informal citizen complaints along the dominant principal component, causing naive cosine deduplication and clustering to split identical issues by channel rather than meaning.

### The Solution
NagarSetu is a **zero-LLM complaint intelligence engine** that preserves every raw citizen report while turning multilingual noise into structured municipal cases:
- **Understands meaning across scripts** via `param2-embedding` (`2048-d` unit vectors).
- **Corrects embedding-space anisotropy** via **ABTT-1** (All-but-the-Top, $k=1$) with zero extra API calls.
- **Routes with abstention and ambiguity awareness** instead of blind argmax classification.
- **Deduplicates conservatively** via 6 precision-first gates (Ward, Exact Region, Category, Subcategory, Fixed 7-Day Window, ABTT-1 Cosine) so unrelated emergencies are never falsely merged.
- **Surfaces actionable regional queues & clustered impact** filtered by **Ward → Exact Region/Locality**, **Unsolved vs. Resolved Status**, **Reporting Period**, and **Priority Flags**—complete with a **Location × Category Concentration Matrix** and **`N Affected` multi-citizen cluster alerts** so officers see how many residents a single issue represents.

---

## 2. System Architecture & Repository Structure

NagarSetu enforces a strict separation between the standalone **Core Intelligence Engine (`engine/`)**, the modular **UI Presentation Package (`ui/`)**, and the thin **Entry Shell (`app.py`)**.

```text
Citizen Complaint (En / Hi / Mr / Hi-En / Ta) + Ward & Region
                        │
                        ▼
       ┌─────────────────────────────────┐
       │ Deterministic Parser (parser.py)│ → Unicode script, language, multilingual duration regex
       └────────────────┬────────────────┘
                        ▼
       ┌─────────────────────────────────┐
       │  Param 2 Embedding (embedder.py)│ → Sole AI model (2048-d, L2-normalized, SHA-256 SQLite cache)
       └────────┬───────────────┬────────┘
                │ Raw Vector    │ ABTT-1 Projected Vector (geometry.py: center − top-1 PC)
                ▼               ▼
 ┌──────────────────────┐   ┌───────────────────────────────────────────────────────────┐
 │ Margin-Aware Router  │   │ Precision-First 6-Gate Deduplicator (deduplicator.py)     │
 │ (router.py)          │   │  • Ward + Canonical Region + Category + Subcategory       │
 │ • 18 centroids       │   │  • Fixed 7-day window (anchored to created_at)            │
 │ • OOD Gate (τ=0.65)  │   │  • ABTT-1 Cosine Gate (τ=0.47) + Running Centroid Update  │
 │ • Margin Gate (0.02) │   └────────────────────────────┬──────────────────────────────┘
 │ • Dept Dict Lookup   │                                │
 └──────────┬───────────┘                                ▼
            │                       ┌─────────────────────────────────────────────┐
            └──────────────────────►│ Deterministic Priority & Medoid Clustering  │
                                    │ (priority.py, clusterer.py, store.py)       │
                                    └────────────────────┬────────────────────────┘
                                                         ▼
                                    ┌─────────────────────────────────────────────┐
                                    │ Modular 4-Workspace Dark Ops UI (app.py+ui/)│
                                    │ Overview │ Command │ Intake │ Performance   │
                                    └─────────────────────────────────────────────┘
```

### Repository Layout
```text
NagarSetu/
├── .streamlit/
│   └── config.toml           # Calibrated Neutral-Graphite dark theme tokens
├── engine/
│   ├── __init__.py           # Public package export (NagarSetuEngine)
│   ├── embedder.py           # Param 2 Embedding API client + SHA-256 SQLite cache + JSONL audit log
│   ├── geometry.py           # ABTT-1 isotropy projector & cone-angle anisotropy diagnostics
│   ├── parser.py             # Deterministic Unicode script/language detector & multilingual duration regex
│   ├── router.py             # 2-level taxonomy centroids + OOD abstention + margin-aware multi-dept gate
│   ├── deduplicator.py       # Canonical Mumbai region aliases + 6-gate matcher + running centroid/medoid
│   ├── priority.py           # Deterministic rule-based priority scorer (Critical/High/Medium/Low)
│   ├── clusterer.py          # Zero-LLM cosine AgglomerativeClustering + medoid headline selector
│   └── store.py              # End-to-end orchestrator + NumPy/JSON persistence + Confirm/Split/Resolve
├── ui/
│   ├── __init__.py           # Public workspace view exports
│   ├── theme.py              # Neutral-Graphite elevation scale, CSS & desaturated WCAG AA/AAA status tokens
│   ├── components.py         # Single-line HTML primitives, KPI strips, cluster banners & dark Plotly theme
│   ├── view_home.py          # Overview landing page (pipeline, dual-geometry summary & workspace launchers)
│   ├── view_command.py       # Officer Command Center (Master-Detail Queue, Clustered Impact Matrix & Search)
│   ├── view_intake.py        # Multilingual Citizen Intake portal, quick scenarios & live case receipt
│   └── view_analytics.py     # Performance & Model Analytics (Benchmarks, 2D PCA Manifold & API Audit Log)
├── data/
│   ├── taxonomy.json         # 6 municipal departments, 18 subcategories, 90 multilingual anchors
│   ├── seed_tickets.json     # 460-ticket hybrid Mumbai dataset (400 BMC CSV + 60 curated multilingual)
│   └── state/                # Pre-computed offline state (tickets, incidents, embeddings.npy, ABTT params, audit & eval)
├── scripts/
│   ├── build_seed_dataset.py # Builds stratified 460-ticket hybrid dataset from complaints.csv
│   └── bootstrap.py          # One-time centroid + ABTT-1 + seed bootstrap script
├── docs/images/              # Application walkthrough screenshots showcased below
├── evaluate.py               # Offline benchmark (Routing, OOD, Raw vs. ABTT-1 sweep, Clustering ARI)
├── app.py                    # Thin Streamlit entry shell, left-rail navigation & engine threshold controls
├── requirements.txt          # Pure classical Python/ML stack (zero LLMs or local neural models)
├── .env.example              # Configuration template for Param 2 API credentials
└── README.md
```

---

## 3. Core Mathematical & Algorithmic Design

### A. Why Two Vector Geometries? (Raw Cosine vs. ABTT-1)
Auditing our 460 L2-normalized `param2-embedding` vectors revealed strong **representation anisotropy**:
- Global mean norm $\Vert{}\boldsymbol{\mu}\Vert{}_2 = 0.8254$ (all vectors sit inside a narrow cone of half-angle $\arccos(0.8254) = 34.37^\circ$, inflating the average pairwise cosine across *unrelated* complaints to $0.6806$).
- The top-1 centered principal component ($\mathbf{p}_1$, `9.5%` variance) captures **reporting channel format** (1916 Helpline templates at $\text{PC1} = +0.227$ vs. citizen text at $\text{PC1} = -0.108$), not civic semantics.

Applying **All-but-the-Top ($k=1$)** (`engine/geometry.py`) removes this nuisance direction via pure linear algebra:
$$\tilde{\mathbf{v}} = \frac{(\mathbf{v} - \boldsymbol{\mu}) - \big((\mathbf{v} - \boldsymbol{\mu}) \cdot \mathbf{p}_1\big)\mathbf{p}_1}{\big\Vert{}(\mathbf{v} - \boldsymbol{\mu}) - \big((\mathbf{v} - \boldsymbol{\mu}) \cdot \mathbf{p}_1\big)\mathbf{p}_1\big\Vert{}_2}$$

- **ABTT-1 space** restores near-isotropy ($\Vert{}\boldsymbol{\mu}\Vert{}_2 = 0.0164$, cone half-angle $89.06^\circ$, mean pairwise cosine $-0.0019$) and is used for **deduplication, cross-lingual search, hotspot clustering, and 2D PCA inspection**.
- **Raw Cosine space** is intentionally retained for **routing and OOD abstention (`τ_min = 0.65`)**, because centering an out-of-domain query (e.g., *"IPL cricket match"*) around the civic mean and re-normalizing would artificially project it onto the civic hypersphere.

### B. Margin-Aware 2-Level Centroid Routing (`engine/router.py`)
Each of the 18 subcategories across 6 municipal departments is represented by the L2-normalized centroid $\hat{\boldsymbol{\mu}}_c$ of 5 multilingual anchors (English, Hindi, Hinglish, Marathi, Tamil). For an incoming complaint $\hat{\mathbf{x}}$ with top-2 similarities $s_1 \ge s_2$:
- **OOD Abstention Gate:** If $s_1 < 0.65$, route to `Unclassified / Manual Triage`.
- **Multi-Department Ambiguity Gate:** If $s_1 \ge 0.65$, $\Delta = s_1 - s_2 < 0.02$, and the top-2 subcategories belong to different departments, set `multi_department_flag = True` and surface both departments (e.g., a burst pipe flooding a road).
- **Deterministic Department Lookup:** Category → Municipal Department mapping is a pure dictionary lookup.

### C. Precision-First 6-Gate Cross-Lingual Deduplication (`engine/deduplicator.py`)
To ensure two unrelated municipal emergencies are never erroneously merged, an incoming ticket joins an existing incident cluster **if and only if all 6 gates pass**:
1. **Ward Gate:** Exact BMC ward match (`F/S`, `F/N`, `K/W`, `L`).
2. **Canonical Region Gate:** Exact neighborhood match after deterministic alias normalization (e.g., `Sakinaka` / `Saki Naka Junction` → `Saki Naka`; `Vile` → `Vile Parle West`). Prevents cross-neighborhood merges such as *Kurla East* into *Kurla West*.
3. **Category Gate:** Exact primary category match.
4. **Subcategory Gate:** Exact subcategory match (separates *Waterlogging*, *Open Manhole*, and *Choked Drain*).
5. **Fixed 7-Day Temporal Gate:** Anchored to the incident's initial `created_at` timestamp (preventing sliding-window "snowball clusters" that stay open for months).
6. **ABTT-1 Semantic Gate:** Cosine similarity $\ge \tau_{\text{dup}}$ (`0.47` default; calibrated optimum on the hard-negative sweep).

When linked, every raw citizen complaint stays individually traceable while the incident's centroid updates incrementally via normalized running average and its display headline is chosen as the **cluster medoid** (highest mean cosine similarity to all member complaints).

### D. Deterministic Parsing & Priority Scoring (`engine/parser.py`, `engine/priority.py`)
- **Parser:** Detects script via Unicode block inspection, separates Hindi/Marathi/Hinglish/English via deterministic markers (including English 1916 Helpline prefix guards), and extracts durations (`duration_days`) via regex covering English, Hinglish, Devanagari numerals (`०–९`), and spoken number words (`तीन दिन`, `चार दिवस`, `ek hafte`).
- **Priority Formula:**
  $$\text{Score} = W_{\text{base}}(\text{subcategory}) + \min(\text{duration\_days} \times 3,\; 15) + \min(\text{citizens\_affected} \times 5,\; 30) + \min(\lfloor\text{upvotes} / 5\rfloor,\; 10)$$
  Mapped deterministically to `Critical` ($\ge 65$), `High` ($\ge 50$), `Medium` ($\ge 35$), and `Low` ($< 35$).

---

## 4. UI Architecture & Visual Walkthrough

NagarSetu's modular presentation layer (`ui/` + `.streamlit/config.toml`) is designed for rapid municipal operations rather than decorative dashboards. It uses a calibrated **Neutral-Graphite Dark Ops** elevation scale (`#0F1012` canvas → `#131417` rail → `#17191D` surfaces → `#1C1E24` active controls), `Inter` + `JetBrains Mono` tabular numerals, and desaturated WCAG AA/AAA urgency accents reserved strictly for severity cues. A persistent left-rail navigation separates **Overview**, **Command Center**, **Citizen Intake**, and **Performance & Model**, alongside a live operational pulse box and collapsible threshold controls.

### 4.1. Overview Workspace — System Summary & Dual-Geometry Architecture
![NagarSetu Overview](docs/images/01_overview.png)

**What is shown in this screen (`ui/view_home.py`):**
- **Live System Snapshot:** Four monochrome instrumentation tiles pulled directly from `engine` and `eval_report.json` (`460 → 401` indexed corpus, `95.0%` 6-Dept routing accuracy, `100.0%` Cross-Lingual Recall@1, and `96.9%` Dedup Recall @ 100% Precision).
- **4-Stage Zero-LLM Pipeline & Dual-Geometry Breakdown:** Explains how NagarSetu uses one model (`param2-embedding`) across two mathematical spaces—Raw Cosine for routing/OOD abstention and ABTT-1 (`34.37° → 89.06°`) for deduplication and search—alongside deployment scope (`F/S`, `F/N`, `K/W`, `L` across 5 languages).
- **One-Click Workspace Launchers:** Direct entry cards into **Command Center**, **Citizen Intake**, and **Performance & Model**.

---

### 4.2. Officer Command Center — Master-Detail Incident Triage & Case Inspector
![Officer Command Center — Master-Detail Triage](docs/images/02_command_triage.png)

**What is shown in this screen (`ui/view_command.py`):**
- **Top KPI Strip & Global Filter Bar:** Displays live operational counts (`107` unsolved incidents, `25` active multi-citizen clusters, `12.8%` duplicate noise cut, `57 / 3` multi-dept & abstained flags) above cascading filters for **Ward**, **Exact Region**, **Category**, **Status** (defaulting to `Unsolved Only`), **Reporting Period**, **Urgency Filter**, and a **Multi-Citizen Clusters Only (`≥2`)** toggle.
- **Master-Detail Triage Queue (left):** A clean selectable table with native `0–100` priority progress bars, exact `Ward · Region` labels, affected citizen counts, open counts, and language tags—eliminating accordion scroll-fatigue.
- **Pinned Case Inspector (right):** Clicking any incident row immediately populates the inspector with its **4-cell priority score breakdown** (`Base`, `Duration`, `Crowd`, `Upvotes`), representative **medoid quote**, **Confirm Cluster** / **Mark Resolved** actions, and every individually preserved raw citizen report with a per-ticket **Split** button.

---

### 4.3. Officer Command Center — Clustered Impact (Location × Category Matrix & Multi-Citizen Feed)
![Officer Command Center — Clustered Impact Matrix](docs/images/03_clustered_impact.png)

**What is shown in this screen (`ui/view_command.py` → *Clustered Impact* tab):**
- **Location × Category Concentration Matrix:** A dark-mode heatmap plotting `Ward · Exact Region` against `Category` so officers immediately spot active neighborhood surges (e.g., `F/S · Parel`, `K/W · Lokhandwala`, `L · Saki Naka`, `K/W · Andheri West`).
- **Clustered Complaints Feed (`N AFFECTED` Counters):** High-contrast operational rows featuring a prominent monospace **`Affected`** citizen counter on the left, severity left-border stripe, representative medoid complaint, and language breakdown chips—with a live toggle between **Merged Multi-Citizen Incidents (`≥2` reports)** and **Location × Category Rollups**.
- **Cross-Lingual Search & Zero-LLM Hotspots (adjacent tab):** Pairs real-time ABTT-1 cross-lingual search with cosine `AgglomerativeClustering` hotspot themes named strictly via cluster medoids.

---

### 4.4. Citizen Intake Portal — Multilingual Structuring & Live Duplicate Linking
![Citizen Intake Portal — Cross-Lingual Duplicate Linking](docs/images/04_citizen_intake_dedup.png)

**What is shown in this screen (`ui/view_intake.py`):**
- **One-Click Multilingual Test Scenarios:** Pre-configured cases in Marathi, Hindi, Hinglish, English, and an OOD spam probe for rapid testing without switching keyboards.
- **Cascading Ward → Exact Region Selector:** Dynamically lists canonical neighborhoods for the selected BMC ward (plus `Other / Custom`).
- **Instant Duplicate Link Banner & Case Receipt:** Submitting a complaint in Hindi or Marathi about an existing issue displays the linked `incident_id`, **ABTT-1 cosine similarity**, updated **`citizens_affected` count**, structured Case Receipt table, **Top-3 Subcategory Centroid Similarities** bar chart, and the linked cluster's representative **medoid complaint**.

---

### 4.5. Citizen Intake Portal — Out-of-Domain (OOD) Abstention Guardrail
![Citizen Intake Portal — OOD Abstention](docs/images/05_citizen_intake_ood.png)

**What is shown in this screen (`ui/view_intake.py`):**
- **Manual Triage Abstention Banner:** When a non-civic query (e.g., *"Who scored the fastest century in yesterday's cricket match..."*) is submitted, its highest raw centroid similarity falls below the calibrated floor `τ_min = 0.65`.
- **Safe Queue Protection:** Rather than forcing a municipal department assignment, NagarSetu routes the ticket to `Unclassified / Out-of-Scope → Central Manual Triage Desk` and displays the low top-3 centroid scores on the right.

---

### 4.6. Performance & Model — Isotropy Benchmarks, Calibration Curve & API Audit Log

| Isotropy Benchmarks & Calibration Curve | Corpus Quality & Param 2 API Audit Log |
| :---: | :---: |
| ![Isotropy Benchmarks & Calibration Curve](docs/images/06_performance_benchmarks.png) | ![Corpus Quality & Param 2 API Audit Log](docs/images/06_performance_benchmarks_1.png) |

**What is shown in this screen (`ui/view_analytics.py`):**
- **Dedicated Evaluation Workspace:** Kept cleanly separate from daily officer triage, organized into three sub-tabs (**Geometry & Calibration Benchmarks**, **2D Embedding Manifold (PCA)**, and **Corpus Quality & Param 2 API Audit**).
- **Geometry Proof & Calibration Curve:** Displays the 5 offline benchmark KPI tiles, the side-by-side **Raw Cosine vs. ABTT-1** comparison and anisotropy diagnostics table, and the interactive Precision / Recall / F1 threshold sweep justifying `τ_dup`.
- **BMC Dropdown Audit & Live Param 2 Ledger:** Surfaces concrete examples from the **`117 / 400`** BMC citizen dropdown corrections alongside the live `data/state/audit_log.jsonl` table proving 100% single-model compliance.

---

### 4.7. Performance & Model — Live Raw vs. ABTT-1 2D PCA Manifold
![Performance & Model — Raw vs ABTT-1 PCA](docs/images/07_embedding_space_pca.png)

**What is shown in this screen (`ui/view_analytics.py` → *2D Embedding Manifold* tab):**
- **Interactive Vector Space Toggle:** Switches live between **Raw Param 2 Cosine** (where the 148 BMC 1916 Helpline templates split into detached right-hand islands along PC1) and **ABTT-1 Corrected (Mean-Centered − PC1)** (where format islands collapse and English, Hindi, Marathi, Hinglish, and Tamil complaints align cleanly around the 18 white star `★` taxonomy centroids).
- **Rich Hover Tooltips:** Hovering any point exposes Ward, Exact Region, Status, Subcategory, Language, and raw multilingual complaint text.

---

## 5. Explicit Model-Call Inventory (100% `param2-embedding`)

**Strict Single-Model Rule Compliance:**
- `param2-embedding` (`2048-d`, L2-normalized) is the **only** AI model called anywhere in this project.
- `requirements.txt` contains zero LLM SDKs, zero re-rankers, zero translation packages, and zero local neural frameworks (`numpy`, `pandas`, `scikit-learn`, `requests`, `python-dotenv`, `streamlit`, `plotly`).
- Every API call flows exclusively through `Param2Embedder.embed_texts()` in `engine/embedder.py`, is SHA-256 cached locally in SQLite, and appends an immutable record to `data/state/audit_log.jsonl`.

### Complete Inventory of Code Paths Calling `param2-embedding`
| # | File & Function | Logged `operation` | When Called | Purpose |
| :---: | :--- | :--- | :--- | :--- |
| 1 | `scripts/bootstrap.py` → `main()` | `smoke_test` | Setup | Verifies endpoint connectivity & L2 unit norm (`2048-d`) |
| 2 | `engine/router.py` → `build_centroids()` | `build_taxonomy_centroids` | Setup / Init | Embeds 90 multilingual anchor phrases (18 subcategories × 5 languages) |
| 3 | `engine/store.py` → `bootstrap_from_seed()` | `bootstrap_seed_tickets` | Setup | Batch-embeds the 460-ticket hybrid Mumbai corpus |
| 4 | `evaluate.py` → `main()` | `eval_ood_abstention` | Evaluation | Embeds 10 non-civic OOD queries to validate `τ_min = 0.65` |
| 5 | `engine/store.py` → `ingest_ticket()` | `ingest_live_ticket` | Live Intake UI | Embeds 1 new citizen complaint on submission |
| 6 | `engine/store.py` → `semantic_search()` | `semantic_search` | Live Officer Search | Embeds 1 officer search query for ABTT-1 retrieval |

### Audited Live API Calls (Bootstrap + Evaluation)
| Operation | Texts Requested | Live API Batches | Cache Hits | Total Live Latency (ms) | Vector Dim |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `smoke_test` | 1 | 1 | 0 | 1,840.18 | 2048 |
| `build_taxonomy_centroids` | 90 | 3 | 90 (re-run) | 27,619.00 | 2048 |
| `bootstrap_seed_tickets` | 460 | 14 | 0 | 135,983.23 | 2048 |
| `eval_ood_abstention` | 10 | 1 | 0 | 3,317.80 | 2048 |
| **Total Live API Calls** | **561 unique** | **19** | **90** | **168,760.21** | **2048** |

---

## 6. Dataset & Hybrid Grounding

- **Real BMC Monsoon/Civic Slice (`400` rows from `complaints.csv`):** Stratified across 4 dense Mumbai wards (`L`: 142, `K/W`: 113, `F/N`: 105, `F/S`: 100 including curated rows) and 4 languages (`en`, `hi-en`, `mr`, `hi`), containing **65** `Closed - Duplicate` records, real timestamps (Jun–Oct 2025), upvotes, and authentic citizen dropdown errors.
- **Curated City-Wide Multilingual Seed (`60` rows):** 15 tickets each across `Water Supply`, `Solid Waste`, `Streetlights & Electricity`, and `Public Health & Safety` (adding Tamil `ta`) with verified cross-lingual duplicate clusters and hard negatives.
- **Bootstrapped State Summary (`python scripts/bootstrap.py`):**
  - `460` raw complaints → `401` unique incidents (`59` duplicate links, `12.8%` noise reduction).
  - `132` unsolved tickets across `107` active incidents (`4` critical total, `1` critical unsolved).
  - `49` multi-citizen clusters (`≥2` reports), including `25` active unsolved multi-citizen clusters and `25` clean cross-lingual clusters (max size `3`, `0` cross-region snowball clusters).
  - `57` multi-department borderline flags (`Δ < 0.02`) and `3` manual-triage abstentions (catching `"Test"` ticket `BMC25-006467`).
  - Final language distribution (after deterministic helpline-English correction): `English: 259`, `Hinglish: 77`, `Marathi: 69`, `Hindi: 50`, `Tamil: 5`.

---

## 7. Evaluation & Mathematical Benchmark

Reproducible via `python evaluate.py` (outputs saved to `data/state/eval_report.json`):

### A. Routing & Out-of-Domain Abstention (Raw Param 2 Cosine)
| Evaluation Task | Metric | Result |
| :--- | :--- | :---: |
| **Curated 6-Department Routing (`n = 60`)** | Top-1 Accuracy / Macro-F1 | **95.0% (57/60)** / **0.9655** |
| **Out-of-Domain Abstention (`n = 10`, `τ_min = 0.65`)** | Rejection Rate / Max OOD Sim | **100.0% (10/10)** / **0.6341** |
| **BMC Citizen Dropdown vs. Semantic Audit (`n = 400`)** | Disagreements Surfaced | **117 / 400** |

### B. Geometry Transformation Benchmark: Raw Cosine vs. ABTT-1
| Metric | Raw Param 2 Cosine | ABTT-1 (Centered − PC1) | Improvement |
| :--- | :---: | :---: | :---: |
| Global Mean Norm $\Vert{}\boldsymbol{\mu}\Vert{}_2$ | `0.8254` | **`0.0164`** | Restores isotropy |
| Representation Cone Half-Angle | `34.37°` | **`89.06°`** | `+54.69°` |
| Mean Pairwise Cosine (All 460 Tickets) | `0.6806` | **`-0.0019`** | Eliminates baseline inflation |
| Hard-Negative Dedup ROC-AUC | `0.9989` | **`0.9998`** | `+0.0009` |
| Hard-Negative Dedup PR-AUC | `0.9898` | **`0.9982`** | `+0.0084` |
| Dedup Best F1 (calibrated τ) | `0.952` (`τ=0.80`) | **`0.984`** (`τ=0.48`) | `+0.032` |
| **Dedup Recall @ 100% Precision (`FP = 0`)** | `84.4%` (`τ=0.82`) | **`96.9%`** (`τ=0.48`) | **`+12.5 pp`** |
| **Cross-Lingual Retrieval (`n = 24`) R@1 / MRR** | `95.8%` / `0.979` | **`100.0%` / `1.000`** | **`+4.2 pp` / `+0.021`** |
| **12-Subcategory Unsupervised Clustering ARI** | `0.8616` | **`0.9599`** | **`+0.0983`** |

*(Note: The engine uses `τ_dup = 0.47` from the fine continuous grid; the discrete `0.02`-step sweep in `evaluate.py` peaks identically at `τ = 0.48` with `96.9%` recall and zero false positives.)*

---

## 8. Run Locally & Offline Judge Mode

### Quickstart
```bash
# 1. Install lightweight dependencies
pip install -r requirements.txt

# 2. Configure Param 2 Embedding credentials (only needed for live intake/search or fresh bootstrap)
cp .env.example .env
# Edit .env with PARAM2_API_URL, PARAM2_API_KEY, PARAM2_MODEL

# 3. Launch the Streamlit Command Center directly on pre-computed state
streamlit run app.py
```

### Re-Running Bootstrap & Evaluation From Scratch
```bash
python scripts/build_seed_dataset.py
python scripts/bootstrap.py
python evaluate.py
```

**Offline Judge Inspection:** Pre-computed `data/state/` artifacts (`tickets.json`, `incidents.json`, `ticket_ids.json`, `embeddings.npy`, `abtt_params.npz`, `eval_report.json`, and `audit_log.jsonl`) are committed to the repository so judges can launch `streamlit run app.py` and explore the Overview, Officer Command Center, Clustered Impact Matrix, ABTT-1 PCA manifold, evaluation curves, and API audit log immediately—even after the Embeddathon API access window closes.

---

## 9. Limitations & Credits

- **Text-Only Input:** Voice/audio complaints are intentionally out of scope to comply strictly with the single-model rule (no external ASR model).
- **Locality Normalization:** Uses deterministic Mumbai/MMR locality alias normalization rather than an external geocoding model; unmapped regions safely fall back to ward-level gating.
- **Hybrid Domain Coverage:** The 400 real BMC records cover Roads & Drainage; the 4 remaining municipal departments are seeded with 60 curated multilingual tickets and few-shot centroid anchors.
- **Credits:** Powered exclusively by BharatGen's **Param 2 Embedding**. Built with open-source Python libraries (`NumPy`, `Pandas`, `scikit-learn`, `Streamlit`, `Plotly`, `requests`, `python-dotenv`).