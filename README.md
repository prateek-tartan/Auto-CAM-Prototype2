# Auto-CAM Prototype2

## Purpose
Auto-CAM Prototype2 converts a credit case `.docx` file into a structured Credit Assessment Memo (CAM) in Markdown format.  
Its goal is to make credit memo drafting faster, more consistent, and traceable to source evidence.

## Functionality
- Accepts a `.docx` file through a FastAPI endpoint (`/generate-cam`).
- Parses and chunks document content into evidence units.
- Retrieves section-specific evidence (lexical or hybrid retrieval).
- Generates CAM sections with an LLM using fixed section contracts.
- Validates numeric claims and flags critical mismatches.
- Assembles the final CAM Markdown and saves it to `outputs/`.
- Optionally delivers the generated CAM to a callback URL.

## Capabilities
- Supports two generation modes:
  - `single_call` for one-pass generation.
  - `parallel_retrieval` for section-wise retrieval and generation.
- Supports serial or parallel section execution.
- Adds quality controls:
  - numeric strictness checks,
  - section validation and reconciliation,
  - optional final verifier and reformulator passes.
- Returns diagnostics in response headers (sections, failures, retrieval stats, decision eligibility).
