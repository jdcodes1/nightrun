# Nightrun - Autonomous ML Experimentation Platform

## Architecture
- **Backend**: Python 3.11+, FastAPI, SQLAlchemy (async), PostgreSQL + pgvector
- **Frontend**: Next.js 15, React 19, ReactFlow (dagre layout), Tailwind v4
- **Dashboard (legacy)**: Streamlit (nightrun/dashboard/app.py)
- **Package**: `nightrun` under `/nightrun/` directory
- **Tests**: `/tests/` directory, pytest with asyncio

## Module Structure
```
nightrun/
├── agent/          # Core experiment loop
│   ├── caei.py         # CAEI scoring (compound experiment index)
│   ├── notebook.py     # Lab notebook + Welford's algorithm
│   ├── prompts.py      # LLM prompts + diff extraction
│   ├── git_manager.py  # Git workspace management
│   ├── infeasibility.py # Plateau/budget/depth detection
│   ├── runner.py       # Main experiment loop orchestrator
│   └── byoc.py         # Bring Your Own Compute
├── eval/           # Evaluation + statistics
│   ├── harness.py      # DryRun/TRL/Axolotl/Unsloth/LLaMA-Factory harnesses
│   ├── stats.py        # Welch's t-test, BH FDR, bootstrap CI
│   ├── determinism.py  # Reproducibility validation
│   ├── context_window.py # Token budget management
│   ├── latency.py      # Three-stage latency evaluation
│   └── pgvector_rag.py # Vector similarity search
├── spec/           # Experiment specification
│   ├── param_mapping.py    # Cross-framework param mapping
│   ├── config_extractor.py # YAML/JSON/Python config parsing
│   └── engine.py           # Spec validation + building
├── api/            # FastAPI routes
│   ├── app.py          # Main FastAPI app (sessions, datasets, conversations)
│   ├── conversation.py # Chat management
│   ├── datasets.py     # File upload
│   └── hf_datasets.py  # HuggingFace dataset download
├── billing/        # Stripe integration
│   └── stripe_billing.py  # Tiered pricing (Starter/Growth/Team)
├── integrations/   # External service integrations
│   ├── wandb_export.py     # Weights & Biases
│   ├── mlflow_export.py    # MLflow
│   ├── github_actions.py   # GH Actions + multi-GPU detection
│   └── cross_customer.py   # k-anonymity aggregated signals
├── auth/           # Authentication + compliance
│   ├── sso.py          # SAML SSO
│   ├── audit.py        # SOC 2 audit logging + RBAC
│   └── dpia.py         # GDPR/DPIA compliance
├── ml/             # ML utilities
│   └── optformer.py    # Transfer learning for HP optimization
├── db/             # Database
│   ├── models.py       # SQLAlchemy models
│   └── session.py      # Async session management
├── dashboard/      # Streamlit dashboard
│   └── app.py
└── config.py       # Pydantic settings

frontend/           # Next.js dashboard
├── src/app/        # Pages (landing, new session, session detail)
├── src/lib/api.ts  # API client
└── src/components/ # React components
```

## Key Design Decisions
- In-memory stores for Phase 0 (sessions dict, conversation manager)
- DB models defined but not wired to routes yet (need Alembic migration)
- Dry-run mode fully functional without GPU
- GPU harnesses (TRL, Axolotl, etc.) raise NotImplementedError
- External integrations (WandB, MLflow, Stripe) gracefully degrade without API keys
- Stats use pure Python math (no scipy dependency for Phase 0)

## Test Coverage
- 174 tests, 75% coverage
- Core logic (CAEI, notebook, stats, infeasibility) at 90%+
- Dashboard/DB at 0% (need running services)

## Running
- Tests: `cd nightrun && source .venv/bin/activate && pytest tests/ -v`
- API: `uvicorn nightrun.api.app:app --reload`
- Dashboard: `streamlit run nightrun/dashboard/app.py`
- Docker: `docker-compose up`
- Frontend: `cd frontend && npm install && npm run dev`

## Deviations from Design Doc v5.0
- Stats use pure Python approximations instead of scipy for t-distribution p-values
- pgvector RAG is in-memory stub (not actual pgvector extension yet)
- OptFormer uses heuristic perturbation instead of actual transformer model
- SAML SSO is a stub (no real XML parsing, would need python3-saml in production)
- Stripe checkout is a stub (needs real Stripe account)
- React Flow tree uses dagre layout (matches design doc spec)
