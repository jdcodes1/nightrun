# Nightrun

Autonomous ML experimentation platform that explores hyperparameter spaces, evaluates results with statistical rigor, and builds an experiment tree — so you don't have to babysit training runs.

## What It Does

1. **You describe what you want** — model, dataset, optimization goal
2. **Nightrun explores autonomously** — generates hypotheses, tweaks configs, runs experiments
3. **You get a ranked experiment tree** — with statistical significance, effect sizes, and confidence intervals

Supports TRL, Axolotl, Unsloth, and LLaMA-Factory. Works with your own GPUs (BYOC) or in dry-run mode for testing.

## Quick Start

```bash
# Clone
git clone https://github.com/jdcodes1/nightrun.git
cd nightrun

# Install (Python 3.11+)
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Start the API
uvicorn nightrun.api.app:app --reload
```

The API runs at `http://localhost:8000`. Check `GET /health` to verify.

## Usage

### 1. Create a Session

```bash
curl -X POST http://localhost:8000/sessions \
  -H "Content-Type: application/json" \
  -d '{
    "framework": "trl",
    "base_model": "meta-llama/Llama-3-8B",
    "dataset_path": "/data/my_dataset.jsonl",
    "metric": "eval_loss",
    "dry_run": true
  }'
```

Returns a `session_id`. Use `dry_run: true` to test without GPU.

### 2. Upload a Dataset

```bash
curl -X POST http://localhost:8000/datasets \
  -F "file=@training_data.jsonl"
```

Or use a HuggingFace dataset:

```bash
curl -X POST http://localhost:8000/datasets/hf \
  -H "Content-Type: application/json" \
  -d '{"dataset_id": "tatsu-lab/alpaca"}'
```

### 3. Start the Experiment

```bash
curl -X POST http://localhost:8000/sessions/{session_id}/start
```

Nightrun will autonomously:
- Run a baseline evaluation
- Generate hypotheses (e.g. "increase learning rate to 3e-4")
- Apply config patches and evaluate
- Score each experiment with CAEI (improvement, significance, efficiency, novelty)
- Detect plateaus and stop when no further progress is likely

### 4. Check Results

```bash
# Session status
curl http://localhost:8000/sessions/{session_id}

# Experiment tree
curl http://localhost:8000/sessions/{session_id}/tree
```

The tree shows every experiment as a node with its config patch, metric value, CAEI score, and parent relationship.

### 5. Chat Interface

Talk to Nightrun in natural language:

```bash
curl -X POST http://localhost:8000/conversations/my-chat/message \
  -H "Content-Type: application/json" \
  -d '{"content": "Fine-tune Llama 3 on my customer support data, optimize for low loss"}'
```

### 6. Stop a Session

```bash
curl -X POST http://localhost:8000/sessions/{session_id}/stop
```

## Web Dashboard

### Next.js (Production)

```bash
cd frontend
npm install
npm run dev
```

Opens at `http://localhost:3000`. Shows session list, experiment tree (React Flow DAG), and live metrics.

### Streamlit (Legacy)

```bash
pip install -e ".[dashboard]"
streamlit run nightrun/dashboard/app.py
```

## Docker

```bash
docker-compose up
```

Starts PostgreSQL (with pgvector), the API, and the Streamlit dashboard.

## Supported Frameworks

| Framework | Status |
|-----------|--------|
| TRL (SFT) | Dry-run ready, GPU harness stubbed |
| Axolotl | Dry-run ready, YAML config parsing |
| Unsloth | Dry-run ready, inherits TRL harness |
| LLaMA-Factory | Dry-run ready |

## Configuration

Set via environment variables or `.env`:

| Variable | Description |
|----------|-------------|
| `ANTHROPIC_API_KEY` | For LLM-driven hypothesis generation |
| `DATABASE_URL` | PostgreSQL connection string |
| `STRIPE_SECRET_KEY` | Billing (optional) |
| `WANDB_API_KEY` | Weights & Biases export (optional) |
| `MLFLOW_TRACKING_URI` | MLflow export (optional) |
| `GITHUB_TOKEN` | GitHub Actions integration (optional) |

## Billing Tiers

| Tier | Price | GPU Hours | Overage |
|------|-------|-----------|---------|
| Starter | Free | 10/month | $3/hr |
| Growth | $49/month | 50/month | $2/hr |
| Team | $199/month | 250/month | $1.50/hr |

## API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/sessions` | Create experiment session |
| GET | `/sessions/{id}` | Get session status |
| POST | `/sessions/{id}/start` | Start experiment loop |
| POST | `/sessions/{id}/stop` | Cancel running session |
| GET | `/sessions/{id}/tree` | Get experiment tree |
| POST | `/datasets` | Upload dataset file |
| POST | `/datasets/hf` | Import HuggingFace dataset |
| POST | `/conversations/{id}/message` | Send chat message |
| GET | `/conversations/{id}/history` | Get conversation history |
| GET | `/health` | Health check |

## License

MIT
