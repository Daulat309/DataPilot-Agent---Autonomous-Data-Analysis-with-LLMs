# DataPilot-agent

Autonomous LLM-powered data analysis for CSV datasets with Streamlit, LangChain, pandas, and matplotlib.

## Features

- Chat with your dataset
- LLM-driven Deep EDA
- Multi-step Enterprise EDA
- Natural-language visualization generation
- Feature engineering suggestions
- Downloadable Python EDA scripts
- Safer local execution with retry and repair loops

## Project Files

- `app.py` - Streamlit application
- `agent.py` - orchestration, prompts, agents, and execution runtime
- `ARCHITECTURE.md` - full architecture and workflow documentation
- `tests/test_agent.py` - regression tests

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

## Environment Variables

```bash
GROQ_API_KEY=your_groq_key_here

LLM_MODEL_ID=openai/gpt-oss-120b
LLM_TEMPERATURE=0.2
LLM_MAX_TOKENS=3072
```
