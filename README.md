# ShopForge AI — Enterprise E-Commerce & Retail Engineering Copilot

An AI Agent chatbot built with **LangGraph** and **Streamlit** for Enterprise Software Development in **E-Commerce & Retail**.

Live App: https://shopforge-ecommerce-langgraph.streamlit.app/

## Workflow Architecture

```text
START → triage
          ├── general_qa ──→ quick_chat ──→ END
          └── engineering ─→ [scale_check | security_check | sre_check] (parallel)
                                  └──→ draft_solution ──→ review_solution
                                             ↑                 ├── score < 7 ──→ (rewrite loop)
                                             │                 ├── low risk ───→ finalize ──→ END
                                             │                 └── high risk ──→ cab_approval (interrupt)
                                             │                                       ├── approve ─→ finalize
                                             └──────────── revise (with notes) ──────┤
                                                                                     └── reject ──→ escalate_hold
```

### Key LangGraph Capabilities Used
- **AI Triage & Conditional Routing (`triage`)**: Classifies intent (`incident_triage`, `feature_architecture`, `release_audit`, `general_qa`), E-commerce subsystem, risk level, and hourly GMV exposure.
- **Parallel Execution**: Runs **Commerce Domain & Scale**, **Security, PCI-DSS & Fraud**, and **SRE, Observability & Rollback** checks concurrently.
- **Self-Critique Loop**: `draft_solution` and `review_solution` iterate up to 2 drafts until quality hits `7/10`.
- **Human-in-the-Loop CAB Approval (`cab_approval`)**: Deterministic enterprise policy pauses `HIGH`/`CRITICAL` or `>= $10,000/hr` GMV changes via `interrupt()` for **Approve**, **Request AI Revision**, or **Reject**.
- **Checkpointing (`SqliteSaver`)**: Persists multi-turn conversation history and paused approvals across reruns and ticket threads.

## Project Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit chatbot UI, thread switcher, parallel specialist cards, and CAB approval desk |
| `commerce_agent.py` | LangGraph state graph, structured output schemas, parallel nodes, and SQLite checkpointer |
| `requirements.txt` | Python dependencies for Streamlit Community Cloud |
| `.streamlit/config.toml` | Streamlit theme and headless server settings |
| `.streamlit/secrets.toml.example` | Template for Streamlit Cloud Secrets |

## Run Locally

```bash
pip install -r requirements.txt
```

Set `GROQ_API_KEY` (or `DEEPSEEK_API_KEY`) in `.env` or `.streamlit/secrets.toml`, then run:

```bash
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Connect this GitHub repository (`app.py` as the main file).
2. Under **Advanced settings → Secrets**, add:
   ```toml
   GROQ_API_KEY = "your_groq_api_key_here"
   ```
3. Deploy!
