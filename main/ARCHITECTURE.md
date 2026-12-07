# DataPilot-agent Architecture

## 1. Project Purpose

DataPilot-agent is a Streamlit-based autonomous data analysis system that lets a user upload a CSV and then interact with it through multiple LLM-guided workflows:

- Deep EDA
- Enterprise EDA
- Visualization generation
- Conversational analysis
- Script generation

The system is designed so the LLM never receives the full dataset. Instead, it receives a compact metadata context built from:

- dataset shape
- column names and dtypes
- missing-value summary
- unique counts
- a bounded row sample
- a bounded `describe()` summary

The full dataframe remains local and is only used during code execution inside a restricted runtime.

---

## 2. High-Level Architecture

```text
                               +----------------------+
                               |      User / UI       |
                               |   Streamlit app.py   |
                               +----------+-----------+
                                          |
             +----------------------------+----------------------------+
             |                            |                            |
             v                            v                            v
   +-------------------+        +-------------------+        +-------------------+
   | Dataset Upload    |        | Agent Init        |        | User Workflows    |
   | CSV -> DataFrame  |        | create_llm()      |        | tabs in app.py    |
   +---------+---------+        +---------+---------+        +---------+---------+
             |                            |                            |
             v                            v                            v
   +-------------------+        +-------------------+        +-------------------+
   | Context Builder   |        | LLM Role Chains   |        | Chat / Deep EDA   |
   | get_df_context()  |        | Prompt + Parser   |        | Enterprise / Viz  |
   +---------+---------+        +---------+---------+        +---------+---------+
             |                            |                            |
             +----------------------------+----------------------------+
                                          |
                                          v
                          +-----------------------------------+
                          |  Agent Runtime in agent.py        |
                          |  planner, profiler, critic, etc. |
                          +----------------+------------------+
                                           |
                   +-----------------------+-----------------------+
                   |                                               |
                   v                                               v
        +---------------------------+                  +---------------------------+
        | Pandas Code Execution     |                  | Visualization Execution   |
        | execute_pandas_code()     |                  | execute_viz_code()        |
        | restricted namespace      |                  | restricted namespace      |
        +-------------+-------------+                  +-------------+-------------+
                      |                                                |
                      v                                                v
        +---------------------------+                  +---------------------------+
        | Full Local DataFrame      |                  | Matplotlib Figure         |
        | never sent to LLM         |                  | returned to UI            |
        +---------------------------+                  +---------------------------+
```

---

## 3. File Structure

```text
data_analy/
├── agent.py             # Core orchestration, LLM chains, execution runtime
├── app.py               # Streamlit UI and workflow wiring
├── requirements.txt     # Python dependencies
├── ARCHITECTURE.md      # This architecture guide
├── README.md            # Project overview
├── tests/
│   └── test_agent.py    # Core regression tests
└── .env                 # Local secrets only, not committed
```

---

## 4. Core Runtime Layers

### 4.1 UI Layer

Implemented in `app.py`.

Responsibilities:

- upload and parse CSV files
- initialize the LLM and callable agent functions
- expose tab-based workflows
- keep Streamlit session state
- display outputs, plots, logs, and downloads

Primary tabs:

- Preview
- Deep EDA
- Enterprise EDA
- Visualizations
- Chat
- Script

### 4.2 Context Layer

Implemented in `agent.py` through:

- `get_df_context()`
- `format_context()`

Responsibilities:

- build a compact, LLM-safe representation of the dataset
- avoid sending the full dataframe to the model
- provide enough schema and statistical context for planning/code generation

### 4.3 LLM Chain Layer

Implemented with LangChain prompt templates and `StrOutputParser`.

Pattern:

```text
PromptTemplate -> LLM -> StrOutputParser -> parsed string/json/code
```

Responsibilities:

- define role-specific reasoning behavior
- generate code or structured JSON
- support retries and corrective loops

### 4.4 Execution Layer

Implemented in:

- `execute_pandas_code()`
- `execute_viz_code()`

Responsibilities:

- run generated code locally on the full dataframe
- protect the host using AST validation and a restricted namespace
- return structured execution results

### 4.5 Reflection and Recovery Layer

Implemented through:

- confidence scoring
- critic evaluation
- self-reflection
- error-fix prompting
- semantic column matching

Responsibilities:

- reduce bad executions
- repair failed code
- improve answer quality
- decide whether more analysis or visualization is needed

---

## 5. Model and Functional Component Catalog

Important note:

The system does not run many different foundation models at once by default. It typically uses one configured Hugging Face-backed model, and turns that same model into multiple specialized behaviors through different prompts. In this document, "model" refers to the functional analysis role inside the system.

### 5.1 Base LLM Runtime Model

Function:

- powers every prompt-driven reasoning step
- configurable by environment variable
- defaults to `openai/gpt-oss-120b`

Implementation:

- `create_llm()`

Detailed behavior:

- reads `HUGGINGFACEHUB_API_TOKEN` or `HF_TOKEN`
- supports environment-configured model id, temperature, and token limit
- tries text-generation first
- falls back to conversational mode if needed

Input:

- prompt text

Output:

- plain string response used as code, JSON, or narrative text

### 5.2 Dataset Profiler Model

Function:

- estimates data complexity and quality before other workflows begin

Implementation:

- prompt: `DATASET_PROFILING_PROMPT`
- entry point: `profile_dataset()`

Detailed behavior:

- receives compact dataset context
- returns structured JSON with:
  - complexity level
  - data quality score
  - major issues
  - risk areas
  - analysis recommendations

Why it matters:

- gives the planner and Deep EDA flow a better starting point
- helps the UI show immediate quality signals after initialization

### 5.3 Deep EDA Model

Function:

- produces a fast, high-level exploratory report grounded in the dataset profile and metadata

Implementation:

- prompt: `DEEP_EDA_PROMPT`
- entry point: `generate_deep_eda()`

Detailed behavior:

- consumes formatted dataset context plus profiling summary
- returns structured JSON with:
  - executive summary
  - key findings
  - data quality risks
  - analysis opportunities
  - recommended follow-ups
  - suggested user questions

Why it matters:

- gives an analyst a fast strategic read before expensive multi-step execution
- complements enterprise EDA with lighter-weight guidance

### 5.4 Strategic Planner Model

Function:

- decides how a user query should be routed

Implementation:

- prompt: `STRATEGIC_PLANNER_PROMPT`
- entry point: `setup_planner()`

Detailed behavior:

- inspects user intent and dataset context
- returns JSON with:
  - analysis strategy
  - stage plan
  - whether pandas analysis is required
  - whether visualization is required
  - pandas sub-query
  - visualization sub-query
  - short explanation for the user

Fallback behavior:

- if JSON parsing fails, a keyword-based routing heuristic is used

Why it matters:

- makes the chat workflow adaptive instead of blindly running every tool

### 5.5 Pandas Analysis Model

Function:

- converts natural-language analysis requests into pandas code

Implementation:

- prompt: `PANDAS_PROMPT`
- entry point: `setup_pandas_agent()`

Detailed behavior:

- receives query + dataframe context
- generates pandas code that writes to `result`
- executes the code locally on the full dataframe
- retries with LLM-generated fixes if execution fails
- uses semantic column matching for `KeyError`

Output types:

- scalar value
- dataframe
- series
- printed result

Why it matters:

- this is the main computational analysis engine for the project

### 5.6 Visualization Model

Function:

- converts natural-language chart requests into plotting code

Implementation:

- prompt: `VIZ_PROMPT`
- entry point: `setup_viz_agent()`

Detailed behavior:

- generates matplotlib/seaborn code
- executes plotting code locally
- returns a figure object to the UI
- retries with error-correction if plotting fails

Why it matters:

- turns exploratory requests into charts without manual coding

### 5.7 Adaptive Visualization Recommender Model

Function:

- recommends which charts would be most useful for the dataset or question

Implementation:

- prompt: `ADAPTIVE_VIZ_PROMPT`
- callable from `setup_viz_agent()`

Detailed behavior:

- studies context and query
- suggests plot types, columns, and rationale

Why it matters:

- helps users who know what they want to learn but not which chart to use

### 5.8 Confidence Scorer Model

Function:

- checks risk before executing generated pandas code

Implementation:

- prompt: `CONFIDENCE_PROMPT`

Detailed behavior:

- scores generated code from 0 to 100
- flags risk factors
- can request regeneration before execution

Why it matters:

- helps intercept weak code before it hits runtime

### 5.9 Critic Model

Function:

- judges whether the generated answer actually solves the user’s question

Implementation:

- prompt: `CRITIC_PROMPT`

Detailed behavior:

- compares query, generated code, output, and dataset context
- returns:
  - sufficiency decision
  - reasoning
  - missing aspects
  - improvement suggestion
  - whether visualization would help

Why it matters:

- turns the system from execution-only into quality-aware analysis

### 5.10 Self-Reflection Model

Function:

- performs post-analysis introspection

Implementation:

- prompt: `SELF_REFLECTION_PROMPT`

Detailed behavior:

- asks whether the result is complete
- identifies missed opportunities
- suggests next actions
- can trigger visualization if useful

Why it matters:

- improves follow-up behavior inside chat

### 5.11 Column Match Model

Function:

- repairs user or model references to slightly wrong column names

Implementation:

- prompt: `COLUMN_MATCH_PROMPT`

Detailed behavior:

- receives a referenced column and real schema
- returns the best semantic match with confidence

Why it matters:

- makes the system more forgiving for human queries and noisy code generation

### 5.12 Enterprise Planning Model

Function:

- creates a comprehensive multi-step EDA plan

Implementation:

- prompt: `ENTERPRISE_PLAN_PROMPT`
- used inside `enterprise_eda()`

Detailed behavior:

- plans production-style analysis tasks such as:
  - overview
  - quality audit
  - statistics
  - outliers
  - correlations
  - categorical analysis
  - risks
  - feature engineering opportunities

Fallback behavior:

- if parsing fails, `build_enterprise_fallback_plan()` creates a data-aware plan using actual numeric and categorical schema

Why it matters:

- gives enterprise EDA a structured execution plan instead of a single monolithic analysis step

### 5.13 Enterprise Step Executor Model

Function:

- generates code for one task at a time in the enterprise plan

Implementation:

- prompt: `ENTERPRISE_STEP_PROMPT`

Detailed behavior:

- sees:
  - current task name
  - task objective
  - dataset context
  - summarized previous results
- returns pandas code for exactly that step
- code is then executed locally

Why it matters:

- decomposes large EDA workloads into traceable, recoverable units

### 5.14 Enterprise Interpretation Model

Function:

- writes an executive-style report from actual computed outputs

Implementation:

- prompt: `ENTERPRISE_INTERPRETATION_PROMPT`

Detailed behavior:

- receives the real computed results from all enterprise tasks
- produces a structured narrative report with numbered sections
- is instructed to avoid guessing and cite evidence from computed metrics

Why it matters:

- transforms raw step outputs into a management-level report

### 5.15 Feature Suggestion Model

Function:

- suggests feature engineering opportunities

Implementation:

- prompt: `FEATURE_PROMPT`
- entry point: `llm_feature_suggestions()`

Detailed behavior:

- recommends:
  - possible engineered columns
  - transformations
  - scaling approaches
  - dimensionality notes

Why it matters:

- bridges EDA into ML preparation

### 5.16 Script Generator Model

Function:

- creates a reusable Python EDA script

Implementation:

- prompt: `EDA_SCRIPT_PROMPT`
- entry point: `generate_eda_script()`

Detailed behavior:

- outputs a standalone script template with imports, loading, summaries, and plots

Why it matters:

- lets users turn interactive exploration into reusable code

---

## 6. Safety and Execution Design

### 6.1 Why the Execution Layer Exists

LLMs are not used to directly answer numeric questions from memory. Instead, they generate code which is executed against the real uploaded dataframe.

This ensures:

- answers are computed from local data
- the model does not need the full dataset in context
- outputs can be validated and re-run

### 6.2 Execution Safety Controls

The runtime includes:

- AST validation before execution
- restricted builtin set
- blocked imports
- blocked dangerous names such as `open`, `eval`, `exec`, `__import__`
- blocked file-writing methods such as `to_csv`, `to_excel`, and `savefig`

Execution namespace for analysis:

```text
df, pd, np, stats
```

Execution namespace for visualization:

```text
df, pd, np, plt, sns, stats
```

### 6.3 Error Recovery Path

```text
LLM generates code
      |
      v
Execute locally
      |
      +--> success --------------------> return result
      |
      +--> failure
             |
             v
      send error + code + schema to fix model
             |
             v
      receive corrected code
             |
             v
      retry up to MAX_RETRIES
```

---

## 7. Workflow Types

The system supports several different workflow types. Each one uses a different subset of the functional models above.

### 7.1 Workflow Type A: Initialization

```text
Upload CSV
   |
   v
Parse into DataFrame
   |
   v
Initialize base LLM
   |
   v
Create pandas agent, viz agent, planner
   |
   v
Run dataset profiler
   |
   v
Show quality + complexity summary in sidebar
```

### 7.2 Workflow Type B: Deep EDA

```text
User clicks "Run Deep EDA"
   |
   v
Use existing profile or generate profile
   |
   v
Generate Deep EDA JSON summary
   |
   v
Generate feature suggestions
   |
   v
Render summary, findings, risks, follow-ups, and features
```

Best for:

- quick understanding
- analyst guidance
- early-stage dataset review

### 7.3 Workflow Type C: Conversational Chat Analysis

```text
User enters natural-language question
   |
   v
Planner decides needed tools
   |
   +--> Pandas path? -------- yes --> run pandas agent
   |                                |
   |                                +--> confidence check
   |                                +--> execution
   |                                +--> critic
   |                                +--> reflection
   |
   +--> Visualization path? -- yes --> run viz agent
   |
   v
Merge explanation + result + plot + logs
   |
   v
Display in chat history
```

Best for:

- ad hoc analysis
- user-driven questions
- mixed text and chart interaction

### 7.4 Workflow Type D: Enterprise EDA

```text
User clicks "Run Enterprise EDA"
   |
   v
Enterprise planner creates task list
   |
   v
For each task:
  - generate step code
  - execute on full dataframe
  - repair on failure
  - store result
   |
   v
Aggregate all computed outputs
   |
   v
Enterprise interpretation model writes full report
   |
   v
UI shows plan, task results, interpretation, logs, download
```

Best for:

- full dataset auditing
- production-readiness review
- systematic reporting

### 7.5 Workflow Type E: Visualization Recommendation and Generation

```text
User requests plot or asks for recommendations
   |
   +--> Recommendation path -> recommend chart types
   |
   +--> Custom plot path -> generate plotting code -> execute -> render figure
```

Best for:

- guided chart selection
- custom chart creation from natural language

### 7.6 Workflow Type F: Script Generation

```text
User clicks "Generate Script"
   |
   v
LLM receives compact dataset context
   |
   v
Generates reusable Python EDA script
   |
   v
UI displays and offers download
```

Best for:

- handoff to notebooks
- reproducible local analysis
- starting templates for manual work

---

## 8. Detailed Chat Workflow

```text
1. User asks:
   "Show average revenue by region and plot it"

2. Planner returns:
   - needs_pandas = true
   - needs_visualization = true
   - pandas_query = refined analytical task
   - viz_query = refined chart task

3. Pandas agent:
   - generates code
   - runs confidence check
   - executes code
   - fixes failures if needed
   - returns output

4. Critic:
   - checks if answer is sufficient
   - may request improvement

5. Reflection:
   - checks if more analysis or a chart is needed

6. Viz agent:
   - generates chart code
   - executes figure

7. UI:
   - shows explanation
   - shows text/table output
   - shows chart
   - stores interaction in chat history
```

---

## 9. Detailed Enterprise EDA Workflow

```text
Stage 1: Planning
  - build dataset context
  - ask enterprise planning model for task plan
  - if invalid, build adaptive fallback plan

Stage 2: Execution
  For each task:
    - summarize previous task outputs
    - ask step model to generate task-specific pandas code
    - validate and execute locally
    - auto-fix on failure
    - store serializable output

Stage 3: Interpretation
  - format all results into one evidence package
  - ask enterprise interpretation model for final report
  - render report sections in UI
```

---

## 10. Data Flow Rules

### What goes to the LLM

- compact schema metadata
- bounded samples
- statistical summaries
- user queries
- prior step summaries
- execution errors for repair

### What never goes directly to the LLM as raw full data

- full dataframe rows
- full dataset files
- arbitrary filesystem contents
- secrets from `.env`

---

## 11. Testing Strategy

Current regression tests cover:

- JSON extraction from fenced/nested model outputs
- successful safe pandas execution
- blocking unsafe file access in analysis code
- blocking unsafe file writes in visualization code
- adaptive enterprise fallback planning behavior

Implemented in:

- `tests/test_agent.py`

---

## 12. Current Strengths

- multi-workflow design
- limited-data prompt context
- real local execution on full dataframe
- retry and repair loops
- evaluator and reflection support
- enterprise multi-step planning
- safer execution than raw `exec` with full builtins

---

## 13. Current Limitations

- most reasoning still depends on one configured base model quality
- dataframe context is bounded, so planning can miss patterns hidden outside the sample
- code execution is safer than before but not equivalent to OS-level sandboxing
- chat planner fallback remains heuristic when structured output fails
- enterprise interpretation quality depends on result size and model context budget

---

## 14. Future Improvement Directions

- structured output parsers with schema validation on every JSON chain
- stronger isolated execution using subprocess or container-level sandboxing
- richer dataset ingestion beyond CSV
- caching of expensive enterprise steps
- better observability for prompt, retry, latency, and failure analytics
- exportable run history and audit trails

---

## 15. Summary

DataPilot-agent is best understood as a layered analysis platform:

- Streamlit handles interaction
- `agent.py` handles intelligence and orchestration
- one configurable base LLM powers many specialized functional models
- generated code runs locally on real data
- critic, reflection, and repair loops improve reliability
- separate workflow types support quick exploration, ad hoc analysis, and enterprise-grade reporting

This architecture gives the user a system that feels conversational while still grounding outputs in actual computation over the uploaded dataset.
