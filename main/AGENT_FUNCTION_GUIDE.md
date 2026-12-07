# `agent.py` Function Guide

This file explains the functions in `agent.py` one by one.

For each function, this guide includes:

- what the function does
- a small code excerpt from the real implementation
- inputs and outputs
- a dry run wherever possible

---

## Example Data Used In Dry Runs

Many examples below use this sample dataframe:

```python
import pandas as pd

df = pd.DataFrame(
    {
        "age": [20, 25, None],
        "salary": [100, 150, 120],
        "dept": ["A", "B", "A"],
    }
)
```

---

## Quick Dependency Flow

```text
User query
   |
   v
setup_planner() -> plan()
   |
   +--> setup_pandas_agent() -> run_pandas() -> execute_pandas_code()
   |
   +--> setup_viz_agent() -> run_viz() -> execute_viz_code()
   |
   v
handle_chat()

Enterprise path:
enterprise_eda()
   -> build plan
   -> generate step code
   -> execute_pandas_code()
   -> _make_serializable()
   -> _format_all_results()
```

---

## 1. Safety Classes And Execution Guards

### `UnsafeCodeError`
Location: `agent.py:136`

What it does:

- custom exception used when generated code violates sandbox rules

Code:

```python
class UnsafeCodeError(ValueError):
    """Raised when generated code violates sandbox rules."""
```

Dry run:

1. Generated code contains `open("secret.txt")`.
2. AST validation detects it as blocked.
3. `UnsafeCodeError` is raised.

---

### `_SafetyVisitor`
Location: `agent.py:140`

What it does:

- walks the parsed AST of generated code
- blocks risky syntax and names before `exec()` runs

Key code:

```python
def visit_Import(self, node):
    raise UnsafeCodeError("Imports are blocked in generated code.")

def visit_Name(self, node):
    if node.id.startswith("__") or node.id in BLOCKED_NAME_REFERENCES:
        raise UnsafeCodeError(f"Reference to `{node.id}` is blocked.")
```

Main visitor methods:

- `visit_Import()`: blocks `import x`
- `visit_ImportFrom()`: blocks `from x import y`
- `visit_ClassDef()`: blocks class definitions
- `visit_Global()`: blocks `global`
- `visit_Nonlocal()`: blocks `nonlocal`
- `visit_Name()`: blocks names like `os`, `sys`, `__something`
- `visit_Attribute()`: blocks dangerous attributes like `savefig`, `to_csv`
- `visit_Call()`: blocks dangerous calls like `open`, `eval`, `exec`

Dry run:

Input code:

```python
result = open("file.txt", "w")
```

Flow:

1. Python parses code into an AST.
2. `_SafetyVisitor.visit_Call()` sees a call to `open`.
3. It raises `UnsafeCodeError`.
4. Execution never starts.

---

### `_get_call_name(node)`
Location: `agent.py:175`

What it does:

- extracts the callable name from an AST node
- used by `_SafetyVisitor.visit_Call()`

Code:

```python
if isinstance(node, ast.Name):
    return node.id
if isinstance(node, ast.Attribute):
    return node.attr
return None
```

Inputs:

- an AST node

Returns:

- function name as a string, or `None`

Dry run:

```python
open("a.txt")
```

becomes an AST call whose function is `ast.Name(id="open")`, so this returns:

```python
"open"
```

---

### `validate_generated_code(code)`
Location: `agent.py:184`

What it does:

- parses code with `ast.parse()`
- validates it with `_SafetyVisitor`
- returns the AST tree if safe

Code:

```python
tree = ast.parse(code, mode="exec")
_SafetyVisitor().visit(tree)
return tree
```

Inputs:

- `code`: generated Python source

Returns:

- parsed AST tree if validation passes

Dry run:

Input:

```python
result = df["salary"].mean()
```

Flow:

1. `ast.parse()` succeeds.
2. Visitor checks all nodes.
3. No blocked names are found.
4. Parsed tree is returned.

---

### `_build_exec_namespace(df, include_visualization=False)`
Location: `agent.py:194`

What it does:

- creates the restricted runtime namespace used for `exec()`

Code:

```python
namespace = {
    "__builtins__": SAFE_BUILTINS,
    "df": df.copy(),
    "pd": pd,
    "np": np,
    "stats": scipy_stats,
}
```

Inputs:

- `df`: uploaded dataframe
- `include_visualization`: whether to also expose `plt` and `sns`

Returns:

- dictionary used as the execution environment

Dry run:

If `include_visualization=False`, the namespace contains:

- `df`
- `pd`
- `np`
- `stats`
- safe builtins only

If `include_visualization=True`, it also contains:

- `plt`
- `sns`

---

## 2. LLM Setup And Context Functions

### `create_llm(temperature=None, max_tokens=None, model_id=None)`
Location: `agent.py:218`

What it does:

- creates the Hugging Face-backed LLM object
- tries text-generation mode first
- falls back to conversational mode if needed

Key code:

```python
api_key = os.getenv("HUGGINGFACEHUB_API_TOKEN") or os.getenv("HF_TOKEN")
repo = model_id or DEFAULT_MODEL
llm = HuggingFaceEndpoint(
    repo_id=repo,
    task="text-generation",
    max_new_tokens=token_limit,
)
```

Inputs:

- `temperature`
- `max_tokens`
- `model_id`

Returns:

- configured LLM instance

Conceptual dry run:

1. `.env` contains `HUGGINGFACEHUB_API_TOKEN=...`
2. No `model_id` is passed, so default model is used.
3. The function tries `task="text-generation"`.
4. If the backend rejects that mode, it tries conversational mode.
5. A usable LLM object is returned.

---

### `get_df_context(df)`
Location: `agent.py:274`

What it does:

- builds a compact summary of the dataframe for prompt injection

Key code:

```python
return {
    "shape": df.shape,
    "columns": list(df.columns),
    "dtypes": df.dtypes.astype(str).to_dict(),
    "missing": df.isnull().sum().to_dict(),
    "sample_str": sample.to_string(),
}
```

Inputs:

- `df`

Returns:

- dictionary with schema, sample, and summary stats

Dry run:

For the example dataframe, part of the output looks like:

```python
{
    "shape": (3, 3),
    "columns": ["age", "salary", "dept"],
    "numeric_cols": ["age", "salary"],
    "categorical_cols": ["dept"],
    "missing": {"age": 1, "salary": 0, "dept": 0}
}
```

---

### `format_context(ctx)`
Location: `agent.py:305`

What it does:

- turns the context dictionary into a single prompt-friendly string

Code:

```python
return "\n".join([
    f"Shape: {ctx['shape'][0]} rows x {ctx['shape'][1]} columns",
    f"Columns: {ctx['columns']}",
    f"Dtypes: {json.dumps(ctx['dtypes'], indent=2)}",
])
```

Inputs:

- `ctx`: output of `get_df_context()`

Returns:

- multi-line string

Dry run:

Input:

```python
{"shape": (3, 3), "columns": ["age", "salary", "dept"], ...}
```

Output starts like:

```text
Shape: 3 rows x 3 columns
Columns: ['age', 'salary', 'dept']
Dtypes: {
  "age": "float64",
  "salary": "int64",
  "dept": "object"
}
```

---

### `extract_code(text)`
Location: `agent.py:326`

What it does:

- extracts Python code from an LLM response
- prefers fenced code blocks
- falls back to a heuristic line-based extraction

Code:

```python
for pat in [r"```python\\s*\\n(.*?)```", r"```\\s*\\n(.*?)```"]:
    m = re.findall(pat, text, re.DOTALL)
    if m:
        return m[0].strip()
```

Inputs:

- `text`: raw LLM output

Returns:

- extracted code as a string

Dry run:

Input:

```text
Here is the code:

```python
result = df["salary"].mean()
```
```

Output:

```python
result = df["salary"].mean()
```

---

### `clean_code(code)`
Location: `agent.py:349`

What it does:

- strips imports and file-reading lines from generated code

Code:

```python
if s.startswith("import ") or s.startswith("from "):
    continue
if "read_csv" in s or "read_excel" in s:
    continue
```

Inputs:

- raw code string

Returns:

- safer cleaned code

Dry run:

Input:

```python
import pandas as pd
df = pd.read_csv("x.csv")
result = df["salary"].mean()
```

Output:

```python
result = df["salary"].mean()
```

---

### `extract_json(text)`
Location: `agent.py:362`

What it does:

- extracts JSON from model output
- supports raw JSON and fenced JSON blocks

Code:

```python
decoder = json.JSONDecoder()
parsed, _ = decoder.raw_decode(candidate[idx:])
if isinstance(parsed, (dict, list)):
    return parsed
```

Inputs:

- `text`: raw LLM output

Returns:

- parsed Python dict/list or `None`

Dry run:

Input:

```text
```json
{"confidence_score": 82, "should_refine_before_execution": false}
```
```

Output:

```python
{"confidence_score": 82, "should_refine_before_execution": False}
```

---

### `make_chain(prompt, llm)`
Location: `agent.py:388`

What it does:

- builds a LangChain LCEL pipeline

Code:

```python
return prompt | llm | StrOutputParser()
```

Inputs:

- `prompt`
- `llm`

Returns:

- runnable chain

Conceptual dry run:

1. `PANDAS_PROMPT` and `llm` are passed in.
2. The function creates a chain.
3. Later `run_chain()` calls `chain.invoke(...)`.

---

### `run_chain(chain, **kwargs)`
Location: `agent.py:393`

What it does:

- runs a chain safely
- always returns a string
- wraps chain errors as `LLM_ERROR: ...`

Code:

```python
try:
    result = chain.invoke(kwargs)
except Exception as e:
    return f"LLM_ERROR: {e}"
```

Inputs:

- `chain`
- prompt variables via `kwargs`

Returns:

- string result

Dry run:

If the chain returns an object with `.content`, this function returns:

```python
result.content
```

If the chain fails, it returns:

```python
"LLM_ERROR: <message>"
```

---

## 3. Code Execution Functions

### `execute_pandas_code(code, df)`
Location: `agent.py:410`

What it does:

- validates and executes pandas code
- captures `result`
- captures printed output if needed

Key code:

```python
validate_generated_code(code)
ns = _build_exec_namespace(df)
with redirect_stdout(buf):
    exec(code, ns)
result = ns.get("result", None)
```

Inputs:

- `code`
- `df`

Returns:

- success/error dictionary

Dry run:

Input code:

```python
result = float(df["salary"].mean())
```

Flow:

1. AST validation passes.
2. Restricted namespace is created.
3. Code runs with `exec`.
4. `result` becomes `123.333...`
5. Function returns:

```python
{
    "success": True,
    "output": "123.33333333333333",
    "data": 123.33333333333333,
    "type": "value",
}
```

Unsafe dry run:

Input:

```python
result = open("x.txt", "w")
```

Output:

```python
{"success": False, "error": "UnsafeCodeError: Call to `open` is blocked."}
```

---

### `execute_viz_code(code, df)`
Location: `agent.py:437`

What it does:

- validates and executes plotting code
- returns a matplotlib figure if plotting succeeds

Code:

```python
validate_generated_code(code)
ns = _build_exec_namespace(df, include_visualization=True)
exec(code, ns)
fig = plt.gcf()
```

Inputs:

- plotting `code`
- `df`

Returns:

- dict with success/error and figure

Dry run:

Input code:

```python
plt.figure(figsize=(6, 4))
sns.histplot(df["salary"].dropna())
```

Flow:

1. Validation passes.
2. Namespace exposes `plt` and `sns`.
3. Code runs.
4. `plt.gcf()` returns the current figure.
5. Function returns success with `figure`.

---

## 4. Agent Builder Functions

### `setup_pandas_agent(llm)`
Location: `agent.py:927`

What it does:

- builds all chains needed for pandas analysis
- returns the callable runtime function plus a LangChain `Tool`

Code:

```python
code_chain = make_chain(PANDAS_PROMPT, llm)
fix_chain = make_chain(ERROR_FIX_PROMPT, llm)
confidence_chain = make_chain(CONFIDENCE_PROMPT, llm)
critic_chain = make_chain(CRITIC_PROMPT, llm)
```

Returns:

- `run_pandas`
- `pandas_tool`

Why it exists:

- it bundles all pandas-analysis behavior in one place

---

### `match_column(user_col, columns)`
Nested inside: `setup_pandas_agent()`, location `agent.py:936`

What it does:

- asks the column-matching chain to repair a wrong column name

Code:

```python
raw = run_chain(column_chain, user_column=user_col, columns=str(columns))
parsed = extract_json(raw)
if parsed and parsed.get("confidence", 0) >= 60:
    return parsed.get("matched_column", user_col)
```

Dry run:

Input:

- `user_col="salry"`
- `columns=["age", "salary", "dept"]`

Possible output:

```python
"salary"
```

---

### `run_pandas(query, df)`
Nested inside: `setup_pandas_agent()`, location `agent.py:945`

What it does:

- full pandas-agent execution pipeline

Key code:

```python
raw = run_chain(code_chain, df_context=ctx_str, query=query)
code = clean_code(extract_code(raw))
result = execute_pandas_code(code, df)
```

Main steps:

1. build dataframe context
2. ask LLM for code
3. run confidence check
4. execute code
5. auto-fix on failure
6. run critic
7. run self-reflection

Dry run:

Query:

```text
average salary by dept
```

Possible LLM code:

```python
result = df.groupby("dept")["salary"].mean()
```

Execution result:

```python
dept
A    110.0
B    150.0
```

The returned dictionary also includes:

- `code`
- `logs`
- `critic`
- `reflection`

---

### `setup_viz_agent(llm)`
Location: `agent.py:1067`

What it does:

- builds the visualization generator, fixer, and recommendation chain

Code:

```python
viz_chain = make_chain(VIZ_PROMPT, llm)
fix_chain = make_chain(ERROR_FIX_PROMPT, llm)
adaptive_chain = make_chain(ADAPTIVE_VIZ_PROMPT, llm)
```

Returns:

- `run_viz`
- `viz_tool`
- `get_viz_recommendations`

---

### `get_viz_recommendations(query, df)`
Nested inside: `setup_viz_agent()`, location `agent.py:1073`

What it does:

- asks the LLM which charts are appropriate

Code:

```python
ctx_str = format_context(get_df_context(df))
raw = run_chain(adaptive_chain, query=query, df_context=ctx_str)
return extract_json(raw)
```

Conceptual dry run:

Query:

```text
suggest best visualizations
```

Possible output:

```python
{
    "recommended_plots": [
        {"type": "histogram", "columns": ["salary"], "reason": "numeric distribution"},
        {"type": "bar", "columns": ["dept"], "reason": "small categorical cardinality"},
    ]
}
```

---

### `run_viz(query, df)`
Nested inside: `setup_viz_agent()`, location `agent.py:1079`

What it does:

- generates visualization code
- executes it
- auto-fixes failures

Code:

```python
raw = run_chain(viz_chain, df_context=ctx_str, query=query)
code = clean_code(extract_code(raw))
result = execute_viz_code(code, df)
```

Dry run:

Query:

```text
plot salary distribution
```

Possible generated code:

```python
plt.figure(figsize=(10, 6))
sns.histplot(df["salary"].dropna(), kde=True)
plt.title("Salary Distribution")
```

Result:

- success
- matplotlib figure
- logs

---

## 5. Dataset-Level Analysis Functions

### `profile_dataset(llm, df)`
Location: `agent.py:1129`

What it does:

- gets one structured profile of the dataset

Code:

```python
ctx_str = format_context(get_df_context(df))
chain = make_chain(DATASET_PROFILING_PROMPT, llm)
raw = run_chain(chain, df_context=ctx_str)
result = extract_json(raw)
```

Returns:

- profile dict

Dry run:

Possible output:

```python
{
    "complexity_level": "medium",
    "data_quality_score": 78,
    "major_issues": ["missing age values"],
    "risk_areas": ["high_missing"],
    "analysis_recommendations": ["check missing-value handling"],
}
```

---

### `generate_deep_eda(llm, df, profiling=None)`
Location: `agent.py:1150`

What it does:

- creates a lighter-weight, high-level EDA summary

Code:

```python
profiling_summary = json.dumps(profiling, indent=2) if profiling else "Not available"
raw = run_chain(chain, df_context=ctx_str, profiling_summary=profiling_summary)
result = extract_json(raw)
```

Returns:

- dict with summary, findings, risks, opportunities, and follow-ups

Conceptual dry run:

Possible output:

```python
{
    "executive_summary": "This dataset is small and mostly clean.",
    "key_findings": ["salary has moderate spread"],
    "data_quality_risks": [{"issue": "missing age", "evidence": "1 null", "impact": "affects age-based analysis"}],
    "analysis_opportunities": ["compare salary by dept"],
    "recommended_followups": ["impute age or filter null rows"],
    "suggested_questions": ["Which dept has the highest average salary?"],
}
```

---

### `setup_planner(llm)`
Location: `agent.py:1179`

What it does:

- builds the strategic planning function used in chat

Code:

```python
plan_chain = make_chain(STRATEGIC_PLANNER_PROMPT, llm)
```

Returns:

- nested `plan()` function

---

### `plan(query, df, profiling=None)`
Nested inside: `setup_planner()`, location `agent.py:1183`

What it does:

- decides whether a query needs pandas, visualization, or both

Code:

```python
raw = run_chain(plan_chain, query=query, df_context=ctx_str, profiling_summary=prof_str)
parsed = extract_json(raw)
```

Fallback code:

```python
needs_viz = any(w in q for w in ["plot", "chart", "graph", ...])
```

Dry run:

Query:

```text
plot salary by dept
```

Possible output:

```python
{
    "needs_pandas": True,
    "needs_visualization": True,
    "pandas_query": "compute salary by dept",
    "viz_query": "bar chart of salary by dept",
    "explanation": "I will summarize the grouped metric and visualize it.",
}
```

---

## 6. Enterprise EDA Functions

### `build_enterprise_fallback_plan(df)`
Location: `agent.py:1222`

What it does:

- creates a structured backup plan if enterprise-plan JSON fails

Code:

```python
num_cols = list(df.select_dtypes(include=[np.number]).columns)
cat_cols = list(df.select_dtypes(include=["object", "category"]).columns)
```

Behavior:

- always adds overview and quality tasks
- adds statistics and outlier tasks if numeric columns exist
- adds correlation if at least two numeric columns exist
- adds categorical analysis if categorical columns exist
- always adds a risk task

Dry run:

For the sample dataframe:

- numeric columns: `["age", "salary"]`
- categorical columns: `["dept"]`

The plan includes:

- overview
- quality
- statistics
- outliers
- correlation
- categorical
- risk

---

### `enterprise_eda(llm, df, progress_callback=None)`
Location: `agent.py:1283`

What it does:

- runs the full enterprise EDA pipeline

Key code:

```python
plan_raw = run_chain(plan_chain, df_context=ctx_str)
step_chain = make_chain(ENTERPRISE_STEP_PROMPT, llm)
interp_chain = make_chain(ENTERPRISE_INTERPRETATION_PROMPT, llm)
```

High-level stages:

1. plan tasks
2. generate code per task
3. execute with retries
4. serialize results
5. interpret all results

Conceptual dry run:

1. Planning returns 6 tasks.
2. Task 1 computes overview metrics successfully.
3. Task 2 fails on first attempt due to a wrong column assumption.
4. Error-fix prompt repairs the code.
5. Re-run succeeds.
6. After all tasks finish, results are formatted and sent to the interpretation model.
7. Final output contains:
   - `report`
   - `computed_data`
   - `plan`
   - `logs`

---

## 7. Result Formatting Helpers

### `_make_serializable(obj)`
Location: `agent.py:1445`

What it does:

- converts pandas/numpy objects into plain Python types for JSON-safe storage

Code:

```python
if isinstance(obj, pd.DataFrame):
    return obj.to_dict()
if isinstance(obj, (np.integer,)):
    return int(obj)
```

Dry run:

Input:

```python
pd.Series({"A": 110.0, "B": 150.0})
```

Output:

```python
{"A": 110.0, "B": 150.0}
```

---

### `_summarize_results(all_results)`
Location: `agent.py:1468`

What it does:

- compresses completed enterprise task results into a short string for the next LLM step

Code:

```python
if info.get("error"):
    parts.append(f"• {name}: FAILED — {info['error'][:100]}")
else:
    data_str = json.dumps(data, default=str)
```

Dry run:

Input:

```python
{
    "overview": {"task_name": "Overview", "data": {"rows": 3}},
    "quality": {"task_name": "Quality", "error": "Empty code generated"},
}
```

Output:

```text
• Overview: {"rows": 3}
• Quality: FAILED — Empty code generated
```

---

### `_format_all_results(all_results)`
Location: `agent.py:1484`

What it does:

- creates a bigger formatted evidence block for the enterprise interpretation step

Code:

```python
parts.append(f"TASK: {name}")
parts.append("STATUS: ✅ SUCCESS")
parts.append("COMPUTED RESULTS:")
```

Dry run:

Input:

```python
{"overview": {"task_name": "Overview", "data": {"rows": 3, "cols": 3}}}
```

Output begins like:

```text
============================================================
TASK: Overview
============================================================
STATUS: ✅ SUCCESS
COMPUTED RESULTS:
{
  "rows": 3,
  "cols": 3
}
```

---

## 8. Feature And Script Generation Functions

### `llm_feature_suggestions(llm, df)`
Location: `agent.py:1506`

What it does:

- asks the LLM for feature engineering ideas

Code:

```python
chain = make_chain(FEATURE_PROMPT, llm)
raw = run_chain(chain, df_context=ctx_str)
result = extract_json(raw)
```

Returns:

- dict with feature suggestions and transformation notes

Conceptual dry run:

Possible output:

```python
{
    "feature_suggestions": [
        {"name": "salary_per_age", "description": "salary divided by age", "code": "df['salary_per_age'] = df['salary'] / df['age']"}
    ],
    "transformations": ["impute missing age before ratio features"],
    "scaling_recommendations": ["standardize salary-related features"],
    "dimensionality_notes": "dataset is small; feature explosion is unnecessary",
}
```

---

### `generate_eda_script(llm, df)`
Location: `agent.py:1518`

What it does:

- asks the LLM for a complete Python EDA script

Code:

```python
chain = make_chain(EDA_SCRIPT_PROMPT, llm)
raw = run_chain(chain, df_context=ctx_str)
return extract_code(raw)
```

Returns:

- Python script string

Conceptual dry run:

1. Context string is built.
2. Script prompt asks for a notebook-friendly EDA script.
3. LLM returns code.
4. `extract_code()` removes markdown fences.
5. Clean script text is returned to the UI.

---

## 9. Main Orchestration Function

### `handle_chat(query, df, llm, pandas_fn, viz_fn, planner_fn, profiling=None)`
Location: `agent.py:1529`

What it does:

- orchestrates the complete chat workflow

Key code:

```python
plan = planner_fn(query, df, profiling)
pr = pandas_fn(pq, df)
vr = viz_fn(vq, df)
```

Main behavior:

1. calls planner
2. runs pandas agent if needed
3. stores critic and reflection output
4. runs follow-up analysis if critic says the first answer is insufficient
5. runs viz agent if needed
6. can auto-trigger a chart if reflection recommends one

Dry run:

Query:

```text
show the average salary by dept and plot it
```

Possible flow:

1. planner says both pandas and visualization are needed
2. `pandas_fn()` returns grouped averages
3. critic says result is sufficient
4. `viz_fn()` returns a bar chart
5. final `result` contains:
   - `plan`
   - `pandas_result`
   - `viz_result`
   - `critic`
   - `reflection`
   - `logs`

---

## 10. Practical Reading Order For `agent.py`

If you want to understand the file efficiently, read functions in this order:

1. `get_df_context()`
2. `format_context()`
3. `extract_code()`
4. `extract_json()`
5. `validate_generated_code()`
6. `execute_pandas_code()`
7. `execute_viz_code()`
8. `setup_pandas_agent()`
9. `setup_viz_agent()`
10. `setup_planner()`
11. `handle_chat()`
12. `enterprise_eda()`

That order matches how the runtime actually behaves from input to output.

---

## 11. One-Screen Summary

```text
create_llm()                 -> create model client
get_df_context()             -> build safe dataframe summary
format_context()             -> convert summary to prompt text
extract_code()/extract_json()-> parse LLM output
validate_generated_code()    -> block unsafe code
execute_pandas_code()        -> run analysis code
execute_viz_code()           -> run chart code
setup_pandas_agent()         -> build pandas analysis pipeline
setup_viz_agent()            -> build visualization pipeline
profile_dataset()            -> rate quality and complexity
generate_deep_eda()          -> lightweight high-level EDA
setup_planner()              -> route user query
enterprise_eda()             -> full multi-step enterprise analysis
llm_feature_suggestions()    -> ML feature ideas
generate_eda_script()        -> full EDA script
handle_chat()                -> end-to-end chat orchestration
```

---

## 12. Final Note

Some functions in `agent.py` are deterministic helpers, so their dry runs are exact.
Other functions are LLM-driven, so their dry runs are conceptual examples that show the expected flow rather than a guaranteed exact output.
