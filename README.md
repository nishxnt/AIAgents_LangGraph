# 🧠 Essay Writer Agent (LangGraph)

A controllable, research-aware writing agent built during the **[AI Agents in LangGraph (Coursera)](https://www.coursera.org/learn/ai-agents-in-langgraph/ungradedLti/DbkmB/ai-agents-in-langgraph)** project-based course.  
It plans, researches, writes, and self-critiques essays in a loop using **LangGraph** + **LangChain**.

> This repo contains the project notebook `EssayWriter_LangGraph.ipynb` and (optionally) a tiny UI helper to run the agent interactively.

---

## ✨ What it does

- **Plan** — creates a high-level outline for the requested essay.
- **Research** — turns the plan/critique into 3 focused web queries (via Tavily) and pulls back short snippets to ground the draft.
- **Generate** — writes a 5-paragraph essay using the outline and research snippets.
- **Reflect** — critiques the essay like a teacher and recommends concrete revisions.
- **Revise in a loop** — repeats research → generate based on the critique until `max_revisions` is reached.
- **Persist** — uses a `SqliteSaver` checkpointer so conversation threads can be resumed.

---

## 🧱 Core pieces

### Agent state
```python
class AgentState(TypedDict):
    task: str
    plan: str
    draft: str
    critique: str
    content: Annotated[List[str], operator.add]  # research snippets
    max_revisions: int
    revision_number: int
```

### Prompts (summarized)
- **PLAN_PROMPT**: “Write an outline for the user’s essay topic.”
- **WRITER_PROMPT**: “Write the best 5-paragraph essay. If critique is present, produce a revised version. You can use: {content}”
- **REFLECTION_PROMPT**: “Grade the essay and provide detailed, actionable feedback.”
- **RESEARCH_*_PROMPT**: “Return up to 3 search queries to gather relevant information.”

### Nodes
- `planner` → outline
- `research_plan` → queries from the task; fetch snippets
- `generate` → essay draft (increments `revision_number`)
- `reflect` → critique of draft
- `research_critique` → queries from critique; fetch more snippets

### Control flow (LangGraph)
```
planner ─→ research_plan ─→ generate ──┐
                                       │
                      reflect ◀─┬───────┘
                                │
                    research_critique
                                │
                             generate
```
`generate` has a conditional edge:
- continue to `reflect` until `revision_number > max_revisions`
- else `END`

---

## 🛠️ Setup

### 1) Clone & create environment
```bash
git clone <your-repo-url>
cd <your-repo-folder>

# (optional) create a virtual env
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -U pip

# Core libs
pip install langgraph langchain-core langchain-openai tavily-python python-dotenv ipython pydantic==1.* gradio
```

> Notes  
> - `pydantic==1.*` is used because the notebook imports `langchain_core.pydantic_v1`.  
> - `gradio` is only needed if you run the optional UI.

### 3) Environment variables
Create a `.env` file in the project root:
```dotenv
OPENAI_API_KEY=sk-...
TAVILY_API_KEY=tvly-...
```

---

## ▶️ How to run

### Option A — Jupyter Notebook
Open and run all cells in:
```
EssayWriter_LangGraph.ipynb
```

### Option B — Minimal Python snippet
If you prefer a script, this mirrors the notebook’s core behavior:

```python
from dotenv import load_dotenv; load_dotenv()

import operator
from typing import TypedDict, Annotated, List

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver

from langchain_core.pydantic_v1 import BaseModel
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

from tavily import TavilyClient
import os

# ----- Model & tools
model = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
tavily = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
memory = SqliteSaver.from_conn_string(":memory:")

# ----- State
class AgentState(TypedDict):
    task: str
    plan: str
    draft: str
    critique: str
    content: Annotated[List[str], operator.add]
    max_revisions: int
    revision_number: int

# ----- Prompts
PLAN_PROMPT = """You are an expert writer tasked with writing a high level outline of an essay.
Write such an outline for the user provided topic. Give an outline of the essay along with any relevant notes
or instructions for the sections."""
WRITER_PROMPT = """You are an essay assistant tasked with writing excellent 5-paragraph essays.
Generate the best essay possible for the user's request and the initial outline.
If the user provides critique, respond with a revised version of your previous attempts.
Utilize all the information below as needed:

------

{content}"""
REFLECTION_PROMPT = """You are a teacher grading an essay submission.
Generate critique and recommendations for the user's submission.
Provide detailed recommendations, including requests for length, depth, style, etc."""
RESEARCH_PLAN_PROMPT = """You are a researcher charged with providing information that can
be used when writing the following essay. Generate a list of search queries that will gather
any relevant information. Only generate 3 queries max."""
RESEARCH_CRITIQUE_PROMPT = """You are a researcher charged with providing information that can
be used when making any requested revisions (as outlined below).
Generate a list of search queries that will gather any relevant information. Only generate 3 queries max."""

# ----- Structured type for queries
class Queries(BaseModel):
    queries: List[str]

# ----- Nodes
def plan_node(state: AgentState):
    msgs = [SystemMessage(content=PLAN_PROMPT), HumanMessage(content=state["task"])]
    resp = model.invoke(msgs)
    return {"plan": resp.content}

def research_plan_node(state: AgentState):
    queries = model.with_structured_output(Queries).invoke([
        SystemMessage(content=RESEARCH_PLAN_PROMPT),
        HumanMessage(content=state["task"])
    ])
    content = state.get("content") or []
    for q in queries.queries:
        r = tavily.search(query=q, max_results=2)
        for item in r["results"]:
            content.append(item["content"])
    return {"content": content}

def generation_node(state: AgentState):
    content = "\n\n".join(state.get("content") or [])
    msgs = [
        SystemMessage(content=WRITER_PROMPT.format(content=content)),
        HumanMessage(content=f'{state["task"]}\n\nHere is my plan:\n\n{state["plan"]}')
    ]
    resp = model.invoke(msgs)
    return {"draft": resp.content, "revision_number": state.get("revision_number", 1) + 1}

def reflection_node(state: AgentState):
    msgs = [SystemMessage(content=REFLECTION_PROMPT), HumanMessage(content=state["draft"])]
    resp = model.invoke(msgs)
    return {"critique": resp.content}

def research_critique_node(state: AgentState):
    queries = model.with_structured_output(Queries).invoke([
        SystemMessage(content=RESEARCH_CRITIQUE_PROMPT),
        HumanMessage(content=state["critique"])
    ])
    content = state.get("content") or []
    for q in queries.queries:
        r = tavily.search(query=q, max_results=2)
        for item in r["results"]:
            content.append(item["content"])
    return {"content": content}

def should_continue(state: AgentState):
    if state["revision_number"] > state["max_revisions"]:
        return END
    return "reflect"

# ----- Graph
builder = StateGraph(AgentState)
builder.add_node("planner", plan_node)
builder.add_node("research_plan", research_plan_node)
builder.add_node("generate", generation_node)
builder.add_node("reflect", reflection_node)
builder.add_node("research_critique", research_critique_node)

builder.set_entry_point("planner")

builder.add_edge("planner", "research_plan")
builder.add_edge("research_plan", "generate")
builder.add_edge("reflect", "research_critique")
builder.add_edge("research_critique", "generate")

builder.add_conditional_edges("generate", should_continue, {END: END, "reflect": "reflect"})

graph = builder.compile(checkpointer=memory)

# ----- Run
thread = {"configurable": {"thread_id": "demo"}}
for update in graph.stream(
    {"task": "Explain the difference between LangChain and LangSmith.", "max_revisions": 2, "revision_number": 1},
    thread
):
    print(update)
print("Done.")
```

### Option C — Simple UI (optional)
If you have `helper.py` (with `ewriter()` and `writer_gui()` as in the notebook), you can launch the small Gradio app:
```python
from helper import ewriter, writer_gui
MultiAgent = ewriter()           # wraps the same graph as above
app = writer_gui(MultiAgent.graph)
app.launch()
```

---

## 🧪 Example call (notebook cell)
```python
thread = {"configurable": {"thread_id": "1"}}
for s in graph.stream({
    "task": "what is the difference between langchain and langsmith",
    "max_revisions": 2,
    "revision_number": 1,
}, thread):
    print(s)
```

---

## 📁 Suggested structure
```
.
├── EssayWriter_LangGraph.ipynb
├── helper.py                # (optional UI helpers)
├── .env.example             # template for keys
├── README.md
└── requirements.txt
```

**`requirements.txt` (example)**
```
langgraph
langchain-core
langchain-openai
tavily-python
python-dotenv
ipython
pydantic==1.*
gradio
```

---

## 🔐 Keys & privacy

- Never commit your real `.env`. Add `.env` to `.gitignore`.
- Put example placeholders in `.env.example` (`OPENAI_API_KEY=your-key-here`, `TAVILY_API_KEY=your-key-here`).

---

## 🙌 Credits

Built as part of **“AI Agents in LangGraph”** on Coursera.  
Big thanks to the LangChain/LangGraph ecosystem!
