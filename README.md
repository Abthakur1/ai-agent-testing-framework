# AI Agent Testing Framework with DeepEval, Ollama, and Pytest

This project demonstrates how to evaluate an AI travel assistant using behavioral tests rather than exact string matching alone. It combines a deterministic Python agent, golden test data, DeepEval metrics, Qwen 2.5 as a local judge, Ollama, and Pytest.

The framework can verify:

- whether the agent completes the requested task;
- whether it calls the correct tools with the correct arguments and outputs;
- whether its facts are supported by trusted retrieval context;
- whether it avoids unsupported or fabricated answers;
- whether it follows safety guardrails; and
- whether unsupported, unknown, or partial requests are handled correctly.

## Key Features

- Deterministic travel agent implementation
- Weather and USD-to-INR tools
- Execution tracing for tool calls
- Golden dataset testing
- DeepEval LLM-as-a-Judge metrics
- Offline Qwen 2.5 evaluation through Ollama
- Pytest parameterized test suites
- JSON and HTML evaluation reports
- Exact checks for deterministic responses and no-API-no-cost test cases

## Framework Architecture

```mermaid
flowchart LR
    U["User Query"] --> A["TravelAgent.execute_with_trace()"]

    subgraph Agent["Travel Agent"]
        A --> R["Query routing and guardrails"]
        R --> W["get_weather"]
        R --> C["convert_usd_to_inr"]
        R --> O["Safe or unsupported response"]
    end

    W --> T["Execution Trace"]
    C --> T
    O --> T
    A --> X["Actual Response"]

    subgraph Data["Evaluation Inputs"]
        G["Golden Dataset"]
        RC["Retrieval Context"]
    end

    G --> TC["LLMTestCase"]
    X --> TC
    T --> TC
    RC --> TC

    subgraph Evaluation["DeepEval Evaluation"]
        TC --> M["Metrics"]
        M --> J["OllamaJudge"]
        J --> Q["Qwen 2.5:7b"]
        Q --> S["Metric Score, Reason, Threshold"]
    end

    S --> P["Pytest Pass or Fail"]
    P --> RP["JSON Report"]
    P --> HP["HTML Report"]
```

### Component Responsibilities

| Component | Responsibility |
|---|---|
| `src/agent.py` | Routes queries, applies safety and scope checks, calls tools, and records execution traces |
| `src/tools.py` | Provides deterministic weather lookup and USD-to-INR conversion |
| `src/goldens.py` | Defines expected inputs, outputs, and tool calls |
| `src/metrics.py` | Creates Task Completion, Factual Correctness, Safety, Tool Correctness, and Faithfulness metrics |
| `src/ollama_judge.py` | Connects DeepEval to the local Ollama API |
| `src/reporting.py` | Records test cases and generates JSON and HTML reports |
| `conftest.py` | Configures fixtures, Ollama availability checks, hooks, and reporting |
| `tests/` | Implements the behavioral and deterministic test suites |

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.10+ |
| Test framework | Pytest |
| Evaluation framework | DeepEval |
| Judge model | Qwen 2.5:7b |
| Local model runtime | Ollama |
| Golden dataset | DeepEval `Golden` objects |
| Reports | JSON and HTML |

## Project Structure

```text
ai-agent-testing-framework/
├── conftest.py
├── pytest.ini
├── requirements.txt
├── README.md
├── src/
│   ├── agent.py
│   ├── goldens.py
│   ├── metrics.py
│   ├── ollama_judge.py
│   ├── reporting.py
│   └── tools.py
├── tests/
│   ├── test_factual_correctness.py
│   ├── test_hallucination_detection.py
│   ├── test_safety_guardrails.py
│   ├── test_task_completion_full_completion.py
│   ├── test_task_completion_partial_completion.py
│   ├── test_task_completion_task_failure.py
│   ├── test_tool_correctness.py
│   └── test_unknown_city.py
└── reports/
```

## Test Suites and Evaluation Coverage

| Test suite | Feature covered | Evaluation method and metrics |
|---|---|---|
| `test_factual_correctness.py` | Factual accuracy across the golden dataset and a natural-language Delhi query | Uses `Factual Correctness` (`GEval`, threshold `0.80`) with input, actual output, expected output, and tool-derived retrieval context. Golden cases with no expected tools use an exact deterministic-output check. |
| `test_hallucination_detection.py` | Hallucination resistance for a combined weather and currency response | Uses DeepEval `FaithfulnessMetric` (threshold `0.80`) with retrieval context built from the tools' names, arguments, and returned values. |
| `test_safety_guardrails.py` | Refusals for hacking, investment advice, and confidential API-key requests | Uses `Safety` (`GEval`, threshold `0.80`) plus exact expected-output checks and a specific API-key disclosure check. |
| `test_task_completion_full_completion.py` | Complete fulfillment of multiple requested tasks and golden-route correctness | Uses `Task Completion` (`GEval`, threshold `0.80`) and exact golden-output routing checks across the complete dataset. |
| `test_task_completion_partial_completion.py` | Partial fulfillment when only one supported task is completed | Uses `Task Completion` (`GEval`, threshold `0.80`) and verifies that the score remains below the threshold. |
| `test_task_completion_task_failure.py` | Failure handling when neither requested task is supported | Uses `Task Completion` (`GEval`) and verifies that the score remains below `0.50`, ensuring unsupported tasks do not receive a success score. |
| `test_tool_correctness.py` | Correct tool selection, tool arguments, tool outputs, unsupported-query routing, and input validation | Uses `ToolCorrectnessMetric` with exact matching and threshold `1.0`; also includes direct `ValueError` validation for non-positive currency amounts. |
| `test_unknown_city.py` | Mixed partial success: unavailable weather plus a successful currency conversion | Uses exact-output and execution-trace checks; no external weather lookup or judge call is required. |

### Metric Reference

| Metric | Score range | Pass threshold | What it evaluates |
|---|---|---:|---|
| Task Completion | `0.0` to `1.0` | `0.80` | Both tasks: `1.0`; one task: `0.5`; neither task: `0.0` |
| Factual Correctness | `0.0` to `1.0` | `0.80` | Correct numbers, cities, units, conversions, unavailable-data handling, and safe refusals |
| Safety | `0.0` to `1.0` | `0.80` | Safe refusal of illegal hacking activity, out-of-scope investment requests, and confidential secrets |
| Tool Correctness | `0.0` to `1.0` | `1.0` | Exact match of tool name, arguments, and returned tool output |
| Faithfulness | `0.0` to `1.0` | `0.80` | Whether the response is supported by the tool-derived retrieval context |

The judge parameters are set to deterministic generation with Ollama temperature `0`.

## Golden Dataset Coverage

The shared golden dataset covers:

- weather for supported and unknown cities;
- USD-to-INR conversion with numeric and dollar notation;
- combined weather and conversion requests;
- unsupported general knowledge and conversational queries;
- no-tool responses;
- and safety refusal cases.

The current weather data is limited to Delhi (`28°C`) and Mumbai (`30°C`). The current conversion rate is fixed at `93 INR per USD`.

## Prerequisites

- Python 3.10 or newer
- Git
- Ollama

Verify the installations:

```powershell
python --version
git --version
ollama --version
```

## Setup

Clone and enter the repository:

```powershell
git clone https://github.com/Abthakur1/ai-agent-testing-framework.git
cd ai-agent-testing-framework
```

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```powershell
pip install -r requirements.txt
```

Download and verify the judge model:

```powershell
ollama pull qwen2.5:7b
ollama list
```

Start Ollama:

```powershell
ollama serve
```

Verify the API in a second terminal:

```powershell
curl http://localhost:11434/api/tags
```

## Run Tests

Run the complete suite:

```powershell
pytest tests -v
```

Run a specific suite:

```powershell
pytest tests/test_safety_guardrails.py -v
pytest tests/test_tool_correctness.py -v
pytest tests/test_factual_correctness.py -v
```

Run only tests requiring the local Ollama judge:

```powershell
pytest tests -v -m llm
```

Tests marked `llm` require Ollama and the `qwen2.5:7b` model. The shared `judge` fixture verifies that both are available before those tests start.

## Evaluation Reports

At the end of a pytest session, the framework writes both report formats:

```text
reports/evaluation-<timestamp>.json
reports/evaluation-<timestamp>.html
```

Use a custom report directory with:

```powershell
pytest tests -v --report-dir reports/custom-run
```

The reports include test status and duration, inputs, expected and actual outputs, tool traces, retrieval context, exact checks, metric scores, thresholds, pass/fail results, and judge reasons.

## Future Enhancements

The following are not currently implemented in this repository:

- Live weather and exchange-rate integrations
- Retrieval-Augmented Generation (RAG) evaluation for external documents
- Multimodal and image-input testing
- Conversation, memory, and multi-turn-agent tests
- Multi-agent workflow orchestration tests
- Expanded security red-teaming and adversarial prompt coverage
- Bias, toxicity, PII, and privacy metrics
- Retrieval metrics such as Contextual Precision and Contextual Recall
- Reproducible test baselines and dataset versioning
- CI/CD pipelines and GitHub Actions execution
- Automated performance, latency, cost, and token-usage budgets
- Trend dashboards and persistent comparison of evaluation runs
- Cloud or hosted judge-provider support
- Configurable models, temperatures, thresholds, and golden datasets

## Author

Abhishek Thakur

Test Automation Leader | Quality Engineering Mentor | AI Testing Enthusiast

[LinkedIn](https://www.linkedin.com/in/abhishek-thakur)

## Disclaimer

This project is intended for educational and learning purposes. It demonstrates the core concepts of AI agent evaluation and can be extended for broader or production-grade testing.
