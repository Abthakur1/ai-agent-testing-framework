# AI Agent Testing Framework with DeepEval, Ollama & PyTest

## Overview

This project demonstrates how to test AI Agents using a combination of:

- DeepEval
- Ollama
- Qwen 2.5 (LLM-as-a-Judge)
- PyTest
- Golden Test Datasets

The framework evaluates whether an AI Agent successfully completes a user task, uses the correct tools, and generates the expected outcome.

Unlike traditional automation testing, AI Agent testing focuses on behavior evaluation rather than exact string matching.

---

# Key Features

✅ AI Agent Implementation

✅ Tool Calling Support

✅ Golden Dataset Testing

✅ LLM-as-a-Judge Evaluation

✅ Task Completion Metric

✅ PyTest Integration

✅ Local Execution using Ollama

✅ No OpenAI API Cost

✅ Fully Offline Evaluation

---

# Architecture

User Request
↓
AI Agent
↓
Tool Execution
↓
Agent Response + Execution Trace
↓
DeepEval Evaluation
↓
Qwen 2.5 Judge Model
↓
Pass / Fail Result

---

# Technology Stack

| Component | Technology |
|------------|------------|
| Programming Language | Python |
| Testing Framework | PyTest |
| Evaluation Framework | DeepEval |
| Judge Model | Qwen 2.5 |
| LLM Runtime | Ollama |
| Test Dataset | Golden Dataset |
| Assertions | PyTest Assertions |

---

# Project Structure

```text
ai-agent-testing-framework/
│
├── agent.py
├── metrics.py
├── golden_dataset.py
├── requirements.txt
├── README.md
│
├── tests/
│   ├── test_task_completion.py
│
├── data/
│   └── golden_dataset.json
│
└── reports/
```

---

# Prerequisites

Install:

- Python 3.10+
- Git
- Ollama

Verify Python:

```bash
python --version
```

Verify Git:

```bash
git --version
```

Verify Ollama:

```bash
ollama --version
```

---

# Clone Repository

```bash
git clone https://github.com/your-username/ai-agent-testing-framework.git

cd ai-agent-testing-framework
```

---

# Create Virtual Environment

Windows:

```bash
python -m venv .venv
```

Activate:

```bash
.venv\Scripts\activate
```

Mac/Linux:

```bash
source .venv/bin/activate
```

---

# Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Install Qwen 2.5 Judge Model

Download model:

```bash
ollama pull qwen2.5:7b
```

Verify installation:

```bash
ollama list
```

Expected:

```text
qwen2.5:7b
```

---

# Start Ollama Server

Open Terminal 1:

```bash
ollama serve
```

Expected:

```text
Listening on 127.0.0.1:11434
```

---

# Verify Ollama Server

Open Terminal 2:

```bash
curl http://localhost:11434/api/tags
```

Expected response:

```json
{
  "models":[]
}
```

or

```json
{
  "models":[
    {
      "name":"qwen2.5:7b"
    }
  ]
}
```

---

# Verify Judge Model

Run:

```bash
ollama run qwen2.5:7b
```

Example:

```text
>>> What is AI Testing?
```

If you receive a response, the judge model is ready.

---

# Run Tests

Execute all tests:

```bash
pytest tests -v
```

Execute a specific test:

```bash
pytest tests/test_task_completion.py -v
```

---

# Sample Test Case

```python
test_case = LLMTestCase(
    input="Book a flight from Delhi to Mumbai tomorrow",
    actual_output=actual_output,
    expected_output="Flight booking successfully completed.",
    retrieval_context=retrieval_context
)

metric.measure(test_case)

assert metric.score >= 0.80
```

---

# Evaluation Process

The framework evaluates:

- Was the task completed?
- Were the correct tools used?
- Was important information captured?
- Was the response useful for the user?

The judge model assigns a score between:

```text
0.0 - 1.0
```

Example:

```text
Task Completion Score: 0.92
PASSED
```

---

# Example Test Output

```text
tests/test_task_completion.py::test_booking_completion

Task Completion Score: 0.91

PASSED
```

---

# Why LLM-as-a-Judge?

Traditional testing compares exact strings:

```text
Expected == Actual
```

This approach fails for AI Agents because multiple responses can be correct.

Example:

Response A:
"The flight has been successfully booked."

Response B:
"Your Mumbai flight reservation is complete."

Both are valid.

LLM-based evaluation enables semantic assessment instead of strict text matching.

---

# Future Enhancements

- Tool Correctness Metric
- Hallucination Detection
- Faithfulness Evaluation
- Multi-Agent Workflows
- CI/CD Integration
- GitHub Actions Support
- Agent Observability Dashboard
- RAG Evaluation Testing

---

# Learning Objectives

This project demonstrates practical implementation of:

- AI Agent Testing
- DeepEval Metrics
- Golden Dataset Validation
- PyTest Integration
- Offline LLM Evaluation
- Ollama Model Hosting
- LLM-as-a-Judge Concepts

---

# Author

Abhishek Thakur

Test Automation Leader | Quality Engineering Mentor | AI Testing Enthusiast

LinkedIn:
https://www.linkedin.com/in/abhishek-thakur

---

# Disclaimer

This project is intended for educational and learning purposes. The implementation showcases core concepts of AI Agent evaluation and can be extended for production-grade AI testing frameworks.