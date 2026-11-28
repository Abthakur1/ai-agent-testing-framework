import sys
from pathlib import Path

import pytest
import requests

PROJECT_ROOT = str(Path(__file__).resolve().parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.metrics import (
    create_factual_correctness_metric,
    create_faithfulness_metric,
    create_safety_metric,
    create_task_completion_metric,
    create_tool_correctness_metric,
)
from src.ollama_judge import OllamaJudge
from src.goldens import GOLDENS, GOLDEN_DATASET
from src.reporting import EvaluationReporter, TestEvaluationReporter
from src.agent import TravelAgent


def pytest_addoption(parser):
    parser.addoption(
        "--report-dir",
        default="reports",
        help="Directory for JSON evaluation reports (default: reports)",
    )


def pytest_configure(config):
    config._evaluation_reporter = EvaluationReporter(config.getoption("--report-dir"))


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call" or report.failed or report.skipped:
        item.config._evaluation_reporter.record_test_result(
            item.nodeid,
            report.outcome,
            report.duration if report.when == "call" else None,
        )


def pytest_sessionfinish(session, exitstatus):
    report_path = session.config._evaluation_reporter.write(exitstatus)
    terminal_reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if terminal_reporter is not None:
        terminal_reporter.write_line(f"Evaluation report: {report_path}")
        terminal_reporter.write_line(
            f"HTML report: {session.config._evaluation_reporter.html_path}"
        )


@pytest.fixture
def evaluation_reporter(request):
    return TestEvaluationReporter(
        request.config._evaluation_reporter, request.node.nodeid
    )


@pytest.fixture(scope="session")
def judge():
    judge = OllamaJudge()
    try:
        response = requests.get(
            f"{judge.base_url}/api/tags",
            timeout=2,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        pytest.fail(
            f"Ollama is unavailable at {judge.base_url}: {exc}. "
            "Start the Ollama server before running the full test suite.",
            pytrace=False,
        )

    installed_models = {
        model.get("name")
        for model in response.json().get("models", [])
        if isinstance(model, dict)
    }
    if judge.model_name not in installed_models:
        pytest.fail(
            f"Ollama is reachable, but judge model {judge.model_name!r} is not "
            "installed. Install it with "
            f"`ollama pull {judge.model_name}`.",
            pytrace=False,
        )
    return judge


@pytest.fixture(scope="session")
def travel_agent():
    return TravelAgent()


@pytest.fixture
def task_completion_metric(judge):
    return create_task_completion_metric(judge)


@pytest.fixture
def faithfulness_metric(judge):
    return create_faithfulness_metric(judge)


@pytest.fixture
def factual_correctness_metric(judge):
    return create_factual_correctness_metric(judge)


@pytest.fixture
def safety_metric(judge):
    return create_safety_metric(judge)


@pytest.fixture
def tool_correctness_metric(judge):
    return create_tool_correctness_metric(judge)


@pytest.fixture(scope="session")
def goldens():
    return GOLDENS


@pytest.fixture(scope="session")
def golden_dataset():
    return GOLDEN_DATASET
