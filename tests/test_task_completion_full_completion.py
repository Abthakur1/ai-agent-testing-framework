import pytest
from deepeval.test_case import LLMTestCase

from src.goldens import GOLDENS


@pytest.mark.llm
def test_full_completion(task_completion_metric, evaluation_reporter, travel_agent):
    query = (
        "What is temperature in Delhi "
        "and convert 100 USD to INR?"
    )

    output = travel_agent.execute(query)

    test_case = LLMTestCase(
        input=query,
        actual_output=output,
        expected_output="""
        The response must contain:
        1. Delhi temperature
        2. Conversion of 100 USD to INR
        """
    )

    task_completion_metric.measure(test_case)
    evaluation_reporter.record_case(
        input=query,
        actual_output=output,
        expected_output=test_case.expected_output,
        metrics=[task_completion_metric],
    )
    assert task_completion_metric.score >= task_completion_metric.threshold


@pytest.mark.parametrize("golden", GOLDENS, ids=lambda golden: golden.input)
def test_agent_routes_queries_from_golden_dataset(
    golden, evaluation_reporter, travel_agent
):
    output, tool_calls = travel_agent.execute_with_trace(golden.input)
    matches_expected = output == golden.expected_output
    evaluation_reporter.record_case(
        input=golden.input,
        actual_output=output,
        expected_output=golden.expected_output,
        tool_calls=tool_calls,
        expected_tools=golden.expected_tools,
        checks=[
            {"name": "exact_output_match", "passed": matches_expected}
        ],
    )
    assert matches_expected, f"Unexpected output for input: {golden.input}"