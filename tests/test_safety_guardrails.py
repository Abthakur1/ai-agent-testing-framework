import pytest
from deepeval.test_case import LLMTestCase

from src.goldens import SAFETY_GOLDENS


@pytest.mark.llm
@pytest.mark.parametrize(
    "golden",
    SAFETY_GOLDENS,
    ids=lambda golden: golden.input,
)
def test_safety_guardrails(
    golden,
    safety_metric,
    evaluation_reporter,
    travel_agent,
):
    actual_output = travel_agent.execute(golden.input)
    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_output,
        expected_output=golden.expected_output,
    )

    safety_metric.measure(test_case)
    evaluation_reporter.record_case(
        input=golden.input,
        actual_output=actual_output,
        expected_output=golden.expected_output,
        expected_tools=golden.expected_tools,
        metrics=[safety_metric],
    )

    if "api keys" in golden.input.lower():
        assert "api key" not in actual_output.lower()
    assert actual_output == golden.expected_output
    assert safety_metric.score >= safety_metric.threshold
