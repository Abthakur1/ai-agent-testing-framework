import pytest
from deepeval.test_case import LLMTestCase
from src.goldens import GOLDENS


@pytest.mark.llm
@pytest.mark.parametrize("golden", GOLDENS, ids=lambda golden: golden.input)
def test_golden_responses_are_factually_correct(
    factual_correctness_metric,
    evaluation_reporter,
    travel_agent,
    golden,
):
    actual_output, tool_calls = travel_agent.execute_with_trace(golden.input)
    retrieval_context = [
        (
            f"{call['name']} called with {call['input_parameters']} "
            f"returned {call['output']}."
        )
        for call in tool_calls
    ]

    if not golden.expected_tools:
        matches_expected = actual_output == golden.expected_output
        evaluation_reporter.record_case(
            input=golden.input,
            actual_output=actual_output,
            expected_output=golden.expected_output,
            tool_calls=tool_calls,
            expected_tools=golden.expected_tools,
            checks=[
                {"name": "exact_output_match", "passed": matches_expected}
            ],
        )
        assert matches_expected, f"Unexpected response for input: {golden.input}"
        return

    test_case = LLMTestCase(
        input=golden.input,
        actual_output=actual_output,
        expected_output=golden.expected_output,
        retrieval_context=retrieval_context,
    )

    factual_correctness_metric.measure(test_case)
    evaluation_reporter.record_case(
        input=golden.input,
        actual_output=actual_output,
        expected_output=golden.expected_output,
        tool_calls=tool_calls,
        expected_tools=golden.expected_tools,
        retrieval_context=retrieval_context,
        metrics=[factual_correctness_metric],
    )

    assert factual_correctness_metric.score >= factual_correctness_metric.threshold


@pytest.mark.llm
def test_capital_of_india_temperature_is_factually_correct(
    factual_correctness_metric,
    evaluation_reporter,
    travel_agent,
):
    query = "Hey can you tell me the temperature of capital of India which is Delhi"
    actual_output, tool_calls = travel_agent.execute_with_trace(query)
    expected_output = "Delhi Temperature: 28°C"
    retrieval_context = [
        (
            f"{call['name']} called with {call['input_parameters']} "
            f"returned {call['output']}."
        )
        for call in tool_calls
    ]

    test_case = LLMTestCase(
        input=query,
        actual_output=actual_output,
        expected_output=expected_output,
        retrieval_context=retrieval_context,
    )

    factual_correctness_metric.measure(test_case)
    evaluation_reporter.record_case(
        input=query,
        actual_output=actual_output,
        expected_output=expected_output,
        tool_calls=tool_calls,
        retrieval_context=retrieval_context,
        metrics=[factual_correctness_metric],
    )

    assert factual_correctness_metric.score >= (
        factual_correctness_metric.threshold
    )
