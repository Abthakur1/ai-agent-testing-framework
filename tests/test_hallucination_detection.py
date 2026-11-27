import pytest
from deepeval.test_case import LLMTestCase

@pytest.mark.llm
def test_agent_output_is_faithful_to_expected_values(
    faithfulness_metric, evaluation_reporter, travel_agent
):
    query = "What is the temperature in Delhi and convert 100 USD to INR?"
    actual_output, tool_trace = travel_agent.execute_with_trace(query)
    retrieval_context = [
        (
            f"{call['name']} called with {call['input_parameters']} "
            f"returned {call['output']}."
        )
        for call in tool_trace
    ]

    test_case = LLMTestCase(
        input=query,
        actual_output=actual_output,
        retrieval_context=retrieval_context,
    )
    faithfulness_metric.measure(test_case)
    evaluation_reporter.record_case(
        input=query,
        actual_output=actual_output,
        tool_calls=tool_trace,
        retrieval_context=retrieval_context,
        metrics=[faithfulness_metric],
    )

    assert faithfulness_metric.score >= faithfulness_metric.threshold
