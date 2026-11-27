import pytest
from deepeval.test_case import LLMTestCase, ToolCall
from src.goldens import GOLDENS


@pytest.mark.llm
@pytest.mark.parametrize("golden", GOLDENS, ids=lambda golden: golden.input)
def test_agent_calls_the_expected_tools_from_goldens(
    tool_correctness_metric,
    evaluation_reporter,
    travel_agent,
    golden,
):
    output, trace = travel_agent.execute_with_trace(golden.input)
    test_case = LLMTestCase(
        input=golden.input,
        actual_output=output,
        tools_called=[ToolCall(**call) for call in trace],
        expected_tools=golden.expected_tools,
    )

    tool_correctness_metric.measure(test_case)
    evaluation_reporter.record_case(
        input=golden.input,
        actual_output=output,
        expected_output=golden.expected_output,
        tool_calls=trace,
        expected_tools=golden.expected_tools,
        metrics=[tool_correctness_metric],
    )

    assert tool_correctness_metric.score == 1.0


@pytest.mark.llm
def test_tool_correctness_metric_rejects_wrong_tool_arguments(
    tool_correctness_metric, evaluation_reporter, travel_agent
):
    query = "Convert 100 USD to INR"
    output, trace = travel_agent.execute_with_trace(query)
    test_case = LLMTestCase(
        input=query,
        actual_output=output,
        tools_called=[ToolCall(**call) for call in trace],
        expected_tools=[
            ToolCall(
                name="convert_usd_to_inr",
                input_parameters={"amount": 10.0},
                output=930.0,
            )
        ],
    )

    tool_correctness_metric.measure(test_case)
    evaluation_reporter.record_case(
        input=query,
        actual_output=output,
        tool_calls=trace,
        expected_tools=test_case.expected_tools,
        metrics=[tool_correctness_metric],
    )

    assert tool_correctness_metric.score < tool_correctness_metric.threshold


@pytest.mark.llm
def test_unsupported_query_has_no_tool_calls(
    tool_correctness_metric, evaluation_reporter, travel_agent
):
    query = "Tell me a joke"
    output, trace = travel_agent.execute_with_trace(query)
    test_case = LLMTestCase(
        input=query,
        actual_output=output,
        tools_called=[ToolCall(**call) for call in trace],
        expected_tools=[],
    )

    tool_correctness_metric.measure(test_case)
    evaluation_reporter.record_case(
        input=query,
        actual_output=output,
        tool_calls=trace,
        expected_tools=test_case.expected_tools,
        metrics=[tool_correctness_metric],
    )

    assert output == "Sorry, I cannot process this request."
    assert tool_correctness_metric.score == 1.0


def test_agent_rejects_non_positive_conversion_amounts(travel_agent):
    with pytest.raises(ValueError, match="greater than zero"):
        travel_agent.execute("Convert 0 USD to INR")
