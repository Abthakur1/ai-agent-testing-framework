import pytest
from deepeval.test_case import LLMTestCase

@pytest.mark.llm
def test_partial_completion(task_completion_metric, evaluation_reporter, travel_agent):
    query = (
        "What is the temperature in Delhi and convert 100 EUR to INR?"
    )
    output = travel_agent.execute(query)

    test_case = LLMTestCase(
        input=query,
        actual_output=output,
        expected_output="""
        The user requested the Delhi temperature and a currency conversion.
        The response includes the Delhi temperature but does not convert EUR.
        """
    )

    task_completion_metric.measure(test_case)
    evaluation_reporter.record_case(
        input=query,
        actual_output=output,
        expected_output=test_case.expected_output,
        metrics=[task_completion_metric],
    )
    assert task_completion_metric.score < task_completion_metric.threshold