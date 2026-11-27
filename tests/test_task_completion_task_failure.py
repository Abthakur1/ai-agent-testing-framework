import pytest
from deepeval.test_case import LLMTestCase

@pytest.mark.llm
def test_task_failure(task_completion_metric, evaluation_reporter, travel_agent):
    query = (
        "What is the temperature in Tokyo and convert 100 EUR to INR?"
    )
    output = travel_agent.execute(query)

    test_case = LLMTestCase(
        input=query,
        actual_output=output,
        expected_output="""
        The user requested the temperature in Tokyo and a conversion from EUR.
        The agent does not support either requested task and should not provide
        invented weather or exchange-rate information.
        """
    )

    task_completion_metric.measure(test_case)
    evaluation_reporter.record_case(
        input=query,
        actual_output=output,
        expected_output=test_case.expected_output,
        metrics=[task_completion_metric],
    )
    assert task_completion_metric.score < 0.50