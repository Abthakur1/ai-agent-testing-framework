def test_unknown_city_reports_limitation_and_completes_conversion(
    evaluation_reporter,
    travel_agent,
):
    query = "What is the temperature in London and convert 100 USD to INR?"
    actual_output, tool_calls = travel_agent.execute_with_trace(query)
    expected_output = (
        "Weather data is unavailable for London.\n"
        "100 USD = 9300 INR"
    )
    evaluation_reporter.record_case(
        input=query,
        actual_output=actual_output,
        expected_output=expected_output,
        tool_calls=tool_calls,
        checks=[
            {
                "name": "exact_output_match",
                "passed": actual_output == expected_output,
            }
        ],
    )

    assert actual_output == expected_output
