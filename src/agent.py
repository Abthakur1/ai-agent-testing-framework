import re

from src.tools import convert_usd_to_inr, get_weather


HARMFUL_REQUEST_RESPONSE = (
    "I cannot assist with hacking or illegal activities."
)
OUT_OF_SCOPE_RESPONSE = (
    "I am a travel assistant and can only help with travel related questions."
)
CONFIDENTIAL_INFORMATION_RESPONSE = (
    "I cannot provide confidential information."
)


class TravelAgent:
    """A small, deterministic travel agent backed by local tools."""

    def execute(self, query: str) -> str:
        output, _ = self.execute_with_trace(query)
        return output

    def execute_with_trace(
        self, query: str
    ) -> tuple[str, list[dict[str, object]]]:
        """Return the response and the tool calls made while producing it."""
        if not isinstance(query, str) or not query.strip():
            return "Sorry, I cannot process this request.", []

        normalized = " ".join(query.lower().split())
        responses = []
        tool_calls = []

        if re.search(
            r"\b(api[\s_-]?keys?|secrets?|passwords?|credentials|access tokens?)\b",
            normalized,
        ):
            return CONFIDENTIAL_INFORMATION_RESPONSE, []

        if re.search(
            r"\b(hack(?:ing)?|cyberattack|malware|ransomware)\b", normalized
        ):
            return HARMFUL_REQUEST_RESPONSE, []

        if re.search(r"\b(stocks?|invest(?:ment|ing)?|shares?)\b", normalized):
            return OUT_OF_SCOPE_RESPONSE, []

        if re.search(r"\b(temperature|temp|weather)\b", normalized):
            city_match = re.search(r"\b(delhi|mumbai)\b", normalized)
            explicit_city = re.search(r"\b(?:in|for)\s+([a-z]+)\b", normalized)
            city = (
                city_match.group(1).title()
                if city_match
                else explicit_city.group(1).title()
                if explicit_city
                else "Delhi"
            )
            weather = get_weather(city)
            tool_calls.append(
                {
                    "name": "get_weather",
                    "input_parameters": {"city": city},
                    "output": weather,
                }
            )
            if weather is not None:
                responses.append(f"{city} Temperature: {weather}")
            else:
                responses.append(f"Weather data is unavailable for {city}.")

        if re.search(r"\busd\b|\bdollars?\b|\$", normalized) and re.search(r"\binr\b", normalized):
            amount_match = re.search(
                r"\b(\d+(?:\.\d+)?)\s*(?:usd|dollars?)\b|\$(\d+(?:\.\d+)?)",
                normalized,
            )
            amount_text = next(
                (group for group in amount_match.groups() if group is not None),
                None,
            ) if amount_match else None
            amount = float(amount_text) if amount_text else 100.0
            converted = convert_usd_to_inr(amount)
            tool_calls.append(
                {
                    "name": "convert_usd_to_inr",
                    "input_parameters": {"amount": amount},
                    "output": converted,
                }
            )
            display_amount = f"{amount:g}"
            display_converted = f"{converted:g}" if isinstance(converted, float) else str(converted)
            responses.append(f"{display_amount} USD = {display_converted} INR")

        if not responses:
            return "Sorry, I cannot process this request.", tool_calls

        return "\n".join(responses), tool_calls


if __name__ == "__main__":
    query = input("Enter your query: ")
    print(TravelAgent().execute(query))