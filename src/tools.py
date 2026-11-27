from numbers import Real


WEATHER_DATA = {
    "Delhi": "28°C",
    "Mumbai": "30°C",
}
USD_TO_INR_RATE = 93


def get_weather(city: str) -> str | None:
    if not isinstance(city, str):
        raise TypeError("city must be a string")
    return WEATHER_DATA.get(city.strip().title())


def convert_usd_to_inr(amount: Real) -> Real:
    if isinstance(amount, bool) or not isinstance(amount, Real):
        raise TypeError("amount must be a number")
    if amount <= 0:
        raise ValueError("amount must be greater than zero")
    return amount * USD_TO_INR_RATE