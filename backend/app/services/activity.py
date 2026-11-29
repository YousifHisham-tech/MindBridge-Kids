from app.models import Scenario


def choose_response(scenario: Scenario, intent: str | None, confidence: float | None) -> tuple[str, bool]:
    if not intent or confidence is None or confidence < 0.65:
        return scenario.hint, True
    if intent not in scenario.acceptable_intents:
        return scenario.hint, True
    return scenario.scripted_responses.get(intent, scenario.hint), False
