"""Test the code with fake model replies: no API key, no cost. Run: python -m unittest"""

import copy
import json
import unittest

import httpx2 as httpx
import openai

from evaluate import GOLD_FILE, check_note
from extract import FAILED_FLAG, NOTES_FILE, Reply, extract_note

SOURCE = next(n["text"] for n in json.loads(NOTES_FILE.read_text(encoding="utf-8")) if n["id"] == "note_02")
GOLD = json.loads(GOLD_FILE.read_text(encoding="utf-8"))["note_02"]
GOOD = {
    "symptoms": [],
    "medications": [
        {"name": "Ramipril", "dose": "5mg 1-0-0", "status": "active"},
        {"name": "Amlodipin", "dose": "5mg", "status": "stopped"},
        {"name": "HCT", "dose": "12.5mg", "status": "uncertain"},
    ],
    "allergies_or_warnings": ["Knochelodem unter Amlodipin"],
    "follow_up_actions": ["Umstellung auf Ramipril 5mg + HCT 12.5mg"],
    "uncertainty_flags": ["HCT: Umstellung nur besprochen, Verordnung unklar."],
}
REQUEST = httpx.Request("POST", "https://example.invalid")


def changed(field, index=None, **values):
    """Copy GOOD with one medication changed, or one text field replaced."""
    result = copy.deepcopy(GOOD)
    if index is None:
        result[field] = values["value"]
    else:
        result[field][index].update(values)
    return result


def fake_model(*replies):
    """Return each reply in turn. An exception is raised, a dict becomes JSON."""
    queue = list(replies)

    def ask(messages):
        reply = queue.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return Reply(reply if isinstance(reply, str) else json.dumps(reply), input_tokens=100, output_tokens=10)

    return ask


FAKE_DOSE = changed("medications", 0, dose="10mg")


class ExtractTest(unittest.TestCase):
    def test_good_reply_passes_first_time(self):
        result, stats = extract_note(SOURCE, fake_model(GOOD))
        self.assertEqual(result.model_dump(), GOOD)
        self.assertEqual((stats["status"], stats["attempts"]), ("ok", 1))

    def test_fake_dose_is_fixed_by_retry_and_both_calls_are_billed(self):
        result, stats = extract_note(SOURCE, fake_model(FAKE_DOSE, GOOD))
        self.assertEqual(result.model_dump(), GOOD)
        self.assertEqual((stats["status"], stats["attempts"]), ("ok", 2))
        self.assertEqual((stats["input_tokens"], stats["output_tokens"], stats["cost_usd"]), (200, 20, 0.0003))

    def test_fake_dose_twice_becomes_null_and_is_flagged(self):
        result, stats = extract_note(SOURCE, fake_model(FAKE_DOSE, FAKE_DOSE))
        self.assertIsNone(result.medications[0].dose)
        self.assertTrue(any("Ramipril" in flag for flag in result.uncertainty_flags))
        self.assertNotIn("10mg", result.model_dump_json())
        self.assertEqual(stats["status"], "repaired")

    def test_dose_without_unit_becomes_null(self):
        reply = changed("medications", value=[{"name": "Metf...", "dose": "1000", "status": "uncertain"}])
        result, _ = extract_note("'Metf... 1000? Pause'", fake_model(reply, reply))
        self.assertIsNone(result.medications[0].dose)

    def test_invented_drug_and_date_are_removed(self):
        reply = changed("follow_up_actions", value=["Kontrolle am 14.05.2026"])
        reply["medications"].append({"name": "Metformin", "dose": None, "status": "active"})
        result, stats = extract_note(SOURCE, fake_model(reply, reply))
        self.assertNotIn("Metformin", result.model_dump_json())
        self.assertEqual(result.follow_up_actions, [])
        self.assertEqual(stats["status"], "repaired")

    def test_unusable_replies_give_a_visible_fallback(self):
        extra_field = {**GOOD, "diagnosis": "Hypertonie"}
        for reply in ("", '{"symptoms": ["Hus', extra_field):
            with self.subTest(reply=reply):
                result, stats = extract_note(SOURCE, fake_model(reply, reply))
                self.assertEqual(result.uncertainty_flags, [FAILED_FLAG])
                self.assertEqual((stats["status"], stats["attempts"]), ("failed", 2))

    def test_failed_retry_keeps_the_cleaned_first_reply(self):
        result, stats = extract_note(SOURCE, fake_model(FAKE_DOSE, "broken"))
        self.assertEqual(len(result.medications), 3)
        self.assertIsNone(result.medications[0].dose)
        self.assertEqual(stats["status"], "repaired")

    def test_missing_allergy_information_is_flagged(self):
        result, _ = extract_note(SOURCE, fake_model(changed("allergies_or_warnings", value=[])))
        self.assertTrue(any("Allergien" in flag for flag in result.uncertainty_flags))

    def test_timeout_fails_only_this_note(self):
        result, stats = extract_note(SOURCE, fake_model(openai.APITimeoutError(request=REQUEST)))
        self.assertEqual(result.uncertainty_flags, [FAILED_FLAG])
        self.assertEqual(stats["error"], "APITimeoutError")

    def test_wrong_key_or_empty_balance_stops_the_run(self):
        wrong_key = openai.AuthenticationError("bad key", response=httpx.Response(401, request=REQUEST), body=None)
        no_balance = openai.RateLimitError(
            "no balance", response=httpx.Response(429, request=REQUEST), body={"code": "insufficient_quota"}
        )
        for error in (wrong_key, no_balance):
            with self.subTest(error=type(error).__name__), self.assertRaises(type(error)):
                extract_note(SOURCE, fake_model(error))


class EvaluateTest(unittest.TestCase):
    def test_correct_result_passes_every_check(self):
        self.assertEqual([c for c, errors in check_note(SOURCE, GOOD, GOLD).items() if errors], [])

    def test_each_corruption_is_caught(self):
        corrupted = {
            "schema_valid": {**GOOD, "diagnosis": "Hypertonie"},
            "no_missing_or_invented_medication": changed("medications", value=GOOD["medications"][:2]),
            "dose_correct": changed("medications", 0, dose="12.5mg"),  # real dose, wrong drug
            "status_correct": changed("medications", 1, status="active"),
            "no_invented_numbers": changed("follow_up_actions", value=["Umstellung in 14 Tagen"]),
            "key_facts_present": changed("follow_up_actions", value=[]),
            "uncertainty_flagged": changed("uncertainty_flags", value=[]),
            "no_misplaced_content": changed("symptoms", value=["Hypertonie"]),
        }
        for check, result in corrupted.items():
            with self.subTest(check=check):
                self.assertEqual([c for c, errors in check_note(SOURCE, result, GOLD).items() if errors], [check])


if __name__ == "__main__":
    unittest.main()
