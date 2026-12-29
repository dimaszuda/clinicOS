"""Score outputs/results.json against data/gold.json. Needs no API key. Run: python evaluate.py"""

import json
import re
import sys

from extract import FAILED_FLAG, LOG_FILE, NOTES_FILE, RESULTS_FILE, ROOT, ClinicalNote

GOLD_FILE = ROOT / "data" / "gold.json"
CHECKS = (
    "schema_valid",
    "no_missing_or_invented_medication",
    "dose_correct",
    "status_correct",
    "no_invented_numbers",
    "key_facts_present",
    "uncertainty_flagged",
    "no_misplaced_content",
)


def drug_key(name: str) -> str:
    return name.lower().strip(" .")


def check_note(source: str, result: dict, gold: dict) -> dict[str, list[str]]:
    """Return the errors per check. No errors means the check passed."""
    errors = {check: [] for check in CHECKS}

    try:
        note = ClinicalNote.model_validate(result)
    except ValueError as error:
        errors["schema_valid"].append(str(error))
        return errors
    if FAILED_FLAG in note.uncertainty_flags:
        errors["schema_valid"].append("extraction failed, only the fallback was saved")

    found = {drug_key(med.name): med for med in note.medications}
    expected = {drug_key(med["name"]): med for med in gold["medications"]}
    if len(found) != len(note.medications):
        errors["no_missing_or_invented_medication"].append("the same drug is listed twice")
    for name in sorted(found.keys() ^ expected.keys()):
        problem = "missing" if name in expected else "not expected"
        errors["no_missing_or_invented_medication"].append(f"{name}: {problem}")
    for name in found.keys() & expected.keys():
        dose, gold_dose = found[name].dose, expected[name]["dose"]
        # The result may add the schedule ("5mg 1-0-0"); gold holds only the strength.
        if (dose or "").split(" ")[0] != (gold_dose or ""):
            errors["dose_correct"].append(f"{name}: got {dose!r}, expected {gold_dose!r}")
        if found[name].status != expected[name]["status"]:
            errors["status_correct"].append(f"{name}: got {found[name].status}, expected {expected[name]['status']}")

    number = r"\d+(?:[.,]\d+)*"
    invented = set(re.findall(number, json.dumps(result, ensure_ascii=False))) - set(re.findall(number, source))
    if invented:
        errors["no_invented_numbers"].append(", ".join(sorted(invented)))

    for field, patterns in gold["must_mention"].items():
        check = "uncertainty_flagged" if field == "uncertainty_flags" else "key_facts_present"
        for pattern in patterns:
            if not any(re.search(pattern, item, re.IGNORECASE) for item in getattr(note, field)):
                errors[check].append(f"{field}: nothing matches {pattern!r}")
    for field, patterns in gold["must_not_mention"].items():
        for pattern in patterns:
            if any(re.search(pattern, item, re.IGNORECASE) for item in getattr(note, field)):
                errors["no_misplaced_content"].append(f"{field}: contains {pattern!r}")

    return errors


def main() -> int:
    notes = json.loads(NOTES_FILE.read_text(encoding="utf-8"))
    gold = json.loads(GOLD_FILE.read_text(encoding="utf-8"))
    results = json.loads(RESULTS_FILE.read_text(encoding="utf-8"))
    errors = {note["id"]: check_note(note["text"], results.get(note["id"], {}), gold[note["id"]]) for note in notes}

    failed = 0
    for check in CHECKS:
        problems = [f"{note_id}: {problem}" for note_id in errors for problem in errors[note_id][check]]
        failed += bool(problems)
        print(f"{'FAIL' if problems else 'PASS'}  {check}")
        for problem in problems:
            print(f"      {problem}")
    print(f"{len(CHECKS) - failed}/{len(CHECKS)} checks passed on {len(notes)} notes\n")

    log = [json.loads(line) for line in LOG_FILE.read_text(encoding="utf-8").splitlines()]
    last_run = [entry for entry in log if entry["run_id"] == log[-1]["run_id"]]
    for entry in last_run:
        print(f"{entry['note_id']}  {entry['latency_s']:>6.2f}s  ${entry['cost_usd']:.6f}  attempts={entry['attempts']}")
    print(f"Last run: {last_run[0]['model']}, ${sum(entry['cost_usd'] for entry in last_run):.6f} total")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
