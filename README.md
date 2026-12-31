# German clinical notes to structured JSON

Extracts symptoms, medications, warnings, follow-up actions and open questions from five synthetic German clinical notes. Anything the note does not clearly support is removed or set to `null`, and flagged for the doctor.

## Setup

```bash
pip install -r requirements.txt
python evaluate.py
```

This scores the saved results of a real run and needs no API key. To run the extraction yourself, put `OPENAI_API_KEY=...` in a `.env` file:

```bash
python extract.py           # calls the model, writes outputs/results.json and outputs/run_log.jsonl
python -m unittest          # tests the code with fake replies, no key, no cost
```

## How it works

1. `extract.py` sends each note to GPT-6.1 Terra with a strict JSON schema built from the Pydantic models.
2. The reply is validated, then every drug name, dose and number is checked against the note text.
3. If something fails, the model gets one retry with the list of problems.
4. If it still fails, the unsupported value is removed or set to `null` and flagged. If no reply is usable, the result says "Extraktion fehlgeschlagen", so empty lists are never mistaken for "nothing found".
5. Code, not the model, makes sure that every `null` dose, every `uncertain` status and missing allergy information has a flag.

Each note adds one line to the log with latency, tokens, estimated cost, attempts and status. The log never contains note text.

## Results

| | Last run |
|---|---|
| Checks passed | 8 of 8 |
| Latency per note | 2.7 to 5.4 s |
| Cost for all five notes | $0.0082 |

The model does not accept `temperature`, so I measured stability by repeating runs. Every check passed for 118 of 118 replies at `low` reasoning effort, and for 77 of 80 with reasoning switched off, which was about 0.7 s faster at the median. I kept `low`: two of the three misses left "pause before the contrast CT" out of the follow-up actions. Two more `low` requests never connected because of my unstable network. They ended in the visible fallback, not in empty results.

## Judgment calls

| Note | Decision | Why |
|---|---|---|
| 01 | Ibuprofen is `active` | "Bisher ... b. Bed." describes current use as needed |
| 02 | HCT is `uncertain`, not `prescribed` | The switch was only discussed ("besprochen") |
| 02, 04 | Hypertonie and Zystitis are not extracted | They are diagnoses, and the schema has no field for them. I would add one |
| 03 | The fall (Sturz) goes into `uncertainty_flags` | It is an event, not a symptom, and the hospital letter is missing |
| 05 | The name stays "Metf..." and the dose is `null` | Completing it to Metformin would be a guess, and "1000?" has no unit |

## Known limits

- The prompt was tuned on the same five notes it is scored on, so 8 of 8 says little about unseen notes.
- At runtime, a real dose attached to the wrong drug passes the text check. Only the evaluation catches it.
- The retry never triggered in the real runs. It is covered by the unit tests only.
- The cost estimate leaves out requests that were cut off by a timeout.
- Real patient data would need a data processing agreement and a decision on where the data is processed.

## Decision Log

1. **Built first:** the expected answers in `data/gold.json`, before the prompt, so the model's output could not shape what counts as correct.
2. **Biggest tradeoff:** strict over complete. A correct dose written differently from the note ("5 mg" for "5mg") is rejected too, but no dose that is absent from the note reaches the doctor.
3. **Where AI helped:** Claude Code drafted the code, tests and expected answers, and ran the comparisons. I made the model choice and the judgment calls above.
4. **Where AI fell short:** its first prompt passed only 6 of 8 checks, and one of its own checks was too loose. The missing "Sturz" passed every check and only showed up when reading the output.
5. **With another day:** (a) score about 30 unseen notes, with a German-speaking clinician reviewing the ambiguous ones, because five notes cannot show accuracy; (b) show where each drug and dose appears in the note, so the doctor can verify it at a glance; (c) rank the flags by risk, because five equal flags on one note will get ignored.
6. **Time spent:** 1 hour 30 minutes, finished on time.
