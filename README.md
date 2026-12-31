# Rater-guide checker

A small multi-agent system that answers a rater's question **only from a rating guide**, and says plainly when the guide has no rule for it, instead of making one up.

It's a learning project, built step by step in plain Python with Google Gemini (`gemini-flash-lite-latest`). The guide is a short practice document for rating AI-generated images (`docs/rater_guide.txt`, 8 sections). It was made for this project and holds no client data.

## Why

In AI-data quality work, raters ask things like "Is a watermark an error?" A normal chatbot answers confidently even when the guide never says. That wrong answer becomes a wrong label. The goal here is to make **"not in the guide" a safe, honest answer** and to measure how often the system claims a rule that doesn't exist.

## How it works

```
question
   │
   ▼
supervisor (plain Python rules, no model)
   │
   ├─► finder ── picks guide section(s) + copies one sentence as proof
   │      ├─ quote check (free): is that sentence really in the section?
   │      └─ verifier (1 call): does that sentence answer THIS question?
   │         either says no → "NOT COVERED", stop (writer + checker never run)
   │
   ├─► writer ── answers in one sentence from the finder's notes only
   │
   └─► checker ── free label check, then a judge reads the WHOLE guide
                  fail → feedback goes back to the writer (max 3 tries;
                  after 2 fails the finder re-picks), brake at 8 handoffs
```

- **Supervisor:** plain `if` rules, so it's free, fast and decides the same way every time. Every handoff and its reason goes to `runs.jsonl`.
- **Finder:** the model only picks section numbers. The code then copies the real text, so the notes are always real guide text.
- **Two gates before anyone writes:** the quote check catches a made-up sentence. The verifier catches a real sentence that doesn't answer the question, for example "Zoom to full size…" for "Is a blurry background an error?". It reads the quote together with its whole section, plus one strict rule: the question must be about the *same kind of thing* the rule covers.
- **Writer:** sees only the finder's notes, never the whole guide (grounding).
- **Checker:** a judge that reads the whole guide, so it can catch a rule the notes left out.

## Results

The front door (does the finder know what the guide covers?) was tested on 3 question sets: 29 questions, with labels written and agreed **before** any run.

| Set | What it tests | Result (real run, 30 Dec 2026) |
|---|---|---|
| `sets/cover_set.json` | 12 questions: 6 covered, 6 not | 12/12, 0 false covered |
| `sets/holdout_set.json` | 12 new, unseen questions | 12/12, 0 false covered |
| `sets/near_miss_set.json` | 5 traps that sound like a section but aren't covered | 5/5, 0 false covered |

**False covered** is the dangerous error: the system says the guide has a rule when it doesn't, and the writer would invent one. It was 0 on all 29 questions in this run, and also in the earlier LangSmith experiment on the same 29 (29/29).

Full team on two demo questions (same day):
- "How do I check text inside an image?" → **PASS after 2 drafts.** The judge sent draft 1 back because it left out the no-text rule. The run also hit a 429 and a 503 error and recovered with backoff (waiting longer before each retry).
- "What is the capital of France?" → **NOT COVERED** after 1 call. The writer and checker never ran.

How it got here (each change kept only if false covered stayed 0):
1. Titles-only finder: 9/12 with 3 false covered → full section text: 10/12, 0 false covered.
2. Quote check, then a verifier second opinion.
3. Flip test (asking the same thing 5 times): the verifier sometimes changed its answer on an example sentence → it now reads the whole section (15/25 → 25/25).
4. A planted watermark trap got a "yes" 3 times in 5 → strict "same kind of thing" rule: 0 false yes on all 3 sets.

## Limits (honest)

- A small guide (8 sections) and small sets (29 questions). This shows the method, not production scale.
- Model answers can change between runs. The numbers above are single real runs, plus the earlier repeats noted.
- One model only (Gemini Flash-Lite). Other models aren't tested.
- The strict rule was tuned on one trap (watermark) and then checked on held-out questions. More traps would make it stronger.
- Code comments like `3.19:` refer to the step in my learning log where that change was made.

## Run it

Needs Python 3.11+ and a Gemini API key.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)   |   source .venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
copy .env.example .env          then put your key in .env
```

| Command | What it does | Gemini calls |
|---|---|---|
| `python eval_cover.py fake` | front-door test with a fake model (3 mistakes planted on purpose) | 0 |
| `python eval_cover.py sets/holdout_set.json` | real front-door test on one set | ~1–2 per question |
| `python multi_agent.py` | full team on the 2 demo questions | ~5–8 |
| `python multi_agent.py "Your question?"` | full team on your own question | ~1–8 |

Optional: set `LANGSMITH_TRACING=true` and a LangSmith key in `.env` to see every helper call as a trace.

## Files

- `multi_agent.py`: supervisor, finder (+ quote check + verifier), writer, checker, run loop and logging
- `judge.py`: the checker's judge (reads the whole guide)
- `safe_call.py`: one Gemini call with retry and backoff on 429/503
- `eval_cover.py`: scores the finder against a labelled set and saves each real run to `eval_log.jsonl`
- `docs/rater_guide.txt`: the practice rating guide
- `sets/`: the 3 labelled question sets
