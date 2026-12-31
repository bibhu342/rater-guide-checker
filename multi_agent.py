# Rater-guide checker: a supervisor (plain Python) hands the work to 3 AI helpers.
# finder -> picks the guide section(s) | writer -> answers from them | checker -> grades the answer
# The finder's pick is checked twice before anyone writes: quote_found() (free) + the verifier (1 call).

import json
import re
import sys
import time
from datetime import datetime

from langsmith import traceable

from judge import GUIDE, LABEL, judge
from safe_call import ask_gemini


# TASK 1a: cut the guide into numbered sections, so our code can copy exact text.
def split_sections(guide: str) -> dict[int, str]:
    sections = {}
    # a section starts with a line like "3. Text in images"
    parts = re.split(r"\n(?=\d+\. )", guide)
    for part in parts:
        match = re.match(r"(\d+)\. ", part)
        if match:  # skip the title line at the top (it has no number)
            sections[int(match.group(1))] = part.strip()
    return sections


SECTIONS = split_sections(GUIDE)


# TASK 1b: the shared state = the team's notebook. Every helper reads from it and writes to it.
def new_state(question: str) -> dict:
    return {
        "question": question,
        "sections": [],   # finder: which section numbers it picked
        "notes": "",      # finder: the exact text of those sections
        "covered": None,  # finder (3.13): None = not looked yet, True = guide has a rule, False = no rule for this
        "quote": "",      # finder (3.15): the guide sentence it says answers the question (its proof)
        "said_quote": "", # finder (3.18): what the finder quoted, KEPT even when a check rejects it (for debugging)
        "rejected_by": "",# finder (3.18): "" = accepted or no pick, "quote check" or "verifier" = who said no
        "draft": "",      # writer: the answer
        "checked": False, # checker: has it looked at the current draft?
        "ok": False,      # checker: did the draft pass?
        "feedback": "",   # checker: what to fix
        "writer_tries": 0,
        "finder_tries": 0,
    }


# 3.15 TASK 1: is the finder's quote REALLY in the guide text? Plain Python, free, no model call.
# We ignore case, extra spaces and the quote marks/full stop at the ends, so a fair copy still counts.
def clean(text: str) -> str:
    return " ".join(text.lower().split()).strip(" .\"'")


def quote_found(quote: str, notes: str) -> bool:
    q = clean(quote)
    if len(q) < 15:  # too short to be proof ("hands", "text"): a single word is in almost any section
        return False
    return q in clean(notes)  # substring check: is the quote inside the section text?


# 3.16 TASK 1: the verifier = a second opinion. quote_found() proves the quote EXISTS in the guide;
# this asks whether it ANSWERS the question. It sees ONLY the question + the quote (narrow context),
# not the guide, so it can't be talked into "this section is about something close".
#
# 3.19: the switch. True = the verifier also reads the whole SECTION the quote comes from, so an example
# ("A bird in the sky...") is read together with the rule above it. False = the 3.16 way (sentence only).
# Kept only if false covered stays 0 (step-3.19.md).
VERIFIER_SEES_SECTION = True

# 3.24: two candidate fixes for the 3.23 watermark false yes (section mode says yes 3 in 5).
# STRICT = section mode + one general "same kind of thing" check (no test words in it, to avoid overfitting).
# BOTH   = ask sentence-only AND section; covered only if BOTH say yes (2 calls when the first says yes).
VERIFIER_STRICT = True   # ON from 28 Dec (3.24): key 12/12, held-out 12/12, 29-set 29/29, 0 false yes
VERIFIER_BOTH = False    # tested, not used: it loses the cloud/plane example questions (false no)

STRICT_LINE = """Before you say true, name the thing the question is about and the things the rule is about.
Say true only if the question's thing is the same KIND of thing the rule talks about.
Something of a different kind (for example a mark added on top of the image instead of part of the scene,
a file setting, a content policy or a fact about the job) is false, even if a loose reading of the rule
could stretch to cover it.
"""


# Step 3.21: @traceable records each call in LangSmith (only when LANGSMITH_TRACING=true in .env)
@traceable
def quote_answers(question: str, quote: str, section: str = "") -> bool:
    if VERIFIER_BOTH and section:  # 3.24: two guards in a row; the sentence-only one goes first
        return _ask_verifier(question, quote, "") and _ask_verifier(question, quote, section)
    return _ask_verifier(question, quote, section if VERIFIER_SEES_SECTION else "")


def _ask_verifier(question: str, quote: str, section: str) -> bool:
    if section:
        strict = STRICT_LINE if VERIFIER_STRICT else ""
        prompt = f"""A rater asked a question. Someone answered with ONE sentence from a rating guide.
Below is the whole guide section that sentence comes from, so you can read it in context.
An example sentence counts if the rule in the same section covers the question.

Question: {question}
Sentence: "{quote}"
Section:
\"\"\"{section}\"\"\"

Read together with its section, does this sentence answer the question?
Say true only if the section's rule clearly covers the main thing the question asks about.
A section about a different thing that only sounds close is false.
If the section never gives what the question asks for (a number, a setting, a step), say false.
{strict}Reply in JSON: {{"answers": true or false}}"""
        reply = json.loads(ask_gemini(prompt, json_mode=True))
        return reply.get("answers") is True
    prompt = f"""A rater asked a question. Someone answered with ONE sentence from a rating guide.

Question: {question}
Sentence: "{quote}"

Does this sentence, by itself, answer the question?
Say true only if the sentence talks about the main thing the question asks about.
A sentence about a different thing that only sounds close is false.
Reply in JSON: {{"answers": true or false}}"""
    reply = json.loads(ask_gemini(prompt, json_mode=True))
    return reply.get("answers") is True  # anything odd (missing, "maybe") counts as no


# TASK 1c: helper 1, the finder. Gemini only PICKS numbers; our code COPIES the text.
# That way the notes are always real guide text, never something the model made up.
@traceable
def finder(state: dict) -> dict:
    # 3.14: the FULL section text, not titles only. With titles only, the finder guessed from words like
    # "quality" and said "covered" for 3 questions the guide never answers (eval_cover.py: 9/12).
    menu = "\n\n".join(SECTIONS.values())
    # 3.17: a "quote the rule, not the example" line was tried and taken out: the finder still quoted
    # "A bird in the sky..." for the cloud question on both runs, so the line changed nothing (step-3.17.md).
    prompt = f"""Here are the sections of a rating guide for AI-generated IMAGES:
{menu}

Question: {state["question"]}

Which section numbers answer this question? Pick the smallest set that fully answers it.
Pick a section only if its text directly answers the question. A section on a similar topic is not enough.
If no section answers it, reply with an empty list. Do not pick a section just to pick something.
First copy, word for word, the one sentence from the guide that answers the question (your proof).
If no sentence answers it, the quote is "" and the list is empty.
The quote must answer the question by itself, with no extra condition. If the guide never mentions the main thing the question asks about, the quote is "" and the list is empty.
Reply in JSON, quote first: {{"quote": "exact sentence", "sections": [numbers]}}"""
    if state["feedback"]:  # sent back by the supervisor: something was missing last time
        prompt += f"\n\nLast time you picked {state['sections']} and the checker said: {state['feedback']}\nPick again."

    reply = json.loads(ask_gemini(prompt, json_mode=True))
    picked = [n for n in reply["sections"] if n in SECTIONS]  # ignore numbers that don't exist
    quote = reply.get("quote", "")
    state["said_quote"] = quote  # 3.18: save it BEFORE any check, so a rejected quote is never lost
    state["rejected_by"] = ""
    picked_text = "\n\n".join(SECTIONS[n] for n in picked)
    if picked and not quote_found(quote, picked_text):
        # 3.15: no real proof -> treat it as "no rule". A made-up or missing quote never reaches the writer.
        print(f"   finder: picked {picked} but the quote is not in them -> not covered ({quote!r})")
        state["rejected_by"] = "quote check"
        picked = []
    elif picked and not quote_answers(state["question"], quote, picked_text):  # 3.19: + the picked section(s)
        # 3.16: the quote is real, but the verifier says it doesn't answer this question -> no rule
        print(f"   verifier: the quote is real but does not answer the question -> not covered ({quote!r})")
        state["rejected_by"] = "verifier"
        picked = []
    if not picked and state["sections"]:
        # a RE-pick came back empty: the question WAS covered last time, so keep the old notes (and old quote)
        state["finder_tries"] += 1
        return state
    state["quote"] = quote if picked else ""
    state["sections"] = picked
    state["notes"] = "\n\n".join(SECTIONS[n] for n in picked)
    state["covered"] = bool(picked)  # 3.13: an empty pick = the guide has no rule for this question
    state["finder_tries"] += 1
    return state


# TASK 2: helper 2, the writer. It sees ONLY the finder's notes, never the whole guide (grounding).
@traceable
def writer(state: dict) -> dict:
    prompt = f"""Answer the question in one sentence using ONLY these notes.
End the answer with exactly: {LABEL}

Notes:
{state["notes"]}

Question: {state["question"]}"""
    if state["feedback"]:  # a retry: show the last draft and what was wrong
        prompt += f"\n\nYour last answer was: {state['draft']}"
        prompt += "\nKeep everything in it that was right. Change only what the feedback asks."
        prompt += f"\nFix this: {state['feedback']}"

    state["draft"] = ask_gemini(prompt).strip()
    state["writer_tries"] += 1
    state["checked"] = False  # a new draft has not been checked yet
    return state


# TASK 3: helper 3, the checker. Free label check first, then the judge.
# The judge reads the WHOLE guide, so it can catch a rule the finder's notes left out.
@traceable
def checker(state: dict) -> dict:
    state["checked"] = True
    if LABEL not in state["draft"]:  # free check, no model call
        state["ok"] = False
        state["feedback"] = f"End the answer with exactly: {LABEL}"
        print("   checker: label missing -> judge NOT called")
        return state
    verdict = judge(state["question"], state["draft"])  # one Gemini call
    state["ok"] = verdict["ok"]
    state["feedback"] = "" if verdict["ok"] else verdict["problem"]
    print(f"   checker: judge called, ok={verdict['ok']}")
    return state


# TASK 4a: the supervisor. Plain Python rules, no model: free, fast, and it always decides the same way.
# Returns (next helper, the reason), so every handoff can be explained in the log.
MAX_WRITER_TRIES = 3
MAX_FINDER_TRIES = 2
MAX_HANDOFFS = 8  # brake for the whole run


def pick_next(state: dict) -> tuple[str, str]:
    # 3.13: the front door. If the finder found no rule, stop before the writer and checker spend calls.
    # (Before this rule, empty notes sent the finder back again and again until the brake: 8 calls, no answer.)
    if state["covered"] is False:
        return "stop", "guide has no rule for this question"
    if not state["notes"]:
        return "finder", "no notes yet"
    if not state["draft"]:
        return "writer", "notes ready, no draft yet"
    if not state["checked"]:
        return "checker", "new draft not checked yet"
    if state["ok"]:
        return "stop", "checker passed the draft"
    if state["writer_tries"] >= MAX_WRITER_TRIES:
        return "stop", f"writer failed {state['writer_tries']} times"
    if state["writer_tries"] >= 2 and state["finder_tries"] < MAX_FINDER_TRIES:
        # the writer failed twice on the same notes -> maybe the notes are the problem
        return "finder", "writer failed twice -> re-pick sections with the checker's feedback"
    return "writer", "draft failed -> fix it with the feedback"


HELPERS = {"finder": finder, "writer": writer, "checker": checker}
LOG_FILE = "runs.jsonl"


def log_step(record: dict) -> None:
    with open(LOG_FILE, "a", encoding="utf-8") as f:  # "a" = add to the end, never wipe
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# TASK 4b (3.9): the run loop. pick -> run that helper -> log the handoff -> repeat.
# Step 3.10: it now RETURNS the results as data (a dict), so the web API can send them back.
# source = who asked: "cli" (terminal) or "api" (web request); it goes into every log line.
@traceable
def run_team(question: str, source: str = "cli") -> dict:
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_start = time.time()
    state = new_state(question)
    handoffs = 0
    steps = []  # the handoff list we hand back to the caller
    print(f"Question: {question}")
    while handoffs < MAX_HANDOFFS:
        helper, reason = pick_next(state)
        if helper == "stop":
            break
        handoffs += 1
        print(f"{handoffs}. supervisor -> {helper}  ({reason})")
        step_start = time.time()
        state = HELPERS[helper](state)  # look up the helper function by name and call it
        steps.append({"n": handoffs, "helper": helper, "reason": reason})
        log_step({
            "run_id": run_id,
            "source": source,
            "type": "handoff",
            "n": handoffs,
            "helper": helper,
            "reason": reason,
            "sections": state["sections"],
            "draft": state["draft"],
            "ok": state["ok"] if helper == "checker" else None,
            "feedback": state["feedback"] if helper == "checker" else None,
            "seconds": round(time.time() - step_start, 1),
        })
    else:  # brake hit: 8 handoffs and still no stop
        reason = f"brake: {MAX_HANDOFFS} handoffs"
    if state["covered"] is False:  # 3.13: say so plainly, never a PASS or FAIL
        state["draft"] = "Not in the guide: the rater guide has no rule for this question."
        result = "NOT COVERED: the guide has no rule for this"
    elif state["ok"]:
        result = f"PASS after {state['writer_tries']} drafts"
    else:
        result = f"STOP: {reason}"
    seconds = round(time.time() - run_start, 1)
    print(f"Final draft: {state['draft']}")
    log_step({
        "run_id": run_id,
        "source": source,
        "type": "result",
        "result": result,
        "tries": state["writer_tries"],
        "handoffs": handoffs,
        "seconds": seconds,
    })
    return {
        "question": question,
        "answer": state["draft"],
        "passed": state["ok"],
        "result": result,
        "handoffs": steps,
        "seconds": seconds,
        "run_id": run_id,
    }


# The old terminal version still works the same: it just prints the result line.
def run(question: str) -> str:
    return run_team(question)["result"]


# Whole team on one question:   python multi_agent.py "How do I check text inside an image?"
# Two demo questions (one the guide covers, one it doesn't):   python multi_agent.py
if __name__ == "__main__":
    questions = sys.argv[1:] or ["How do I check text inside an image?", "What is the capital of France?"]
    for q in questions:
        print(run(q))
        print()
