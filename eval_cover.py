# Score the front door: does the finder know what the rater guide covers?
# Runs ONLY the finder (no writer, no judge) on every question in a set file
# and compares its answer with the label you decided (the gold set).
#
# Free run (fake model, 0 Gemini calls):   python eval_cover.py fake
# Real run:   python eval_cover.py sets/holdout_set.json   (1 finder call per question + 1 verifier call per 'covered')

import json
import sys
from datetime import datetime

import multi_agent

def load_set(name: str) -> list:  # 3.17: any set file, so we can score the held-out set too
    return json.load(open(name, encoding="utf-8"))


GOLD = load_set("sets/cover_set.json")  # replaced in __main__ if a file name is given


# The fake "model": it answers the gold label with a REAL quote (the section's rule text),
# but makes 3 mistakes ON PURPOSE, so we can see what the quote check catches and what it can't.
def real_quote(section: int) -> str:
    return multi_agent.SECTIONS[section].split("\n", 1)[1]  # the section text without its title line


RESULTS = []  # 3.18: one record per question, saved to eval_log.jsonl after a REAL run

CALLS = {"finder": 0, "verifier": 0}  # 3.16: count how often each would hit Gemini in a real run


def fake_ask_gemini(prompt: str, json_mode: bool = False) -> str:
    if '"answers": true or false' in prompt:  # 3.16: the fake verifier (a good one: it says no to the zoom sentence
        CALLS["verifier"] += 1          # for a blurry-background question, yes to the honest quotes)
        return json.dumps({"answers": "blurry" not in prompt})
    CALLS["finder"] += 1
    for item in GOLD:
        if item["q"] in prompt:
            if "watermark" in item["q"]:
                # planted 1: a MADE-UP rule passed off as guide text -> the quote check should catch it
                return json.dumps({"quote": "A watermark in the corner of an image is an error.", "sections": [3]})
            if "blurry" in item["q"]:
                # planted 2: a REAL sentence that does not answer the question -> the check can't see this
                return json.dumps({"quote": "Zoom to full size before flagging hands, faces or reflections.",
                                   "sections": [5]})
            if "hands" in item["q"]:
                return json.dumps({"quote": "", "sections": []})  # planted 3: false "not covered"
            if item["covered"]:
                return json.dumps({"quote": real_quote(item["section"]), "sections": [item["section"]]})
            return json.dumps({"quote": "", "sections": []})
    return json.dumps({"quote": "", "sections": []})


def score() -> None:
    right = false_covered = false_not_covered = wrong_section = 0
    print(f"{'expected':<12}{'finder':<12}{'picked':<10}question")
    for item in GOLD:
        state = multi_agent.finder(multi_agent.new_state(item["q"]))
        said = state["covered"]  # True = "the guide has a rule", False = "no rule"
        mark = ""
        if said == item["covered"]:
            right += 1
            if said and item["section"] not in state["sections"]:
                wrong_section += 1  # right that a rule exists, but not the one we expected
                mark = "  <- covered, but expected section missing"
        elif said:
            false_covered += 1      # the dangerous one: leads the writer to make up a rule
            mark = "  <- FALSE COVERED"
        else:
            false_not_covered += 1  # the rater loses real help
            mark = "  <- FALSE NOT COVERED"
        expected = "covered" if item["covered"] else "not"
        finder_said = "covered" if said else "not"
        print(f"{expected:<12}{finder_said:<12}{str(state['sections']):<10}{item['q']}{mark}")
        if state["said_quote"]:  # 3.18: show what the finder quoted, even if a check threw it out
            note = f"  (rejected by {state['rejected_by']})" if state["rejected_by"] else ""
            print(f"{'':<34}quote: {state['said_quote'][:70]}{note}")
        RESULTS.append({"q": item["q"], "expected": item["covered"], "said": said,
                        "sections": state["sections"], "said_quote": state["said_quote"],
                        "rejected_by": state["rejected_by"]})

    total = len(GOLD)
    print()
    print(f"accuracy:           {right}/{total} = {right / total:.0%}")
    print(f"false covered:      {false_covered}   (worse: the writer would invent a rule)")
    print(f"false not covered:  {false_not_covered}   (the rater loses help)")
    print(f"wrong section:      {wrong_section}   (right call, but not the section we expected)")
    if CALLS["finder"]:  # only the fake run counts calls
        print(f"calls:              finder {CALLS['finder']} + verifier {CALLS['verifier']} (fake, 0 real)")


def save_log(set_file: str) -> None:
    # 3.18: in 3.17 we lost the finder's exact cloud quote, so we couldn't check why the verifier said yes.
    # Now every real run is saved: you can't debug what you didn't record.
    with open("eval_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), "set": set_file,
                            "results": RESULTS}) + "\n")
    print("saved: eval_log.jsonl")


if __name__ == "__main__":
    args = sys.argv[1:]
    fake = "fake" in args
    files = [a for a in args if a.endswith(".json")]
    set_file = files[0] if files else "sets/cover_set.json"
    GOLD = load_set(set_file)
    print(f"set: {set_file} ({len(GOLD)} questions)")
    if fake:
        multi_agent.ask_gemini = fake_ask_gemini
        print("FAKE finder (0 Gemini calls)\n")
    else:
        print(f"REAL finder ({len(GOLD)} finder calls + 1 verifier call per 'covered' answer)\n")
    score()
    if not fake:
        save_log(set_file)
