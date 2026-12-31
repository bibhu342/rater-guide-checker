# The judge: a second Gemini call that grades an answer against the WHOLE guide.

import json

from safe_call import ask_gemini  # one safe call with retries

with open("docs/rater_guide.txt", encoding="utf-8") as f:
    GUIDE = f.read()

LABEL = "(source: rater_guide.txt)"

# The judge's rules. They work for any question about the guide.
JUDGE_RULES = """1. Every statement in the answer must agree with the guide.
2. Find the guide section that answers the question. List every rule in it about the question's topic, including rules for special cases, then check each one against the answer. The same meaning in other words counts as present. If one is missing, ok is false.
3. The answer must never add advice that is not in the guide."""


# The judge: a second Gemini call that grades the draft against the guide.
def judge(question: str, draft: str) -> dict:
    prompt = f"""You are a strict judge. Grade the answer using ONLY this guide.

Guide:
{GUIDE}

Question: {question}

Answer to grade: {draft}

Rules:
{JUDGE_RULES}

The label {LABEL} is allowed. Ignore it.
Reply in JSON, in this order (checks first, verdict last):
{{"checks": [{{"guide_rule": "...", "in_answer": true or false}}],
 "problem": "one sentence, or empty if ok",
 "ok": true or false}}"""

    reply = ask_gemini(prompt, json_mode=True)  # JSON only, no free text; retries on 503/429
    return json.loads(reply)  # JSON text -> Python dict
