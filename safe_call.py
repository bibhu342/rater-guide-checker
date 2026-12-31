# One safe way to call Gemini
# On a temporary error (503 server busy, 429 too many requests) wait and try again.
# Any other error (wrong key, bad request) stops at once: waiting would not fix it.

import time

from dotenv import load_dotenv
from google import genai
from google.genai import errors
from langsmith import traceable

load_dotenv()            # reads the API key from .env (never written in the code)
client = genai.Client()

MODEL = "gemini-flash-lite-latest"
RETRY_CODES = (429, 503)  # temporary errors worth waiting for
WAITS = (5, 15, 30)       # seconds to wait before attempt 2, 3 and 4 (backoff)


def with_retry(call, waits=WAITS):
    """Run call(). On 429/503, wait and try again. Give up after len(waits) retries."""
    attempt = 1
    while True:
        try:
            return call()                      # worked -> hand back the result
        except errors.APIError as e:
            if e.code not in RETRY_CODES:      # e.g. 400, 403: not temporary
                print(f"   error {e.code}: not temporary -> stop, no retry")
                raise
            if attempt > len(waits):           # all waits used up
                print(f"   error {e.code}: still failing after {attempt} attempts -> give up")
                raise
            wait = waits[attempt - 1]
            print(f"   error {e.code} on attempt {attempt} -> waiting {wait} s, then retry")
            time.sleep(wait)
            attempt += 1


# Step 3.21: run_type="llm" marks this as a model call in the LangSmith trace
@traceable(run_type="llm")
def ask_gemini(prompt: str, json_mode: bool = False) -> str:
    """Send one prompt to Gemini with retries. Returns the reply text."""
    config = {"response_mime_type": "application/json"} if json_mode else None

    def call():
        return client.models.generate_content(model=MODEL, contents=prompt, config=config)

    return with_retry(call).text
