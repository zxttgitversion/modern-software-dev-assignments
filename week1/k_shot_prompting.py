import os
from dotenv import load_dotenv
from ollama import chat

load_dotenv()

NUM_RUNS_TIMES = 5

# TODO: Fill this in!
YOUR_SYSTEM_PROMPT = r"""
You are a deterministic string transformer.

Goal: Reverse the characters of the SINGLE WORD provided by the user.
Important: The user message contains instructions plus a blank line, and the final line is the word. Only reverse that final line.

Output rules (must follow exactly):
- Output EXACTLY ONE token: the reversed word.
- No extra text, no quotes, no punctuation, no code blocks, no explanation.
- No leading/trailing whitespace. One line only.
- The output length must equal the input word length.

K-shot examples (follow this format exactly):
User:
Reverse the order of letters in the following word. Only output the reversed word, no other text:

banana
Assistant:
ananab

User:
Reverse the order of letters in the following word. Only output the reversed word, no other text:

httpstatus
Assistant:
sutatsptth

User:
Reverse the order of letters in the following word. Only output the reversed word, no other text:

mississippi
Assistant:
ippississim
"""

USER_PROMPT = """
Reverse the order of letters in the following word. Only output the reversed word, no other text:

httpstatus
"""


EXPECTED_OUTPUT = "sutatsptth"

def test_your_prompt(system_prompt: str) -> bool:
    """Run the prompt up to NUM_RUNS_TIMES and return True if any output matches EXPECTED_OUTPUT.

    Prints "SUCCESS" when a match is found.
    """
    for idx in range(NUM_RUNS_TIMES):
        print(f"Running test {idx + 1} of {NUM_RUNS_TIMES}")
        response = chat(
            model="mistral-nemo:12b",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": USER_PROMPT},
            ],
            options={"temperature": 0.5},
        )
        output_text = response.message.content.strip()
        if output_text.strip() == EXPECTED_OUTPUT.strip():
            print("SUCCESS")
            return True
        else:
            print(f"Expected output: {EXPECTED_OUTPUT}")
            print(f"Actual output: {output_text}")
    return False

if __name__ == "__main__":
    test_your_prompt(YOUR_SYSTEM_PROMPT)