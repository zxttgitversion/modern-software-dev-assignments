import os
import re
from collections import Counter
from dotenv import load_dotenv
from ollama import chat

load_dotenv()

NUM_RUNS_TIMES = 5

# TODO: Fill this in! Try to get as close to 100% correctness across all runs as possible.
YOUR_SYSTEM_PROMPT = r"""
You are a careful word-problem solver.

Solve step by step with clear arithmetic. Use this method:
1) Identify total distance.
2) Convert each stop description into an exact mile marker from the start.
3) Compute the distance between the two mile markers.

Output format rules:
- End with a FINAL line exactly: Answer: <integer>
- The last line must contain only that answer line (no extra words).
- Do not include any other lines starting with "Answer:" except the final one.

Double-check the arithmetic before finalizing.
"""

USER_PROMPT = """
Solve this problem, then give the final answer on the last line as "Answer: <number>".

Henry made two stops during his 60-mile bike trip. He first stopped after 20
miles. His second stop was 15 miles before the end of the trip. How many miles
did he travel between his first and second stops?
"""

EXPECTED_OUTPUT = "Answer: 25"


def extract_final_answer(text: str) -> str:
    """Extract the final 'Answer: ...' line from a verbose reasoning trace.

    - Finds the LAST line that starts with 'Answer:' (case-insensitive)
    - Normalizes to 'Answer: <number>' when a number is present
    - Falls back to returning the matched content if no number is detected
    """
    matches = re.findall(r"(?mi)^\s*answer\s*:\s*(.+)\s*$", text)
    if matches:
        value = matches[-1].strip()
        num_match = re.search(r"-?\d+(?:\.\d+)?", value.replace(",", ""))
        if num_match:
            return f"Answer: {num_match.group(0)}"
        return f"Answer: {value}"
    return text.strip()


def test_your_prompt(system_prompt: str) -> bool:
    """Run the prompt NUM_RUNS_TIMES, majority-vote on the extracted 'Answer: ...' lines.

    Prints "SUCCESS" if the majority answer equals EXPECTED_OUTPUT.
    """
    answers: list[str] = []
    for idx in range(NUM_RUNS_TIMES):
        print(f"Running test {idx + 1} of {NUM_RUNS_TIMES}")
        response = chat(
            model="llama3.1:8b",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": USER_PROMPT},
            ],
            options={"temperature": 1},
        )
        output_text = response.message.content
        final_answer = extract_final_answer(output_text)
        print(f"Run {idx + 1} answer: {final_answer}")
        answers.append(final_answer.strip())

    if not answers:
        print("No answers produced.")
        return False

    counts = Counter(answers)
    majority_answer, majority_count = counts.most_common(1)[0]
    print(f"Majority answer: {majority_answer} ({majority_count}/{len(answers)})")

    if majority_answer.strip() == EXPECTED_OUTPUT.strip():
        print("SUCCESS")
        return True

    # Print distribution for debugging when majority does not match expected
    print(f"Expected output: {EXPECTED_OUTPUT}")
    print("Answer distribution:")
    for answer, count in counts.most_common():
        print(f"  {answer}: {count}")
    return False


if __name__ == "__main__":
    test_your_prompt(YOUR_SYSTEM_PROMPT)


"""
# Example output from running the above code with a good system prompt:
Running test 1 of 5
Run 1 answer: Answer: 25
Running test 2 of 5
Run 2 answer: Answer: 25
Running test 3 of 5
Run 3 answer: Answer: 25
Running test 4 of 5
Run 4 answer: To solve this problem, I will follow the steps you provided.

1) Identify total distance: The total distance is given as 60 miles.
2) Convert each stop description into an exact mile marker from the start:
   - First stop after 20 miles: This means the first stop is at mile marker 20.0.
   - Second stop was 15 miles before the end of the trip: Since the total trip distance is 60 miles, and he stopped 15 miles before the end, his second stop is at mile marker (60 - 15) = 45.0.

3) Compute the distance between the two mile markers:
   Distance between first and second stops = Mile marker for second stop - Mile marker for first stop
   = 45.0 - 20.0
   = 25.0 miles

FINAL Answer: 25
Running test 5 of 5
Run 5 answer: Answer: 25
Majority answer: Answer: 25 (4/5)
SUCCESS


因为这题的判分逻辑只会用正则去找以 Answer: 开头的行，找不到就“退化”为把整段输出当作 final answer 打印出来。
"""