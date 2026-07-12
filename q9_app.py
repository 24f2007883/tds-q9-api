import os
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from google import genai


app = FastAPI()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


class ProblemRequest(BaseModel):
    problem_id: str
    problem: str


SYSTEM_PROMPT = """
You are a reliable arithmetic word-problem solver.

Solve the given arithmetic word problem carefully.

Rules:
1. Identify exactly what the problem asks.
2. Ignore irrelevant distractor numbers.
3. Perform all necessary arithmetic correctly.
4. The final answer must be a single integer.
5. Return ONLY valid JSON with exactly two keys:
   "reasoning" and "answer"
6. "reasoning" must be a string of at least 80 characters explaining the calculation steps.
7. "answer" must be a JSON integer, not a string and not a float.
8. Do not return markdown or code fences.
9. Do not include any extra keys.

Example output:
{
    "reasoning": "First calculate the base cost by multiplying quantity and price. Then apply the required discount and tax according to the conditions given in the problem.",
    "answer": 945
}
"""


@app.post("/solve")
def solve(request: ProblemRequest):

    try:
        prompt = f"""
{SYSTEM_PROMPT}

Problem ID: {request.problem_id}

Problem:
{request.problem}
"""

        response = client.models.generate_content(
            model="gemini-3.1-flash-lite",
            contents=prompt
        )

        text = response.text.strip()

        # Remove markdown fences if Gemini adds them anyway
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]

        if text.endswith("```"):
            text = text[:-3]

        result = json.loads(text.strip())

        # Must have exactly two keys
        if set(result.keys()) != {"reasoning", "answer"}:
            raise ValueError(
                "Response must contain exactly 'reasoning' and 'answer'"
            )

        # reasoning must be a string >= 80 characters
        if not isinstance(result["reasoning"], str):
            raise ValueError("reasoning must be a string")

        if len(result["reasoning"]) < 80:
            raise ValueError(
                "reasoning must be at least 80 characters"
            )

        # Strict integer check
        # type() is used because isinstance(True, int) is True
        if type(result["answer"]) is not int:
            raise ValueError("answer must be a strict JSON integer")

        return {
            "reasoning": result["reasoning"],
            "answer": result["answer"]
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )