import json
from typing import Any
def export_summary_as_md(summary: str, title: str = "News Summary") -> str:
    """Convert summary text to Markdown format."""
    md_lines = [
        f"# {title}",
        "",
        summary.strip(),
        ""
    ]
    return "\n".join(md_lines)
def export_quiz_as_txt(quiz_text: str) -> str:
    """Return quiz text as plain text format."""
    return quiz_text


def export_quiz_as_json(quiz_text: str) -> str:
    """Convert quiz text to JSON format."""
    questions = []
    lines = quiz_text.strip().split("\n")
    current_question = None
    current_options = []
    current_answer = None

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith("Q") and ":" in line:
            if current_question is not None:
                questions.append({
                    "question": current_question,
                    "options": current_options,
                    "answer": current_answer
                })
            current_question = line.split(":", 1)[1].strip()
            current_options = []
            current_answer = None
        elif line.startswith(("A.", "B.", "C.", "D.")):
            current_options.append(line[2:].strip())
        elif line.startswith("Answer:"):
            current_answer = line.split(":", 1)[1].strip()

    if current_question is not None:
        questions.append({
            "question": current_question,
            "options": current_options,
            "answer": current_answer
        })

    return json.dumps({"quiz": questions}, indent=2)
