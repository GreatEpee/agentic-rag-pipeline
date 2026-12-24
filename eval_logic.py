"""The parts of the evaluation that need no API keys, so they can be tested offline."""
import json
import math

HANDBOOK_TOOL = "search_handbook"


def read_agent_run(messages):
    """Pull the final answer, the tools used and the text they returned out of an agent run."""
    tool_messages = [m for m in messages if m.type == "tool"]
    return {
        "answer": _as_text(messages[-1].content),
        "tools": [m.name for m in tool_messages],
        "contexts": [_as_text(m.content) for m in tool_messages],
    }


def unanswered(questions, answers):
    """Questions with no saved answer yet, so a stopped run can carry on."""
    done = {answer["question"] for answer in answers}
    return [q for q in questions if q["question"] not in done]


def average(scores):
    """Mean of the usable scores and how many there were. A failed judgement is not a zero."""
    usable = [s for s in scores if s is not None and not math.isnan(s)]
    return (sum(usable) / len(usable) if usable else None), len(usable)


def routing_counts(answers):
    """How often the agent searched the handbook. Every test question is about the handbook."""
    return {
        "searched_handbook": sum(HANDBOOK_TOOL in a["tools"] for a in answers),
        "answered_without_searching": sum(not a["tools"] for a in answers),
        "total": len(answers),
    }


def _as_text(content):
    return content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
