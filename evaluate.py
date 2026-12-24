"""Ask the real agent every test question, then score what it said with RAGAS.

    python evaluate.py            run, or carry on a run that stopped
    python evaluate.py --fresh    forget saved answers and start again

Use --fresh after changing the agent, or the old answers will be scored.
"""
import argparse
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from eval_logic import average, read_agent_run, routing_counts, unanswered
from eval_questions import QUESTIONS

ANSWERS_FILE = Path("eval_answers.jsonl")
RESULTS_FILE = Path("eval_results.json")
CHART_FILE = Path("evaluation_chart.png")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "gemini-3.5-flash-lite")
SECONDS_BETWEEN_QUESTIONS = 5  # stays under Groq's free limits


def load_answers():
    if not ANSWERS_FILE.exists():
        return []
    lines = ANSWERS_FILE.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def collect_answers(agent):
    """Ask the agent each question. Answers are saved one by one, so nothing is lost if it stops."""
    todo = unanswered(QUESTIONS, load_answers())
    print(f"{len(QUESTIONS) - len(todo)} answers already saved, {len(todo)} to go")
    for number, item in enumerate(todo, start=1):
        print(f"[{number}/{len(todo)}] {item['question']}")
        try:
            run = agent.invoke({"messages": [("user", item["question"])]})
        except Exception as error:
            print(f"    failed, will be retried next time: {error}")
        else:
            record = {**item, **read_agent_run(run["messages"])}
            with ANSWERS_FILE.open("a", encoding="utf-8") as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        time.sleep(SECONDS_BETWEEN_QUESTIONS)
    return load_answers()


def score(metric, answers, judge, embeddings):
    """Return one score per answer, in the same order."""
    from ragas import EvaluationDataset, SingleTurnSample, evaluate
    from ragas.run_config import RunConfig

    samples = [
        SingleTurnSample(
            user_input=a["question"],
            response=a["answer"],
            retrieved_contexts=a["contexts"],
            reference=a["reference"],
        )
        for a in answers
    ]
    result = evaluate(
        EvaluationDataset(samples=samples),
        metrics=[metric],
        llm=judge,
        embeddings=embeddings,
        run_config=RunConfig(max_workers=2),
    )
    return [row[metric.name] for row in result.scores]


def draw_chart(faithfulness, relevancy, model):
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 5))
    bars = plt.bar(["Faithfulness", "Answer relevancy"], [faithfulness, relevancy], width=0.4)
    plt.bar_label(bars, fmt="%.2f", padding=3)
    plt.ylim(0, 1.1)
    plt.ylabel("Score (0 to 1)")
    plt.title(f"Agent on {model}")
    plt.savefig(CHART_FILE, bbox_inches="tight")


def main():
    parser = argparse.ArgumentParser(description="Score the agent on the handbook questions.")
    parser.add_argument("--fresh", action="store_true", help="forget saved answers and start again")
    if parser.parse_args().fresh:
        ANSWERS_FILE.unlink(missing_ok=True)

    load_dotenv()
    from agent import agent, embeddings, llm

    answers = collect_answers(agent)
    missing = len(unanswered(QUESTIONS, answers))
    if missing:
        raise SystemExit(f"{missing} questions have no answer yet, so nothing was scored. Run this again.")

    from langchain_google_genai import ChatGoogleGenerativeAI
    from ragas.metrics import Faithfulness, ResponseRelevancy

    judge = ChatGoogleGenerativeAI(model=JUDGE_MODEL, temperature=0)
    # Faithfulness compares an answer with what was retrieved, so it needs a search to have happened.
    searched = [a for a in answers if a["contexts"]]
    faithful_scores = score(Faithfulness(), searched, judge, embeddings) if searched else []
    relevant_scores = score(ResponseRelevancy(), answers, judge, embeddings)

    faithfulness, faithful_count = average(faithful_scores)
    relevancy, relevant_count = average(relevant_scores)
    if faithfulness is None or relevancy is None:
        raise SystemExit("The judge returned no usable scores. Check GOOGLE_API_KEY and JUDGE_MODEL.")

    results = {
        "agent_model": llm.model_name,
        "judge_model": JUDGE_MODEL,
        "routing": routing_counts(answers),
        "faithfulness": {"score": round(faithfulness, 3), "answers_scored": faithful_count},
        "answer_relevancy": {"score": round(relevancy, 3), "answers_scored": relevant_count},
    }
    RESULTS_FILE.write_text(json.dumps(results, indent=2), encoding="utf-8")
    draw_chart(faithfulness, relevancy, llm.model_name)
    print(json.dumps(results, indent=2))
    print(f"Saved {RESULTS_FILE} and {CHART_FILE}. Every answer is in {ANSWERS_FILE}.")


if __name__ == "__main__":
    main()
