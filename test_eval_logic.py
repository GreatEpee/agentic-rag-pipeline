import unittest
from types import SimpleNamespace

from eval_logic import average, read_agent_run, routing_counts, unanswered
from eval_questions import QUESTIONS


def message(kind, content, name=None):
    return SimpleNamespace(type=kind, content=content, name=name)


class ReadAgentRunTests(unittest.TestCase):
    def test_keeps_the_final_answer_and_what_was_retrieved(self):
        run = read_agent_run([
            message("human", "Does Valve have managers?"),
            message("ai", ""),
            message("tool", "Valve is flat.", "search_handbook"),
            message("ai", "No."),
        ])
        self.assertEqual(run, {"answer": "No.", "tools": ["search_handbook"], "contexts": ["Valve is flat."]})

    def test_an_answer_without_a_search_has_no_contexts(self):
        run = read_agent_run([message("human", "Hi"), message("ai", "Hello")])
        self.assertEqual((run["tools"], run["contexts"]), ([], []))

    def test_structured_tool_output_becomes_text(self):
        run = read_agent_run([message("tool", [{"url": "x"}], "web"), message("ai", "Done")])
        self.assertEqual(run["contexts"], ['[{"url": "x"}]'])


class ScoreTests(unittest.TestCase):
    def test_failed_judgements_are_left_out_not_counted_as_zero(self):
        self.assertEqual(average([1.0, float("nan"), 0.5, None]), (0.75, 2))

    def test_no_usable_scores(self):
        self.assertEqual(average([float("nan")]), (None, 0))

    def test_routing_counts(self):
        answers = [{"tools": ["search_handbook"]}, {"tools": ["tavily"]}, {"tools": []}]
        self.assertEqual(
            routing_counts(answers),
            {"searched_handbook": 1, "answered_without_searching": 1, "total": 3},
        )


class QuestionTests(unittest.TestCase):
    def test_questions_are_complete_and_unique(self):
        self.assertEqual(len(QUESTIONS), 25)
        self.assertEqual(len({q["question"] for q in QUESTIONS}), 25)
        self.assertTrue(all(q["reference"] for q in QUESTIONS))

    def test_a_stopped_run_carries_on(self):
        left = unanswered(QUESTIONS, [{"question": QUESTIONS[0]["question"]}])
        self.assertEqual(left, QUESTIONS[1:])


if __name__ == "__main__":
    unittest.main()
