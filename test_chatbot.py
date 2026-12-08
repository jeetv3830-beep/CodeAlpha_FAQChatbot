"""Unit tests for the FAQChatbot NLP engine.

Covers:
1. FAQ dataset loading and indexing
2. Text preprocessing, lemmatization, and negation preservation
3. Question variation resolution
4. Exact question matching
5. Paraphrased question matching
6. Unknown question fallback & confidence thresholding
7. Empty and whitespace-only input handling
8. Malformed and missing dataset error handling
"""

import json
import os
import tempfile
import unittest

from chatbot import FAQChatbot, DEFAULT_CONFIDENCE_THRESHOLD


class TestFAQChatbot(unittest.TestCase):
    """Test suite for FAQChatbot class and NLP matching."""

    @classmethod
    def setUpClass(cls) -> None:
        """Initialize chatbot instance once for test suite performance."""
        cls.dataset_path = os.path.join(os.path.dirname(__file__), "faqs.json")
        cls.bot = FAQChatbot(dataset_path=cls.dataset_path, confidence_threshold=0.35)

    def test_faq_loading(self) -> None:
        """Test 1: Verify FAQ dataset is properly loaded and validated."""
        self.assertGreater(len(self.bot.raw_faqs), 0)
        self.assertEqual(len(self.bot.raw_faqs), 11)

        for faq in self.bot.raw_faqs:
            self.assertIn("id", faq)
            self.assertIn("question", faq)
            self.assertIn("answer", faq)
            self.assertIn("variations", faq)
            self.assertTrue(len(faq["question"].strip()) > 0)
            self.assertTrue(len(faq["answer"].strip()) > 0)

        self.assertEqual(len(self.bot.indexed_questions), 44)
        self.assertEqual(len(self.bot.preprocessed_corpus), 44)
        self.assertIsNotNone(self.bot.tfidf_matrix)

    def test_text_preprocessing(self) -> None:
        """Test 2: Verify lowercase, lemmatization, tokenization and negation preservation."""
        preprocessed = self.bot.preprocess_text("HOW MANY TASKS?!")
        self.assertIn("task", preprocessed)
        self.assertNotIn("tasks", preprocessed)

        self.assertEqual(self.bot.preprocess_text("submitting projects"), "submit project")
        self.assertEqual(self.bot.preprocess_text("completed certificates"), "complete certificate")

        negation_processed = self.bot.preprocess_text("do not submit code")
        self.assertIn("not", negation_processed)

        digit_processed = self.bot.preprocess_text("task 2 details")
        self.assertIn("2", digit_processed)

    def test_question_variations(self) -> None:
        """Test 3: Verify that variation queries successfully resolve to their parent FAQ."""
        res1 = self.bot.get_response("How many projects are required?")
        self.assertTrue(res1.is_accepted)
        self.assertEqual(res1.faq_id, 1)

        res2 = self.bot.get_response("Where do I submit my code?")
        self.assertTrue(res2.is_accepted)
        self.assertEqual(res2.faq_id, 2)

        res11 = self.bot.get_response("What is the CodeAlpha email address?")
        self.assertTrue(res11.is_accepted)
        self.assertEqual(res11.faq_id, 11)

        res_who = self.bot.get_response("Who is CodeAlpha?")
        self.assertTrue(res_who.is_accepted)
        self.assertEqual(res_who.faq_id, 11)
        self.assertIn("www.codealpha.tech", res_who.answer)

        res_about = self.bot.get_response("Tell me about CodeAlpha.")
        self.assertTrue(res_about.is_accepted)
        self.assertEqual(res_about.faq_id, 11)

    def test_exact_question_matching(self) -> None:
        """Test 4: Verify exact primary question matching yields high similarity scores."""
        query = "How many tasks do I need to complete?"
        response = self.bot.get_response(query)
        self.assertTrue(response.is_accepted)
        self.assertEqual(response.faq_id, 1)
        self.assertGreaterEqual(response.similarity_score, 0.95)
        self.assertIn("complete any 2 or 3 out of the 4 available tasks", response.answer)

        response5 = self.bot.get_response("Do I need to post about my internship on LinkedIn?")
        self.assertTrue(response5.is_accepted)
        self.assertEqual(response5.faq_id, 5)

    def test_paraphrased_question_matching(self) -> None:
        """Test 5: Verify paraphrased, colloquial questions match correctly."""
        res = self.bot.get_response("Where should I push my GitHub code?")
        self.assertTrue(res.is_accepted)
        self.assertEqual(res.faq_id, 2)

        res = self.bot.get_response("Will I get an internship completion certificate and recommendation?")
        self.assertTrue(res.is_accepted)
        self.assertEqual(res.faq_id, 10)

        res = self.bot.get_response("Where is the project submission link sent?")
        self.assertTrue(res.is_accepted)
        self.assertEqual(res.faq_id, 4)

    def test_unknown_question_fallback(self) -> None:
        """Test 6: Verify out-of-scope or unrelated queries trigger the fallback response."""
        unrelated_queries = [
            "What is the capital of France?",
            "How do I cook pasta with tomato sauce?",
            "What will the stock market do tomorrow?",
            "Can you write a poem about artificial intelligence?",
        ]
        for query in unrelated_queries:
            response = self.bot.get_response(query)
            self.assertFalse(response.is_accepted)
            self.assertIsNone(response.faq_id)
            self.assertEqual(response.answer, self.bot.fallback_message)
            self.assertLess(response.similarity_score, self.bot.confidence_threshold)

    def test_empty_and_whitespace_input(self) -> None:
        """Test 7: Verify empty, None, and whitespace-only inputs are safely validated."""
        empty_inputs = ["", "   ", "\t\n", None, "???!!!..."]
        for inp in empty_inputs:
            response = self.bot.get_response(inp)
            self.assertFalse(response.is_accepted)
            self.assertEqual(response.similarity_score, 0.0)
            self.assertIsNone(response.faq_id)

    def test_confidence_threshold_adjustment(self) -> None:
        """Verify that dynamic threshold adjustments affect acceptance."""
        query = "How many tasks should I finish?"
        self.bot.confidence_threshold = 0.35
        res_normal = self.bot.get_response(query)
        self.assertTrue(res_normal.is_accepted)

        self.bot.confidence_threshold = 0.999
        res_strict = self.bot.get_response("Tell me what tasks I must finish")
        self.assertFalse(res_strict.is_accepted)

        self.bot.confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD

    def test_malformed_dataset_handling(self) -> None:
        """Test 8: Verify robust exceptions on missing or malformed dataset files."""
        with self.assertRaises(FileNotFoundError):
            FAQChatbot("non_existent_file_path_12345.json")

        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json") as f:
            f.write("{ invalid json [")
            bad_json_path = f.name

        try:
            with self.assertRaises(ValueError):
                FAQChatbot(bad_json_path)
        finally:
            if os.path.exists(bad_json_path):
                os.remove(bad_json_path)

        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json") as f:
            f.write("[]")
            empty_json_path = f.name

        try:
            with self.assertRaises(ValueError):
                FAQChatbot(empty_json_path)
        finally:
            if os.path.exists(empty_json_path):
                os.remove(empty_json_path)

        with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json") as f:
            f.write(json.dumps([{"id": 1, "question": "Where is the answer?"}]))
            missing_field_path = f.name

        try:
            with self.assertRaises(ValueError):
                FAQChatbot(missing_field_path)
        finally:
            if os.path.exists(missing_field_path):
                os.remove(missing_field_path)


    EVALUATION_SET = [
        ("How many tasks do I need to complete?", 1),
        ("Where should I upload my source code?", 2),
        ("What should my GitHub repository be named?", 3),
        ("Where do I submit my completed task?", 4),
        ("Do I need to post about my internship on LinkedIn?", 5),
        ("What benefits do interns receive?", 10),
        ("How can I contact CodeAlpha?", 11),
        ("What is the minimum number of tasks?", 1),
        ("Where do I submit my code?", 2),
        ("How should I name my GitHub repo?", 3),
        ("Tell me about task two", 7),
        ("What is object detection and tracking?", 9),
        ("What does CodeAlpha do?", 11),
        ("how many tasks do i need to complete", 1),
        ("HOW MANY TASKS?!", 1),
        ("  Where   should   I   upload   my   source   code??  ", 2),
        ("Where should I push my GitHub code?", 2),
        ("Where is the form for submitting my finished task?", 4),
        ("Will I get an internship completion certificate and recommendation?", 10),
        ("Whr shoud I uplod my sourc code?", 2),
        ("Whr shoud I uplod my sourc?", 2),
        ("Where do I put my code?", 2),
        ("Where do I submit my finished assignment?", 4),
        ("Which task is about object detection?", 9),
        ("Do I NOT need to post about my internship on LinkedIn?", None),
        ("Is a LinkedIn post not required?", None),
        ("What is the capital of France?", None),
        ("How do I cook pasta with tomato sauce?", None),
        ("What is the weather in Tokyo?", None),
        ("Tell me a joke", None),
        ("Explain quantum physics", None),
        ("What is artificial intelligence?", None),
        ("Tell me something unrelated.", None),
        ("Which internship task uses NLP and cosine similarity?", None),
    ]

    def test_evaluation_set(self) -> None:
        """Measure accepted matches and safe fallbacks across the evaluation set."""
        correct = 0
        for query, expected_id in self.EVALUATION_SET:
            with self.subTest(query=query):
                response = self.bot.get_response(query)
                actual_id = response.faq_id if response.is_accepted else None
                self.assertEqual(actual_id, expected_id)
                correct += 1
        print(f"\nEvaluation accuracy: {correct}/{len(self.EVALUATION_SET)}")

    def test_all_variations_map_to_original_answer(self) -> None:
        """Every alternative phrasing must return its own FAQ's original answer."""
        for faq in self.bot.raw_faqs:
            for variation in faq["variations"]:
                with self.subTest(variation=variation):
                    response = self.bot.get_response(variation)
                    self.assertTrue(response.is_accepted)
                    self.assertEqual(response.faq_id, faq["id"])
                    self.assertEqual(response.answer, faq["answer"])

    def test_negation_changes_outcome(self) -> None:
        """A negated question must not reuse the positive FAQ answer."""
        positive = self.bot.get_response("Do I need to post about my internship on LinkedIn?")
        self.assertTrue(positive.is_accepted)
        self.assertEqual(positive.faq_id, 5)
        for negated in (
            "Do I NOT need to post about my internship on LinkedIn?",
            "Is a LinkedIn post not required?",
        ):
            response = self.bot.get_response(negated)
            self.assertFalse(response.is_accepted)
            self.assertEqual(response.answer, self.bot.fallback_message)

    def test_similar_questions_do_not_cross_answer(self) -> None:
        """Nearby FAQ topics must resolve to their own answers, not each other's."""
        cases = [
            ("Where do I submit my code?", 2),
            ("Where do I submit my completed task?", 4),
            ("How should I name my GitHub repo?", 3),
            ("Which task is about object detection?", 9),
        ]
        for query, expected_id in cases:
            with self.subTest(query=query):
                response = self.bot.get_response(query)
                self.assertTrue(response.is_accepted)
                self.assertEqual(response.faq_id, expected_id)

    def test_low_confidence_fallback(self) -> None:
        """A stricter threshold rejects even a normally accepted question."""
        self.bot.confidence_threshold = 1.0
        try:
            response = self.bot.get_response("Tell me what tasks I must finish")
            self.assertFalse(response.is_accepted)
            self.assertIsNone(response.faq_id)
            self.assertEqual(response.answer, self.bot.fallback_message)
        finally:
            self.bot.confidence_threshold = DEFAULT_CONFIDENCE_THRESHOLD

    def test_additional_malformed_datasets(self) -> None:
        """Reject wrong root types, wrong record types, and wrong field types."""
        invalid_payloads = [
            {"id": 1, "question": "Q?", "answer": "A."},
            ["not a dict"],
            [{"id": 1, "question": 42, "answer": "A."}],
            [{"id": 1, "question": "Q?", "answer": None}],
            [{"id": 1, "question": "Q?", "answer": "A.", "variations": "nope"}],
            [{"id": 1, "question": "   ", "answer": "A."}],
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                with tempfile.NamedTemporaryFile("w", delete=False, suffix=".json", encoding="utf-8") as f:
                    json.dump(payload, f)
                    path = f.name
                try:
                    with self.assertRaises(ValueError):
                        FAQChatbot(path)
                finally:
                    os.remove(path)

    def test_spelling_variant_uses_character_similarity(self) -> None:
        """A query with no shared words can still match by character n-grams."""
        query = "Whr shoud I uplod my sourc?"
        query_tokens = set(self.bot.preprocess_text(query).split())
        self.assertFalse(query_tokens & {"code", "source", "upload", "where", "should"})
        response = self.bot.get_response(query)
        self.assertTrue(response.is_accepted)
        self.assertEqual(response.faq_id, 2)
        self.assertEqual(response.answer, self.bot.raw_faqs[1]["answer"])


if __name__ == "__main__":
    unittest.main()
