"""Unit tests for the terminal-based FAQ chatbot interface in main.py."""

import io
import os
import unittest
from unittest.mock import patch

import main
from chatbot import DEFAULT_FALLBACK_MESSAGE, FAQChatbot


class TestTerminalChatbot(unittest.TestCase):
    """Test suite for CLI startup, chat loop, and error handling in main.py."""

    @classmethod
    def setUpClass(cls) -> None:
        """Initialize a shared FAQChatbot instance for chat loop tests."""
        cls.dataset_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "faqs.json"
        )
        cls.bot = FAQChatbot(dataset_path=cls.dataset_path)

    def test_initialize_chatbot_success(self) -> None:
        """Verify initialize_chatbot returns an FAQChatbot instance for a valid path."""
        bot = main.initialize_chatbot(self.dataset_path)
        self.assertIsNotNone(bot)
        self.assertIsInstance(bot, FAQChatbot)

    def test_initialize_chatbot_missing_file(self) -> None:
        """Verify missing dataset prints a friendly error and returns None."""
        with patch("sys.stdout", new_callable=io.StringIO) as fake_out:
            bot = main.initialize_chatbot("missing_faqs_file.json")
        self.assertIsNone(bot)
        self.assertIn("FAQ dataset file not found", fake_out.getvalue())

    def test_print_welcome_banner(self) -> None:
        """Verify welcome banner displays title, counts, and exit instructions."""
        with patch("sys.stdout", new_callable=io.StringIO) as fake_out:
            main.print_welcome_banner(self.bot)
        output = fake_out.getvalue()
        self.assertIn("CodeAlpha FAQ Chatbot", output)
        self.assertIn("exit", output)
        self.assertIn("quit", output)
        self.assertIn("bye", output)

    def test_chat_loop_exact_unrelated_empty_and_exit(self) -> None:
        """Verify empty input, exact FAQ match, unrelated fallback, and exit commands."""
        inputs = [
            "",
            "   ",
            "How many tasks do I need to complete?",
            "What is the weather in Tokyo?",
            "EXIT",
        ]
        with patch("builtins.input", side_effect=inputs), patch(
            "sys.stdout", new_callable=io.StringIO
        ) as fake_out:
            main.run_chat_loop(self.bot)

        output = fake_out.getvalue()
        self.assertIn("Please enter a question", output)
        self.assertIn(
            "complete any 2 or 3 out of the 4 available tasks",
            output,
        )
        self.assertIn(DEFAULT_FALLBACK_MESSAGE, output)
        self.assertIn("Goodbye!", output)

    def test_chat_loop_quit_and_bye_commands(self) -> None:
        """Verify 'quit' and 'bye' both terminate the chat loop cleanly."""
        for cmd in ("quit", "bye"):
            with patch("builtins.input", side_effect=[cmd]), patch(
                "sys.stdout", new_callable=io.StringIO
            ) as fake_out:
                main.run_chat_loop(self.bot)
            self.assertIn("Goodbye!", fake_out.getvalue())

    def test_chat_loop_keyboard_interrupt_and_eof(self) -> None:
        """Verify Ctrl+C (KeyboardInterrupt) and EOFError exit gracefully."""
        for exc in (KeyboardInterrupt, EOFError):
            with patch("builtins.input", side_effect=exc), patch(
                "sys.stdout", new_callable=io.StringIO
            ) as fake_out:
                main.run_chat_loop(self.bot)
            self.assertIn("Session ended. Goodbye!", fake_out.getvalue())

    def test_main_returns_nonzero_on_init_failure(self) -> None:
        """Verify main() returns 1 when chatbot initialization fails."""
        with patch("main.initialize_chatbot", return_value=None):
            self.assertEqual(main.main(), 1)

    def test_main_returns_zero_on_clean_exit(self) -> None:
        """Verify main() returns 0 on normal startup and exit."""
        with patch("builtins.input", side_effect=["quit"]), patch(
            "sys.stdout", new_callable=io.StringIO
        ) as fake_out:
            exit_code = main.main()
        self.assertEqual(exit_code, 0)
        self.assertIn("CodeAlpha FAQ Chatbot", fake_out.getvalue())


if __name__ == "__main__":
    unittest.main()
