"""Terminal-based interface for the CodeAlpha FAQ Chatbot.

This module provides a clean command-line interface (CLI) over the core
FAQChatbot NLP engine in chatbot.py using Python's built-in input() and print().
"""

import os
import sys
from typing import Optional

from chatbot import ChatbotResponse, FAQChatbot

DATASET_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faqs.json")
EXIT_COMMANDS = frozenset({"exit", "quit", "bye"})


def initialize_chatbot(dataset_path: str = DATASET_PATH) -> Optional[FAQChatbot]:
    """Initialize the FAQChatbot engine with user-friendly error handling.

    Args:
        dataset_path: Path to the FAQ JSON dataset file.

    Returns:
        An initialized FAQChatbot instance, or None if initialization fails.
    """
    try:
        return FAQChatbot(dataset_path=dataset_path)
    except FileNotFoundError:
        print(
            f"\n[Error] FAQ dataset file not found at: '{dataset_path}'.\n"
            "Please ensure 'faqs.json' is located in the project directory."
        )
    except ValueError as exc:
        print(
            f"\n[Error] Invalid FAQ dataset: {exc}\n"
            "Please verify that 'faqs.json' contains valid FAQ records."
        )
    except Exception as exc:
        print(f"\n[Error] Failed to initialize the chatbot: {exc}")
    return None


def print_welcome_banner(bot: FAQChatbot) -> None:
    """Display the startup welcome message and usage instructions.

    Args:
        bot: Initialized FAQChatbot instance used to report dataset stats.
    """
    separator = "=" * 60
    print(f"\n{separator}")
    print("  CodeAlpha FAQ Chatbot (Terminal Edition)")
    print(separator)
    print(
        f"Loaded {len(bot.raw_faqs)} FAQ topics "
        f"({len(bot.indexed_questions)} indexed question patterns)."
    )
    print("\nHello! Ask me anything about the FAQs.")
    print("\nInstructions:")
    print("  - Type your question about the CodeAlpha AI internship and press Enter.")
    print("  - Type 'exit', 'quit', or 'bye' (or press Ctrl+C) to end the session.")
    print(separator)


def run_chat_loop(bot: FAQChatbot) -> None:
    """Run the interactive terminal conversation loop.

    Args:
        bot: Initialized FAQChatbot instance.
    """
    while True:
        try:
            user_input = input("\nYou: ")
        except (KeyboardInterrupt, EOFError):
            print("\n\nChatbot: Session ended. Goodbye!")
            break

        cleaned_input = user_input.strip()
        if not cleaned_input:
            print("Chatbot: Please enter a question, or type 'exit', 'quit', or 'bye' to leave.")
            continue

        if cleaned_input.lower() in EXIT_COMMANDS:
            print("Chatbot: Goodbye! Best of luck with your CodeAlpha internship.")
            break

        response: ChatbotResponse = bot.get_response(cleaned_input)
        print(f"Chatbot: {response.answer}")


def main() -> int:
    """Application entry point for the terminal FAQ chatbot.

    Returns:
        Exit status code (0 for success, 1 for initialization failure).
    """
    bot = initialize_chatbot(DATASET_PATH)
    if bot is None:
        return 1

    print_welcome_banner(bot)
    run_chat_loop(bot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
