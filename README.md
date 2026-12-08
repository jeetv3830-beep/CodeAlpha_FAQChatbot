# CodeAlpha FAQ Chatbot

A lightweight, terminal-based FAQ chatbot built for **CodeAlpha AI Internship — Task 2**. It answers questions about the internship (task counts, submission rules, GitHub naming, project details, perks, and contact information) using traditional NLP (**TF-IDF** and **cosine similarity**) against a verified knowledge base in `faqs.json`.

The chatbot is **not** a generative AI or LLM application: every accepted reply is retrieved verbatim from `faqs.json`. If no FAQ meets the confidence and guard checks, it returns a polite fallback message instead of guessing.

---

## 1. Features

- **Terminal-first CLI**: Clean `input()` / `print()` interface in `main.py` with no web server overhead.
- **Unified Preprocessing**: Lowercasing, regex tokenization, English stopword removal (while preserving negation words like `no`, `not`, `never`), verb + noun lemmatization, and domain synonym normalization (`repo` → `repository`, `perks` → `benefit`).
- **Dual TF-IDF Indexes**: Word unigrams/bigrams (`ngram_range=(1, 2)`) combined with character n-grams (`char_wb`, `3–5`) to handle both standard phrasing and minor spelling typos.
- **Alternative Phrasing Coverage**: Indexes all 11 primary FAQ questions and 33 variations (44 total question patterns) mapped back to their original verified answers.
- **Guard Checks**:
  - Negation agreement check so negated queries do not reuse affirmative answers.
  - Minimum topic-word coverage (`>= 40%`) ignoring generic question-frame words (`tell`, `explain`, `please`, etc.).
  - Separate word (`0.35`) and character (`0.44`) cosine similarity thresholds.
- **Graceful Handling**: Safe fallbacks for empty input, unrelated questions, missing/malformed datasets, `exit`/`quit`/`bye`, `Ctrl+C`, and `EOFError`.
- **Offline Capable**: Works even if optional NLTK corpora are not downloaded, using built-in stopwords and rule-based lemmatization fallbacks.

---

## 2. Technologies Used

| Technology | Purpose |
| :--- | :--- |
| **Python 3.8+** | Core application and terminal I/O |
| **scikit-learn** | `TfidfVectorizer` and `cosine_similarity` |
| **NumPy** | Vector and similarity array operations |
| **NLTK** (optional) | WordNet lemmatization and English stopwords when corpora are installed |
| **pytest / unittest** | Automated unit and CLI test suites |

No paid APIs, API keys, or external LLM services are used.

---

## 3. How the Chatbot Works

```text
User Question
     │
     ▼
1. Preprocess (shared by corpus & query)
   lowercase → regex tokens → stopword removal (preserving no/not/never/…)
   → verb + noun lemmatization → domain synonyms
     │
     ▼
2. TF-IDF & Cosine Similarity
   • Word TF-IDF (1–2 grams) + Character TF-IDF (char_wb, 3–5 grams)
   • Aggregates max similarity per FAQ across its 44 indexed patterns
     │
     ▼
3. Guard Checks
   • Negation state must match between query and target FAQ
   • ≥ 40% of query topic words must appear (or fuzzy-match) in the FAQ
     │
     ▼
4. Decision
   • Word score ≥ 0.35           → Return verified answer from faqs.json
   • Else character score ≥ 0.44 → Return verified answer (typo fallback)
   • Else                        → Return polite fallback message
```

Cosine similarity scores are lexical similarity measures, **not probabilities** of correctness.

---

## 4. Project Structure

```text
CodeAlpha_FAQChatbot/
├── .gitignore          # Excludes venv/, caches, credentials, and OS/IDE files
├── chatbot.py          # NLP engine: preprocessing, TF-IDF indexing, matching, fallback
├── faqs.json           # Verified FAQ knowledge base (11 FAQs, 33 variations)
├── main.py             # Terminal interface: banner, input loop, error handling
├── pytest.ini          # Pytest configuration
├── README.md           # Project documentation
├── requirements.txt    # Python dependencies
├── test_chatbot.py     # Unit tests and 34-query evaluation set
└── test_main.py        # Terminal CLI unit tests
```

---

## 5. Installation Instructions

1. **Clone the repository**
   ```bash
   git clone https://github.com/jeetv3830-beep/CodeAlpha_FAQChatbot.git
   cd CodeAlpha_FAQChatbot
   ```

2. **Create and activate a virtual environment**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
     *(If script execution is blocked, run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` first.)*
   - **macOS / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Optional NLTK corpora setup** (the bot also works offline with built-in fallbacks):
   ```bash
   python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
   ```

---

## 6. How to Run the Application

```bash
python main.py
```

Type your question at the `You:` prompt. Enter `exit`, `quit`, or `bye` (or press `Ctrl+C`) to end the session.

---

## 7. Example Questions

```text
============================================================
  CodeAlpha FAQ Chatbot (Terminal Edition)
============================================================
Loaded 11 FAQ topics (44 indexed question patterns).

Hello! Ask me anything about the FAQs.

Instructions:
  - Type your question about the CodeAlpha AI internship and press Enter.
  - Type 'exit', 'quit', or 'bye' (or press Ctrl+C) to end the session.
============================================================

You: How many tasks do I need to complete?
Chatbot: The instructions ask interns to complete any 2 or 3 out of the 4 available tasks. The completion note also mentions a minimum of two or three tasks, so confirm the exact requirement with CodeAlpha if needed.

You: Who is CodeAlpha?
Chatbot: Website: www.codealpha.tech. WhatsApp: +91 9336576683. Email: services@codealpha.tech or services.codealpha@gmail.com.

You: What is the weather in Tokyo?
Chatbot: I'm sorry, I couldn't find a confident answer to your question in the FAQ knowledge base. Please try rephrasing your question, or contact CodeAlpha directly at services@codealpha.tech or via the official internship WhatsApp group for assistance.

You: exit
Chatbot: Goodbye! Best of luck with your CodeAlpha internship.
```

---

## 8. How to Run Tests

Run with `pytest`:
```bash
python -m pytest -v
```

Or with Python's built-in `unittest` runner:
```bash
python -m unittest discover -v
```

The test suite includes 24 tests covering dataset validation, preprocessing, all 33 variations, paraphrased and misspelled queries, negation handling, 34-query evaluation accuracy, fallback behavior, and the terminal loop.

---

## 9. CodeAlpha Internship Context

- **Organization:** [CodeAlpha](https://www.codealpha.tech)
- **Domain:** Artificial Intelligence Internship
- **Task:** Task 2 — Chatbot for FAQs (collect FAQs, preprocess text with NLP, match questions using cosine similarity, and display the best matching answer)
- **Repository Naming:** `CodeAlpha_FAQChatbot`
