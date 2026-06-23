# CodeAlpha_FAQChatbot

Simple FAQ chatbot using NLTK and scikit-learn (TF-IDF + Cosine Similarity) with a Tkinter GUI.

Setup

1. Create a virtual environment (recommended):

```bash
python -m venv .venv
source .venv/bin/activate    # On Windows: .venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Run the app:

```bash
python app.py
```

Notes

- The app will download necessary NLTK data on first run (punkt, wordnet, stopwords).
- FAQs are stored in `faq.json` and loaded at startup.
- If the bot cannot find a similar question above a threshold, it responds:
  "Sorry, I couldn't find an answer."

Project structure

See [structure.md](structure.md) for the folder layout.
