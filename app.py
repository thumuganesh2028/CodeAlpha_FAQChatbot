import json
import os
import threading
import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
from tkinter import scrolledtext

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def ensure_nltk_resources():
    resources = ["punkt", "wordnet", "omw-1.4", "stopwords"]
    for r in resources:
        try:
            nltk.data.find(r)
        except LookupError:
            nltk.download(r)


class FAQChatbot:
    def __init__(self, faq_path, threshold=0.3):
        ensure_nltk_resources()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))
        self.threshold = threshold
        self.faq_path = faq_path
        self.faqs = self.load_faqs(faq_path)
        self.questions = [item["question"] for item in self.faqs]
        self.answers = [item["answer"] for item in self.faqs]

        self.vectorizer = TfidfVectorizer(tokenizer=self._nltk_tokenize)
        if self.questions:
            self.tfidf_matrix = self.vectorizer.fit_transform(self.questions)
        else:
            self.tfidf_matrix = None

    def load_faqs(self, path):
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data

    def _nltk_tokenize(self, text):
        try:
            tokens = word_tokenize(text.lower())
        except Exception:
            tokens = text.lower().split()
        tokens = [t for t in tokens if t.isalpha() and t not in self.stop_words]
        tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        return tokens

    def find_best_answer(self, question):
        if not self.questions:
            return None, 0.0
        q_vec = self.vectorizer.transform([question])
        sims = cosine_similarity(q_vec, self.tfidf_matrix)[0]
        best_idx = int(np.argmax(sims))
        best_score = float(sims[best_idx])
        if best_score >= self.threshold:
            return self.answers[best_idx], best_score
        return None, best_score


class ChatGUI:
    def __init__(self, root, bot: FAQChatbot):
        self.root = root
        self.bot = bot
        self.root.title("CodeAlpha FAQ Chatbot")
        self.root.geometry("600x600")
        self._build_ui()

    def _build_ui(self):
        mainframe = ttk.Frame(self.root, padding="8")
        mainframe.pack(fill=tk.BOTH, expand=True)

        self.chat_win = scrolledtext.ScrolledText(mainframe, wrap=tk.WORD, state=tk.DISABLED)
        self.chat_win.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.chat_win.tag_config("user", foreground="#1a73e8", justify="right")
        self.chat_win.tag_config("bot", foreground="#111111", justify="left")
        self.chat_win.tag_config("meta", foreground="#666666", font=(None, 8))

        entry_frame = ttk.Frame(mainframe)
        entry_frame.pack(fill=tk.X, padx=4, pady=4)

        self.msg_entry = ttk.Entry(entry_frame)
        self.msg_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.msg_entry.bind("<Return>", self._on_send)

        send_btn = ttk.Button(entry_frame, text="Send", command=self._on_send)
        send_btn.pack(side=tk.LEFT)

        clear_btn = ttk.Button(mainframe, text="Clear Chat", command=self._clear_chat)
        clear_btn.pack(side=tk.BOTTOM, pady=(4, 0))

        self._insert_bot_message("Hello! I'm CodeAlpha — ask me anything from the FAQ.")

    def _insert_user_message(self, text):
        self.chat_win.config(state=tk.NORMAL)
        self.chat_win.insert(tk.END, f"You: {text}\n", "user")
        self.chat_win.insert(tk.END, "\n")
        self.chat_win.see(tk.END)
        self.chat_win.config(state=tk.DISABLED)

    def _insert_bot_message(self, text):
        self.chat_win.config(state=tk.NORMAL)
        self.chat_win.insert(tk.END, f"Bot: {text}\n", "bot")
        self.chat_win.insert(tk.END, "\n")
        self.chat_win.see(tk.END)
        self.chat_win.config(state=tk.DISABLED)

    def _on_send(self, event=None):
        query = self.msg_entry.get().strip()
        if not query:
            return
        self.msg_entry.delete(0, tk.END)
        self._insert_user_message(query)
        threading.Thread(target=self._handle_query, args=(query,), daemon=True).start()

    def _handle_query(self, query):
        answer, score = self.bot.find_best_answer(query)
        if answer:
            self._insert_bot_message(answer)
        else:
            self._insert_bot_message("Sorry, I couldn't find an answer.")

    def _clear_chat(self):
        if messagebox.askyesno("Clear Chat", "Clear the chat history?"):
            self.chat_win.config(state=tk.NORMAL)
            self.chat_win.delete(1.0, tk.END)
            self.chat_win.config(state=tk.DISABLED)


def main():
    base = os.path.dirname(__file__)
    faq_path = os.path.join(base, "faq.json")
    bot = FAQChatbot(faq_path)
    root = tk.Tk()
    gui = ChatGUI(root, bot)
    root.mainloop()


if __name__ == "__main__":
    main()
