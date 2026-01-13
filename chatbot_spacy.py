import spacy
from spacy.matcher import PhraseMatcher

# Load spaCy model
nlp = spacy.load("en_core_web_md")

# -------- Knowledge Base (You can edit this) --------
faq_data = [
    {"question": "What is your name?", "answer": "I am your NLP Chatbot 🤖."},
    {"question": "What can you do?", "answer": "I can answer queries based on my knowledge base using NLP."},
    {"question": "How are you?", "answer": "I'm running perfectly fine 😄. What about you?"},
    {"question": "What is NLP?", "answer": "NLP (Natural Language Processing) helps computers understand human language."},
    {"question": "What is Python?", "answer": "Python is a high-level programming language widely used for AI, ML, and web development."},
    {"question": "Tell me about machine learning", "answer": "Machine learning is a method where systems learn patterns from data and improve automatically."},
    {"question": "What is spaCy?", "answer": "spaCy is an NLP library for tasks like tokenization, similarity, NER, and more."},
    {"question": "What is NLTK?", "answer": "NLTK is a popular NLP library used for text processing and linguistic analysis."}
]

# Prepare documents for similarity matching
faq_docs = [(item["question"], nlp(item["question"]), item["answer"]) for item in faq_data]

# Phrase Matcher for direct matches
matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
patterns = [nlp(item["question"]) for item in faq_data]
matcher.add("FAQ_QUESTIONS", patterns)


def get_best_answer(user_input, similarity_threshold=0.72):
    user_doc = nlp(user_input)

    # 1) First try exact phrase match
    matches = matcher(user_doc)
    if matches:
        match_id, start, end = matches[0]
        matched_text = user_doc[start:end].text.lower()

        for q, doc, ans in faq_docs:
            if q.lower() == matched_text:
                return ans

    # 2) Similarity based matching
    best_score = 0
    best_answer = None

    for question_text, question_doc, answer_text in faq_docs:
        score = user_doc.similarity(question_doc)
        if score > best_score:
            best_score = score
            best_answer = answer_text

    if best_score >= similarity_threshold:
        return best_answer

    # 3) Fallback
    return "Sorry 😅 I don’t know that yet. Try asking differently or add it to my FAQ knowledge base."


def chatbot():
    print("✅ NLP Chatbot is Ready! Type 'exit' to stop.\n")

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Bot: Bye 👋 Have a great day!")
            break

        response = get_best_answer(user_input)
        print("Bot:", response)


if __name__ == "__main__":
    chatbot()
