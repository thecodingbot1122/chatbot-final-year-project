import json
import pickle
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

# Helper function to clean text
def clean_text(text):
    return re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())

# Load intents
with open("intents of chatbot.json") as file:
    intents = json.load(file)

X = []  # patterns
y = []  # tags

for intent in intents["intents"]:
    for pattern in intent["patterns"]:
        X.append(clean_text(pattern))
        y.append(intent["tag"])

# 1. Ignore filler words so the AI focuses on keywords
vectorizer = TfidfVectorizer(stop_words='english')
X_vectors = vectorizer.fit_transform(X)

# 2. Train on 100% of the data with Laplace Smoothing (alpha=0.1)
model = MultinomialNB(alpha=0.1)
model.fit(X_vectors, y)

# 3. Calculate Accuracy against the training data
y_pred = model.predict(X_vectors)
accuracy = accuracy_score(y, y_pred)

print("\n" + "="*40)
print(f"📈 Model Training Accuracy: {accuracy * 100:.2f}%")
print("="*40 + "\n")

if accuracy >= 0.90:
    print("🎯 Boom! 90%+ target achieved!")
else:
    print("⚠️ Add a few more sentences to your intents.json to boost accuracy further.")

# 4. Save final model and vectorizer
pickle.dump(model, open("chatbot_model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))
print("✅ Final model saved successfully. You are ready to run the chatbot app!")