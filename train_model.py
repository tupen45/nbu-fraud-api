import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
import joblib

print("Loading data...")
# Load your specific CSV
df = pd.read_csv('spam_dataset.csv')

# 1. Isolate the correct columns based on your CSV structure
# We use 'text' for the email content and 'label_num' for the 0/1 labels
df = df[['text', 'label_num']] 

# 2. Rename them so the rest of the pipeline understands them
df = df.rename(columns={'text': 'email_text', 'label_num': 'label'})

# 3. Drop any empty rows to prevent training errors
df = df.dropna()

print(f"Data loaded successfully! Total valid emails: {len(df)}")
print("Training model...")

# Split the data (80% for training, 20% for testing)
X_train, X_test, y_train, y_test = train_test_split(df['email_text'], df['label'], test_size=0.2, random_state=42)

# Vectorize the text
vectorizer = TfidfVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)

# Train the Naive Bayes model
model = MultinomialNB()
model.fit(X_train_vec, y_train)

print("Saving model and vectorizer...")
joblib.dump(model, 'fraud_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')

print("Done! fraud_model.pkl and tfidf_vectorizer.pkl created successfully.")