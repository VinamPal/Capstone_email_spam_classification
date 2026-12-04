import sys
import io
import re
import string
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Configure UTF-8 encoding for standard output on Windows
if sys.platform == "win32":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Ensure NLTK resources
nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))
stemmer = PorterStemmer()

def preprocess_email(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", "", text, flags=re.MULTILINE)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    
    tokens = text.split()
    stemmed_tokens = [stemmer.stem(token) for token in tokens if token not in stop_words and len(token) > 2]
    return " ".join(stemmed_tokens)

def classify_email(email_text, model_path="spam_classifier_pipeline.pkl"):
    try:
        pipeline = joblib.load(model_path)
    except FileNotFoundError:
        print(f"Error: Model pipeline file '{model_path}' not found. Run notebook execution first.")
        sys.exit(1)
        
    cleaned = preprocess_email(email_text)
    prediction = pipeline.predict([cleaned])[0]
    probabilities = pipeline.predict_proba([cleaned])[0]
    
    label = "SPAM [ALERT]" if prediction == 1 else "HAM (Legitimate) [SAFE]"
    confidence = probabilities[prediction] * 100
    
    return label, confidence, probabilities

def main():
    print("=" * 60)
    print("      SUPERVISED MACHINE LEARNING EMAIL SPAM PREDICTOR     ")
    print("=" * 60)
    
    if len(sys.argv) > 1:
        email_text = " ".join(sys.argv[1:])
    else:
        demo_emails = [
            "URGENT: Your account password has expired! Click http://secure-login.com to reset immediately.",
            "Hi Sarah, can you review the Q4 project timeline spreadsheet when you have a moment?",
            "CONGRATULATIONS! You won $10,000 in cash. Reply with your bank account details now to claim!",
            "Hey John, meeting is confirmed for 2 PM today in Conference Room B."
        ]
        print("\n--- Running Demo Classification ---")
        for demo in demo_emails:
            label, conf, proba = classify_email(demo)
            print(f"\nEmail text: '{demo}'")
            print(f"Prediction: {label} (Confidence: {conf:.2f}%)")
            print(f"Probabilities -> Ham: {proba[0]*100:.1f}%, Spam: {proba[1]*100:.1f}%")
        return
        
    label, conf, proba = classify_email(email_text)
    print("\n--- Prediction Result ---")
    print(f"Input text: '{email_text}'")
    print(f"Result:     {label}")
    print(f"Confidence: {conf:.2f}%")
    print(f"Breakdown:  Ham Probability = {proba[0]*100:.1f}% | Spam Probability = {proba[1]*100:.1f}%")

if __name__ == "__main__":
    main()
