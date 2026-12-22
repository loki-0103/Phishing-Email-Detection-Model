import re
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# 1. Dataset (1 = Phishing, 0 = Safe)
phish = [
 "Your account has been suspended. Verify now at http://192.168.10.5/login",
 "Urgent! Confirm your password at http://secure-bank-update.xyz/verify",
 "Congratulations, you won a prize. Click http://free-gift.top/claim",
 "Your PayPal is limited. Login to restore access http://paypa1-alert.com",
 "Final warning: update your payment details http://billing-check.info",
 "You have a refund waiting. Submit bank details at http://tax-refund.click",
 "Security alert: unusual login. Verify your identity http://10.0.0.8/secure",
 "Your mailbox is full. Click here to upgrade http://mail-upgrade.xyz",
 "Claim your lottery money now, send your account number urgently",
 "Your package is held. Pay the fee at http://parcel-fee.top/pay",
 "Act now or your card will be blocked http://card-verify.info",
 "Dear customer, confirm your OTP and password immediately",
 "Free iPhone for winners, click the link http://win-now.click",
 "Your Netflix payment failed. Update card at http://netflix-bill.xyz",
 "KYC expired. Update today or account will be closed http://kyc-now.top",
]
safe = [
 "Hi team, the meeting is moved to 3 pm tomorrow",
 "Please find the attached report for this week",
 "Happy birthday! Hope you have a great day",
 "Can we have lunch on Friday?",
 "The project documentation is at https://docs.python.org",
 "Your internship review is scheduled for Monday morning",
 "Thanks for your help with the presentation",
 "Class is cancelled today, notes will be shared later",
 "I pushed the code changes, check https://github.com when free",
 "Reminder: submit your timesheet by Friday evening",
 "Mom asked you to call her when you reach home",
 "The library books are due next week",
 "Here are the minutes from our discussion yesterday",
 "Let us practice for the seminar after college",
 "Your order was delivered. Thank you for shopping with us",
]


df = pd.DataFrame({
    "text": phish + safe,
    "label": [1] * len(phish) + [0] * len(safe)
})

print("Dataset:")
print(df)


# 2. URL and keyword features
def extract_features(text):
    text = text.lower()
    urls = re.findall(r"https?://\S+", text)
    words = ["urgent", "verify", "password", "click", "account", "bank", "winner", "free"]

    url_count = len(urls)
    ip_url = 0      # link with numbers instead of a website name
    http_url = 0    # link without https
    for url in urls:
        if re.match(r"https?://\d+\.\d+\.\d+\.\d+", url):
            ip_url = 1
        if url.startswith("http://"):
            http_url = 1

    keyword_count = 0
    for word in words:
        if word in text:
            keyword_count += 1

    return [url_count, ip_url, http_url, keyword_count]


# 3. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
)

# 4. Convert text into numbers and add our features
vectorizer = TfidfVectorizer(stop_words="english")


def combine(texts, text_numbers):
    extra = [extract_features(t) for t in texts]
    return hstack([text_numbers, extra])


train_data = combine(X_train, vectorizer.fit_transform(X_train))
test_data = combine(X_test, vectorizer.transform(X_test))

# 5. Train the model
model = LogisticRegression()
model.fit(train_data, y_train)

# 6. Results
predicted = model.predict(test_data)

print()
print(f"Accuracy: {accuracy_score(y_test, predicted):.2f}")
print("Classification Report:")
print(classification_report(y_test, predicted))
print("Confusion Matrix:")
print(confusion_matrix(y_test, predicted))

# 7. Check the email given by the user
try:
    email = input("\nEnter an email to check: ")
except EOFError:
    email = ""

if email.strip() == "":
    print("\nNo email entered. Type your email and run again.")
else:
    result = model.predict(combine([email], vectorizer.transform([email])))[0]
    if result == 1:
        print("Result: Phishing")
    else:
        print("Result: Safe")
