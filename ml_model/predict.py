import pickle

# Load vectorizer & model
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))
model = pickle.load(open("model.pkl", "rb"))

print("📩 Spam Detection (ML Model)")
print("Type 'exit' to stop\n")

while True:
    msg = input("Enter message: ")
    if msg.lower() == "exit":
        break

    msg_vec = vectorizer.transform([msg])
    prediction = model.predict(msg_vec)[0]

    if prediction == 1:
        print("🚨 SPAM MESSAGE\n")
    else:
        print("✅ NOT SPAM\n")
