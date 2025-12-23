import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

model = load_model("lstm_model.h5")
tokenizer = pickle.load(open("tokenizer.pkl", "rb"))

while True:
    msg = input("Enter message (exit to stop): ")
    if msg.lower() == "exit":
        break
    seq = tokenizer.texts_to_sequences([msg])
    pad = pad_sequences(seq, maxlen=100)
    pred = model.predict(pad)[0][0]
    print("SPAM 🚨" if pred > 0.5 else "NOT SPAM ✅")
