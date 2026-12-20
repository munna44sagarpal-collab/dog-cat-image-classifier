"""
Optional: convert model.pkl into Keras' native format (model.keras).

Pickled Keras models often break when the TensorFlow/Keras version on the
server differs from the one used for training. The native .keras format is
much more robust. Run this ONCE in the same environment (e.g. Colab) where
the pickle works, then upload model.keras next to app.py. The app prefers
model.keras automatically if it exists.

    python convert_model.py
"""
import pickle

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

model.save("model.keras")
print("Saved model.keras")
