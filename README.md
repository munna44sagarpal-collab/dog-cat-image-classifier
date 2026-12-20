# Cat vs Dog Classifier – Streamlit App

## Folder layout
```
cat_dog_app/
├── app.py               # Streamlit app
├── model.pkl            # <-- YOU add this (the file you exported)
├── requirements.txt     # dependencies
├── convert_model.py     # optional: model.pkl -> model.keras
├── .streamlit/config.toml
└── .gitignore
```

## 1. Add your model
Copy `model.pkl` into this folder, next to `app.py`.

## 2. Match TensorFlow versions (important)
In your notebook run:
```python
import tensorflow as tf, keras
print(tf.__version__, keras.__version__)
```
Put that TensorFlow version in `requirements.txt`. A pickled Keras model
usually fails to load if versions differ.

More robust option: run `python convert_model.py` once (where the pickle
loads fine) to create `model.keras`, and upload that too. The app uses
`model.keras` if present, otherwise `model.pkl`.

## 3. Run locally
```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## 4. Deploy on Streamlit Community Cloud (free)
1. Push this folder to a GitHub repo (include model.pkl; GitHub allows files up to 100 MB,
   use Git LFS above that).
2. Go to https://share.streamlit.io, click **New app**, pick the repo, set main file to `app.py`.
3. Under **Advanced settings**, choose Python 3.11 or 3.12 (it must be supported by your TensorFlow version).
4. Deploy.

## Notes
- Class mapping follows the notebook: output < 0.5 = Cat, >= 0.5 = Dog.
- Preprocessing matches training: RGB, 256x256, pixels / 255.
