import os
import sys

print("Python:", sys.executable, flush=True)

try:
    import tensorflow as tf
    print("TF version:", tf.__version__, flush=True)
    import keras
    print("Keras version:", keras.__version__, flush=True)
    
    model_path = os.path.join("UNET_SINGLE_MODELS", "UNET_500_vs_500_Atelectasis", "unet_no_finding_vs_atelectasis_500_vs_500.keras")
    print(f"Testing model load: {model_path} (exists: {os.path.exists(model_path)})", flush=True)
    model = keras.models.load_model(model_path, compile=False)
    print("Loaded model successfully:", model, flush=True)
    
    # Test predict
    import numpy as np
    dummy = np.random.randn(1, 224, 224, 3).astype(np.float32)
    out = model.predict(dummy, verbose=0)
    print("Predict output:", out.shape, out, flush=True)
except Exception as e:
    print("Keras test exception:", type(e), e, flush=True)

