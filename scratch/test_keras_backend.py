import os
os.environ["KERAS_BACKEND"] = "torch"
import keras
print("Keras version:", keras.__version__, "Backend:", keras.backend.backend(), flush=True)

keras_path = "UNET_SINGLE_MODELS/UNET_500_vs_500_Atelectasis/unet_no_finding_vs_atelectasis_500_vs_500.keras"
try:
    model = keras.models.load_model(keras_path, compile=False)
    print("Loaded model successfully with torch backend!", model, flush=True)
    import numpy as np
    x = np.random.randn(1, 224, 224, 3).astype(np.float32)
    out = model(x)
    print("Output shape:", out.shape, "Output:", out, flush=True)
except Exception as e:
    print("Load model error:", type(e), e, flush=True)

