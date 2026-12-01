import zipfile
import json

keras_path = "UNET_SINGLE_MODELS/UNET_500_vs_500_Atelectasis/unet_no_finding_vs_atelectasis_500_vs_500.keras"
with zipfile.ZipFile(keras_path, 'r') as z:
    meta = json.loads(z.read("metadata.json"))
    print("Metadata:", meta)

