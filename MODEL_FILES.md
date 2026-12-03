# Preparing local AI model files

The app does not download models and does not upload photos or videos. You must import the three model files yourself.

## Files required

1. **Face-swap generator:** [reswapper-1019500.onnx](https://huggingface.co/somanchiu/reswapper/resolve/main/reswapper-1019500.onnx)
2. **ArcFace identity model checkpoint:** [arcface_w600k_r50.pth](https://huggingface.co/somanchiu/reswapper/resolve/main/arcface_w600k_r50.pth)
3. **Matching identity matrix:** [emap.npy](https://raw.githubusercontent.com/somanchiu/ReSwapper/main/emap.npy)

The app imports the generator ONNX directly. It accepts the original NumPy `emap.npy` and converts it into the raw little-endian float32 format used internally. The matrix must be exactly 512 x 512, float32, and row-major.

## Convert ArcFace to ONNX

The Android app cannot load a PyTorch `.pth` checkpoint directly. Convert it on a computer using the official ReSwapper source:

1. Download or clone the [official ReSwapper repository](https://github.com/somanchiu/ReSwapper) so its `iresnet.py` file is available.
2. Install Python packages in a terminal:
   ```bash
   py -m pip install torch onnx
   ```
3. Run the converter from this app repository:
   ```bash
   py tools/export_arcface_onnx.py arcface_w600k_r50.pth arcface.onnx --source-root "C:/path/to/ReSwapper"
   ```
4. The resulting `arcface.onnx` is the file to import into the app.

The converter uses safe `weights_only=True` checkpoint loading and requires an exact model-weight match. If strict loading fails, stop; do not force-load mismatched weights.

## Important compatibility and licence notes

- These three files must come from the matching ReSwapper model release. Do not substitute an arbitrary ArcFace model or EMAP matrix.
- The public Hugging Face model repository is labelled **AGPL-3.0**. Review the repository and model-file terms before redistributing or bundling the weights. This project does not include or redistribute the model weights.
- A successful import is not proof that the model produces correct swaps. Final compatibility and output quality still need to be tested on an Android device.
- Use only photos and videos you have permission to edit. Keep generated content clearly disclosed where appropriate.
