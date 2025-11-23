Compatibility notes and runtime patches
=====================================

Summary
-------
During execution and debugging on Windows with Python 3.11 and modern TensorFlow/Keras, I applied a small set of compatibility patches so the repository's sample scripts can run without downgrading to the original (older) requirements.

Files changed (repo)
- `mrcnn/model.py`:
  - Added a robust Keras import fallback (try standalone `keras`, fall back to `tensorflow.keras`).
  - Made `load_weights()` tolerant of Keras/TF-Keras differences by trying `self.keras_model.load_weights(...)` first and falling back to legacy HDF5 helpers if necessary.
  - Added small TF2 compatibility shims (`tf.log = tf.math.log` and `tf.to_float = tf.cast`) and replaced some static `.shape` usages with `tf.shape(...)` for dynamic graph compatibility.
  - Minor TF2-related fixes to help the code run under TF 2.x + Keras 3.x.

Files added (repo)
- `samples/run_inference_test.py`: quick script that builds the Mask R-CNN in inference mode and prints `keras_model.summary()`.
- `samples/run_example_inference.py`: script that attempts to run detection on `images/sample.jpg` using `samples/mask_rcnn_coco.h5` and save `samples/detection_result.png` (work-in-progress; may hit TF compatibility edges depending on your environment).

Site-package edits (venv)
- `imgaug` (inside venv): patched in-place in `\.venv-py311\Lib\site-packages\imgaug` to avoid using `np.sctypes`, which was removed in NumPy 2.x. This is a change in the virtual environment only.

Why these changes
- The original repo targets older TF/Keras versions. Using modern TF 2.x and Keras 3 with Python 3.11 required small shims so imports and weight-loading function correctly without fully pinning to legacy versions.

How to revert
- If you want to revert repository changes:
  - Use Git if you have it: `git checkout -- mrcnn/model.py samples/run_example_inference.py samples/run_inference_test.py COMPATIBILITY_NOTES.md`
  - Or restore the original file contents from upstream.
- To revert the `imgaug` change, easiest is to recreate the venv:
  - Remove the venv folder `.venv-py311` (or back it up):
    ```powershell
    Remove-Item -Recurse -Force .\.venv-py311
    ```
  - Recreate the venv and reinstall `requirements.txt` with the desired (possibly older) Python interpreter.

Notes & known issues
- `samples/jupyter.py` in this workspace appears to be a fragment / snippet and does not instantiate or load a `MaskRCNN` `model` object. Running it as-is will raise `NameError: model is not defined` (I ran it and observed this). I can either patch that file to be runnable or run the separate example scripts I added.
- `samples/run_example_inference.py` is a convenience script but may still hit TF2 compatibility errors in certain code paths (e.g., set operations or legacy TF APIs). If you prefer a pristine, upstream-compatible environment, create a Python 3.8 venv and install the older package versions that the original `requirements.txt` implies.

Run commands (PowerShell)
- Activate and run the quick inference test (build-only):
  ```powershell
  Set-Location -LiteralPath 'C:\Users\samar\Desktop\IMAGE\Mask_RCNN'
  .\.venv-py311\Scripts\Activate.ps1
  python .\samples\run_inference_test.py
  ```
- Run example inference (may be WIP):
  ```powershell
  Set-Location -LiteralPath 'C:\Users\samar\Desktop\IMAGE\Mask_RCNN\samples'
  & 'C:\Users\samar\Desktop\IMAGE\Mask_RCNN\.venv-py311\Scripts\python.exe' 'run_example_inference.py'
  ```

Recommendation
--------------
- For long-term reproducibility, either:
  1) Use a Python 3.8 venv and install older TF/Keras matching the original project (recommended if you want 1:1 with upstream), or
  2) Keep the compatibility shims in the repo and pin modern packages, but note that these patches diverge from upstream and may require maintenance.

If you want, I can (A) commit these changes to a branch, (B) revert all changes and set up a Python 3.8 venv, or (C) continue iterating to finish `run_example_inference.py` so it runs end-to-end in the current venv. Tell me which next.
