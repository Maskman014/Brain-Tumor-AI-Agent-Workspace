# Brain Tumor Detection — Web App

Flask + PyTorch (ResNet-18) web app for MRI screening: accounts, dashboard, results with Grad-CAM heatmaps, searchable history, CSV export, printable reports, Learn and About pages.

## Run
1. Get the model files: [ADD LINK TO MODEL FILES] or train your own in Colab (`Brain_Tumor_Detection_Agent` notebook, not included). Put these in the `model/` folder:
   - `brain_tumor_resnet_90.pth`
   - `classes.json`
   - `metrics.json` (the About page reads its numbers from this file)
2. `pip install -r requirements.txt`
3. `python app.py` → open http://127.0.0.1:5000 and sign up.

## Customise
- Site name: `APP_NAME` / `APP_TAG` at the top of `app.py`.
- Data is stored in `neuroscan.db` and `uploads/`. Delete both to reset.
- Deploy: set `SECRET_KEY`; on Linux use `gunicorn app:app --workers 1 --threads 4`.

## Notes
- Metrics on the About page come from the validation set, not a separate test set, so they may be slightly optimistic.

Educational project — not a medical device.
