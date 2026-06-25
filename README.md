# AccessNav Deployment (Heroku)

This project now includes Heroku configuration for the ML backend (FastAPI + PyTorch). The backend is required for full route analysis.

## Files Added For Heroku

- `Procfile`: starts FastAPI with Uvicorn from the neural-network folder.
- `.python-version`: sets Python major runtime for Heroku.
- `requirements.txt` (repo root): points Heroku to API dependencies.
- `.slugignore`: excludes large training/data folders from slug upload.

## 1. Create Heroku App (Backend)

```bash
heroku login
heroku create accessnav-ml-api
heroku buildpacks:clear -a accessnav-ml-api
heroku buildpacks:add heroku/python -a accessnav-ml-api
```

## 2. Set Required Config Vars

At minimum, set your Google Street View key and CORS origin.

```bash
heroku config:set GSV_API_KEY=YOUR_KEY -a accessnav-ml-api
heroku config:set ALLOWED_ORIGIN=https://your-frontend-domain.com -a accessnav-ml-api
```

### Model Checkpoint (recommended on Heroku)

Do not rely on local `experiments/.../best.pt` paths for Heroku. Instead, host a model file and set `MODEL_URL`.

```bash
heroku config:set MODEL_URL=https://your-hosted-model-url/best.pt -a accessnav-ml-api
```

Optional explicit target path (otherwise it downloads to `/tmp/<filename>`):

```bash
heroku config:set MODEL_PATH=/tmp/accessnav-model.pt -a accessnav-ml-api
```

## 3. Deploy

```bash
git add Procfile .python-version requirements.txt .slugignore src/neural-network/api/app.py src/neural-network/api/requirements.txt README.md
git commit -m "Add Heroku ML backend deployment setup"
git push heroku main
```

## 4. Verify Backend

```bash
heroku open -a accessnav-ml-api
heroku logs --tail -a accessnav-ml-api
```

The `/` endpoint should report `"status": "running"` and ideally `"model_loaded": true`.

## 5. Frontend Integration

In your frontend deployment, set:

```bash
VITE_ML_API_URL=https://accessnav-ml-api.herokuapp.com/api
```

The frontend calls `${VITE_ML_API_URL}/route`, `${VITE_ML_API_URL}/analyze`, etc.
