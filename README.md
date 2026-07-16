# AccessNav

AccessNav is an accessibility-first route planning app that combines a React frontend, OpenStreetMap-based routing, and a PyTorch/FastAPI analysis backend. It is designed to help users choose routes with accessibility preferences such as avoiding stairs, preferring ramps, and checking route quality before they travel.

## Highlights

- Accessible route planning with start/destination search and map picking
- Keyboard-friendly UI with skip links, focus states, and screen-reader labels
- Accessibility preferences for mobility, vision, hearing, cognitive, and transport needs
- OpenStreetMap / Overpass route graph construction with OSRM fallback when needed
- ML-backed route analysis with a custom PyTorch segmentation pipeline
- Firebase authentication and user preference persistence

## Tech Stack

- Frontend: React 18, Vite, React Router, Leaflet, Firebase
- Routing: OpenStreetMap, Overpass API, OSRM fallback
- Backend: FastAPI, Python
- ML: PyTorch, custom YOLO-style backbone/neck/head/prototype mask pipeline

## How It Works

1. The frontend collects the user start point, destination, and accessibility preferences.
2. The route service builds an OSM walking graph from Overpass data.
3. The FastAPI backend computes the route and accessibility score.
4. If the ML route pipeline is unavailable, the app falls back to OSRM.
5. The segmentation backend can also score route segments using Street View imagery.

## Repository Layout

```text
src/
├── components/           # React UI, pages, map, navigation
├── services/             # Firebase, routing, and API clients
├── styles/               # Global and accessibility styles
└── neural-network/       # PyTorch model, FastAPI backend, training and experiments
```

## Local Development

### Frontend

```bash
npm install
npm run dev
```

The Vite dev server runs on port `3000`.

### Backend / ML Service

```bash
cd src/neural-network
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn api.app:app --reload --host 0.0.0.0 --port 8001
```

## Environment Variables

### Frontend

```bash
VITE_ML_API_URL=https://your-ml-api.example.com/api
VITE_FIREBASE_API_KEY=...
VITE_FIREBASE_AUTH_DOMAIN=...
VITE_FIREBASE_PROJECT_ID=...
VITE_FIREBASE_STORAGE_BUCKET=...
VITE_FIREBASE_MESSAGING_SENDER_ID=...
VITE_FIREBASE_APP_ID=...
VITE_FIREBASE_MEASUREMENT_ID=...
```

### Backend

```bash
GSV_API_KEY=...
ALLOWED_ORIGIN=https://your-frontend-domain.example.com
MODEL_URL=https://your-hosted-model.example.com/best.pt
```

## Deployment Notes

- Frontend is served as a static Vite build.
- Backend is deployed separately as a FastAPI app.
- Large training folders and model artifacts should stay out of the slug or git history.

## Why This Project Matters

AccessNav focuses on practical accessibility rather than surface-level styling. The aim is to make route planning more inclusive by combining map data, user preferences, and machine learning into a single workflow that is usable with keyboard navigation and screen readers.
