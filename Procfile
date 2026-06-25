web: sh -c 'if [ "$APP_ROLE" = "frontend" ]; then npm start; else cd src/neural-network && uvicorn api.app:app --host 0.0.0.0 --port ${PORT:-8001}; fi'
