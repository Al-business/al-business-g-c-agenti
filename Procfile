web: gunicorn server_router:app --bind 0.0.0.0:$PORT --worker-class gthread --workers 1 --threads 4 --timeout 120 --max-requests 100 --max-requests-jitter 20
