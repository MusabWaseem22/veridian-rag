run-backend:
	cd backend && uvicorn app.main:app --reload --port 8000

run-frontend:
	cd frontend && streamlit run app.py

test:
	pytest -q
