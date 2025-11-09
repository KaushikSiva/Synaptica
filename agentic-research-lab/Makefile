install:
	pip install -r requirements.txt

dev:
	uvicorn backend.app:app --reload

ui:
	streamlit run frontend/streamlit_app.py

migrate:
	psql $$DATABASE_URL -f backend/models/sql/001_init.sql
