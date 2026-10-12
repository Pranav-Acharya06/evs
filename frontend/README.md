# Frontend Modules

This folder contains role-specific frontends built as separate user-entry surfaces for the EVS waste intelligence solution.

## Included

- web: general overview dashboard
- ngo-dashboard: volunteer and NGO task-focused dashboard
- swmbs-dashboard: municipal operations and dispatch dashboard

## Run each app

From the project root:

- streamlit run frontend/web/app.py
- streamlit run frontend/ngo-dashboard/app.py
- streamlit run frontend/swmbs-dashboard/app.py

These are templates that are ready for integration with the API and the analytics service once the backend is fully split out.
