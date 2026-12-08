# Frontend Modules

This folder contains role-specific frontends built as separate user-entry surfaces for the EVS waste intelligence solution.

Run the role surfaces independently:

- `streamlit run frontend/citizen-dashboard/app.py --server.port 8505`
- `streamlit run frontend/swmbs-dashboard/app.py --server.port 8503`
- `streamlit run frontend/ngo-dashboard/app.py --server.port 8504`

For phone camera/GPS access on the same Wi-Fi, generate a local certificate
for the laptop's current LAN IP and run the API over HTTPS on port `8000`:

```powershell
python scripts/create_local_https_cert.py <current-laptop-LAN-IP>
python -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000 --ssl-keyfile .local_certs/key.pem --ssl-certfile .local_certs/cert.pem
```

Open `https://<current-laptop-LAN-IP>:8000/mobile` on the phone, accept the
local certificate warning, and then allow camera/location permissions. The
unified portal detects the current laptop LAN IP automatically; `EVS_MOBILE_URL`
can override it when a hotspot or VPN requires a specific address.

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
