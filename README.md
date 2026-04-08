# Smart Resume Screening System (Flask)

This project is a Flask backend for resume parsing + ML-based department prediction, now with **session-based role access** and **SQLite persistence**.

## Run

```bash
python app.py
```

- **API base**: `http://127.0.0.1:5000`
- Uploaded resumes are stored under `uploads/resumes/`
- SQLite DB file: `app.db` (in the project folder by default)

## Default admin (auto-seeded)

If the DB is empty on first run, one ADMIN user is created:

- **Email**: `admin@iilm.local`
- **Password**: `admin@IILM2025`

You can override via env vars:

- `DEFAULT_ADMIN_EMAIL`
- `DEFAULT_ADMIN_PASSWORD`

## Example flow (login → predict → list → download)

```bash
# Login (sets session cookie)
curl -i -c cookies.txt -H "Content-Type: application/json" \
  -d "{\"email\":\"admin@iilm.local\",\"password\":\"admin@IILM2025\"}" \
  http://127.0.0.1:5000/auth/login

# Single predict (PDF/DOCX only) - keeps existing upload field name "resume"
curl -i -b cookies.txt -F "resume=@sample.pdf" http://127.0.0.1:5000/predict

# Bulk predict (PDF/DOCX/ZIP containing PDF/DOCX) - keeps existing field name "resumes"
curl -i -b cookies.txt -F "resumes=@bulk.zip" http://127.0.0.1:5000/predict/bulk

# List resumes (DB-backed)
curl -s -b cookies.txt "http://127.0.0.1:5000/resumes?page=1&page_size=25"

# Download a resume by id
curl -i -b cookies.txt -L "http://127.0.0.1:5000/resumes/<ID>/download" -o downloaded_resume.pdf
```

## Endpoints (grouped by role)

### Auth (all roles)
- `POST /auth/signup`
- `POST /auth/login`
- `POST /auth/logout`
- `GET /auth/me`

### HR
- `POST /predict`
- `POST /predict/bulk`
- `GET /resumes`
- `GET /resumes/<id>/download`
- `DELETE /resumes/<id>`
- **Exports**: `GET /resumes/export/csv|excel|json`
- **Keyword view/update**: `GET /keywords`, `POST /keywords/<department>`

### HOD
- `POST /predict`
- `POST /predict/bulk`
- `GET /resumes` (server forces department scope to the HOD’s department)
- `GET /resumes/<id>/download` (only for own department)
- **Exports**: `GET /resumes/export/csv|excel|json` (scoped to own department)
- **Keyword view**: `GET /keywords` (scoped to own department)

### ADMIN
- Everything HR can do
- **User management**:
  - `GET /users?role=HR|HOD|ADMIN`
  - `POST /users`
  - `DELETE /users/<id>` (cannot delete currently logged-in admin)

### Legacy admin routes (kept working)
- `POST /admin/login` (supports legacy username/password and also ADMIN email/password)
- `POST /admin/logout`
- `GET /admin/status`
- `GET /admin/shortlisted`
- `GET /admin/shortlisted/export/csv|excel|json`
- `GET/POST/DELETE /admin/keywords...` (now HR/ADMIN role-based)

