# Firebase & Google Cloud Configuration Guide (DISASTER-X)

## 1. Security Rules
- **NEVER** commit `.env`, `*-service-account*.json`, or `GOOGLE_MAPS_API_KEY` / `GEMINI_API_KEY` to Git.
- Only public client web configuration (`VITE_FIREBASE_*` and HTTP-referrer-restricted `VITE_GOOGLE_MAPS_API_KEY`) belongs in `frontend/.env.local`.
- All privileged operations (Firestore admin writes, Firebase ID token verification, GEE processing, Gemini API calls, Firebase Storage signed URLs) run strictly in the FastAPI backend.

## 2. Firebase Console Setup
1. Create or select a Firebase project in the [Firebase Console](https://console.firebase.google.com/).
2. Enable **Authentication** -> Sign-in method -> **Email/Password**.
3. Enable **Cloud Firestore** -> choose region `asia-south1` (Mumbai) -> start in production mode.
4. Enable **Storage** -> copy the bucket name (e.g. `your-project.firebasestorage.app` or `your-project.appspot.com`).
5. Go to **Project Settings -> Service Accounts -> Generate new private key**, save outside Git (e.g. `secrets/firebase-admin.json`), and set in `.env`:
   ```env
   FIREBASE_ENABLED=true
   FIREBASE_PROJECT_ID=your-project-id
   FIREBASE_CREDENTIALS_PATH=secrets/firebase-admin.json
   FIREBASE_STORAGE_BUCKET=your-project.firebasestorage.app
   ```

## 3. Google Cloud & AI Setup
1. **Gemini API:** Create a key in Google AI Studio and set `GEMINI_API_KEY=...` (or configure Vertex AI `VERTEX_AI_PROJECT_ID` + ADC).
2. **Google Earth Engine:** Register your GCP project for Earth Engine, enable `earthengine.googleapis.com`, and set `GEE_PROJECT_ID=...` (plus `GEE_SERVICE_ACCOUNT_EMAIL` & `GEE_PRIVATE_KEY_PATH` for server-side headless auth).
3. **Google Maps Platform:** Enable *Maps JavaScript API*, *Geocoding API*, and *Routes API* in Google Cloud Console. Set server-restricted `GOOGLE_MAPS_API_KEY=...` in backend `.env`, and referrer-restricted `VITE_GOOGLE_MAPS_API_KEY=...` in `frontend/.env.local`.

## 4. SQLite vs. Firestore Source-of-Truth
- **SQLite (`disaster_x_dev.db`):** Authoritative local operational store (`users`, `study_regions`, `uav_missions`, `gnss_records`, `detections`, `georef_evaluations`, `recommendations`, `audit_logs`).
- **Cloud Firestore:** Cloud sync for user profiles/roles (`users/{uid}`), dataset discovery & acquisition history (`datasets/{id}`, `acquisition_history/{id}`), and cross-device assessment summaries (`disaster_assessments/{id}`).
- **Firebase Cloud Storage:** Structured folders:
  - `uploads/disaster_images/{event_id}/`
  - `satellite/chennai/{scene_id}/`
  - `reports/{event_id}/`
