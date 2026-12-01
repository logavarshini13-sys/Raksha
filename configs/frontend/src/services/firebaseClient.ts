// Non-secret client-side Firebase web configuration loader.
// Secret keys (Firebase Admin JSON, GEMINI_API_KEY, server Google Maps key) MUST remain backend-only.

export interface FirebaseWebConfig {
  apiKey: string;
  authDomain: string;
  projectId: string;
  storageBucket: string;
  appId: string;
}

export function getFirebaseWebConfig(): FirebaseWebConfig | null {
  const env = import.meta.env;
  if (!env.VITE_FIREBASE_API_KEY || !env.VITE_FIREBASE_PROJECT_ID) {
    return null;
  }
  return {
    apiKey: String(env.VITE_FIREBASE_API_KEY),
    authDomain: String(env.VITE_FIREBASE_AUTH_DOMAIN ?? ""),
    projectId: String(env.VITE_FIREBASE_PROJECT_ID),
    storageBucket: String(env.VITE_FIREBASE_STORAGE_BUCKET ?? ""),
    appId: String(env.VITE_FIREBASE_APP_ID ?? ""),
  };
}
