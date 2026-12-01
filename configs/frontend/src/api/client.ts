export interface ZoneInfo {
  zone_no: number;
  name: string;
}

export interface StudyRegion {
  code: string;
  name: string;
  country: string;
  state: string;
  city: string;
  crs_storage_epsg: number;
  crs_metric_epsg: number;
  center_lat: number;
  center_lon: number;
  boundary_status: string;
  expected_zones: number;
  expected_wards: number;
  official_zones: ZoneInfo[];
  priority_hazards: string[];
}

export interface DependencyStatus {
  name: string;
  configured: boolean;
  status: string;
  detail: string;
}

export interface DependenciesHealth {
  database: DependencyStatus;
  gemini_llm: DependencyStatus;
  google_earth_engine: DependencyStatus;
  isro_bhuvan: DependencyStatus;
  isro_ndem: DependencyStatus;
  compute_profile: DependencyStatus;
}

export interface HealthResponse {
  status: "ok" | "degraded";
  app_name: string;
  environment: string;
  active_region_code: string;
  timestamp: string;
}

const API_BASE = "/api/v1";

async function fetchJson<T>(path: string): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`);
  if (!response.ok) {
    throw new Error(`API ${path} failed with HTTP ${response.status}`);
  }
  return (await response.json()) as T;
}

export const apiClient = {
  getHealth: () => fetchJson<HealthResponse>("/health"),
  getDependencies: () => fetchJson<DependenciesHealth>("/health/dependencies"),
  getActiveRegion: () => fetchJson<StudyRegion>("/regions/active"),
};
