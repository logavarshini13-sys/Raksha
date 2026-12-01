import { useEffect, useState } from "react";
import {
  Activity,
  Bot,
  Compass,
  Database,
  FileText,
  FolderSearch,
  Layers,
  MapPin,
  Navigation,
  Route,
  Satellite,
  Settings,
  ShieldAlert,
  Video,
} from "lucide-react";
import {
  apiClient,
  DependenciesHealth,
  HealthResponse,
  StudyRegion,
} from "./api/client";

type ModuleId =
  | "command_centre"
  | "data_acquisition"
  | "satellite"
  | "uav_navic"
  | "object_detection"
  | "damage_assessment"
  | "geospatial"
  | "agents"
  | "risk"
  | "resource_planning"
  | "reports"
  | "evaluation"
  | "datasets"
  | "settings";

interface NavItem {
  id: ModuleId;
  label: string;
  phase: string;
  icon: typeof Activity;
}

const NAV_ITEMS: NavItem[] = [
  { id: "command_centre", label: "Chennai Command Centre", phase: "Phase 1+8", icon: MapPin },
  { id: "data_acquisition", label: "Data Acquisition", phase: "Phase 2", icon: FolderSearch },
  { id: "satellite", label: "Satellite Intelligence", phase: "Phase 3", icon: Satellite },
  { id: "uav_navic", label: "UAV & NavIC GNSS", phase: "Phase 3", icon: Video },
  { id: "object_detection", label: "Object Detection", phase: "Phase 4", icon: Layers },
  { id: "damage_assessment", label: "Damage Assessment", phase: "Phase 4", icon: ShieldAlert },
  { id: "geospatial", label: "Geospatial & Georef Eval", phase: "Phase 5", icon: Compass },
  { id: "agents", label: "Agent Orchestration", phase: "Phase 6-7", icon: Bot },
  { id: "risk", label: "Risk Prioritisation", phase: "Phase 7", icon: Activity },
  { id: "resource_planning", label: "Resource Planning", phase: "Phase 7", icon: Route },
  { id: "reports", label: "Generative AI Reports", phase: "Phase 6-7", icon: FileText },
  { id: "evaluation", label: "System Evaluation", phase: "Phase 9", icon: Navigation },
  { id: "datasets", label: "Dataset Management", phase: "Phase 2", icon: Database },
  { id: "settings", label: "Settings & Health", phase: "Phase 1", icon: Settings },
];

export function App() {
  const [activeModule, setActiveModule] = useState<ModuleId>("command_centre");
  const [selectedZone, setSelectedZone] = useState<string>("ALL_GCC");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [deps, setDeps] = useState<DependenciesHealth | null>(null);
  const [region, setRegion] = useState<StudyRegion | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [refreshTick, setRefreshTick] = useState(0);

  useEffect(() => {
    let active = true;
    Promise.all([
      apiClient.getHealth(),
      apiClient.getDependencies(),
      apiClient.getActiveRegion(),
    ])
      .then(([h, d, r]) => {
        if (!active) return;
        setHealth(h);
        setDeps(d);
        setRegion(r);
        setApiError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setApiError(err instanceof Error ? err.message : "Backend API unavailable");
      });
    return () => {
      active = false;
    };
  }, [refreshTick]);

  const currentNav = NAV_ITEMS.find((n) => n.id === activeModule) ?? NAV_ITEMS[0];

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:absolute focus:top-2 focus:left-2 focus:z-50 focus:bg-accent-500 focus:text-white focus:px-4 focus:py-2 focus:rounded"
      >
        Skip to main content
      </a>

      <aside
        aria-label="DISASTER-X Modules"
        className="w-72 bg-navy-900 text-white flex flex-col border-r border-navy-800 shrink-0"
      >
        <div className="p-5 border-b border-navy-800">
          <div className="flex items-center gap-2">
            <span className="inline-block h-3 w-3 rounded-full bg-accent-500" aria-hidden="true" />
            <h1 className="text-lg font-bold tracking-wide">DISASTER-X</h1>
          </div>
          <p className="text-xs text-slate-300 mt-1">
            Chennai Disaster Intelligence &amp; NavIC Framework
          </p>
        </div>

        <nav className="flex-1 overflow-y-auto p-3 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isSelected = item.id === activeModule;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={isSelected ? "page" : undefined}
                onClick={() => setActiveModule(item.id)}
                className={`w-full flex items-center justify-between px-3 py-2.5 rounded-md text-left text-sm transition-colors ${
                  isSelected
                    ? "bg-accent-500 text-white font-semibold"
                    : "text-slate-200 hover:bg-navy-800"
                }`}
              >
                <span className="flex items-center gap-2.5">
                  <Icon className="h-4 w-4 shrink-0" aria-hidden="true" />
                  <span>{item.label}</span>
                </span>
                <span className="text-[10px] uppercase tracking-wider px-1.5 py-0.5 rounded bg-navy-950/60 text-slate-200">
                  {item.phase}
                </span>
              </button>
            );
          })}
        </nav>
      </aside>

      <div className="flex-1 flex flex-col min-w-0">
        <header className="bg-white border-b border-slate-200 px-6 py-4 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-xl font-bold text-navy-900">{currentNav.label}</h2>
            <p className="text-xs text-slate-600">
              Study Area:{" "}
              <span className="font-semibold text-navy-800">
                {region ? `${region.name} (${region.city}, ${region.state})` : "Loading..."}
              </span>{" "}
              | Target NavIC Georef Error: &le; 10 m
            </p>
          </div>

          <div className="flex items-center gap-3">
            <label htmlFor="zone-selector" className="text-xs font-medium text-slate-700">
              Chennai Zone Filter:
            </label>
            <select
              id="zone-selector"
              value={selectedZone}
              onChange={(e) => setSelectedZone(e.target.value)}
              className="rounded-md border border-slate-300 bg-white px-3 py-1.5 text-sm text-slate-900"
            >
              <option value="ALL_GCC">All 15 GCC Zones</option>
              {region?.official_zones.map((z) => (
                <option key={z.zone_no} value={String(z.zone_no)}>
                  Zone {z.zone_no}: {z.name}
                </option>
              ))}
            </select>

            <button
              type="button"
              onClick={() => setRefreshTick((t) => t + 1)}
              className="px-3 py-1.5 rounded-md bg-navy-900 text-white text-sm font-medium hover:bg-navy-800"
            >
              Refresh Telemetry
            </button>
          </div>
        </header>

        <main id="main-content" className="flex-1 p-6 space-y-6">
          {apiError && (
            <div
              role="alert"
              className="rounded-md border border-accent-600 bg-orange-50 p-4 text-sm text-slate-900"
            >
              <strong className="font-semibold">Backend Connection Status:</strong> {apiError}. Start
              FastAPI on port 8080 to inspect live telemetry.
            </div>
          )}

          {activeModule === "command_centre" && (
            <section aria-labelledby="cc-heading" className="space-y-6">
              <h3 id="cc-heading" className="text-base font-semibold text-navy-900">
                Live Chennai Study Boundary &amp; System Telemetry (No Fabricated Metrics)
              </h3>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div className="bg-white rounded-lg border border-slate-200 p-4">
                  <p className="text-xs uppercase tracking-wide text-slate-500">API Status</p>
                  <p className="text-lg font-bold text-navy-900 mt-1">
                    {health ? `${health.status.toUpperCase()} (${health.environment})` : "Unavailable"}
                  </p>
                  <p className="text-xs text-slate-600 mt-1">
                    Active Region: {health?.active_region_code ?? "—"}
                  </p>
                </div>
                <div className="bg-white rounded-lg border border-slate-200 p-4">
                  <p className="text-xs uppercase tracking-wide text-slate-500">Chennai Coordinates</p>
                  <p className="text-lg font-bold text-navy-900 mt-1">
                    {region
                      ? `${region.center_lat.toFixed(4)}° N, ${region.center_lon.toFixed(4)}° E`
                      : "—"}
                  </p>
                  <p className="text-xs text-slate-600 mt-1">
                    Boundary Status: {region?.boundary_status ?? "—"}
                  </p>
                </div>
                <div className="bg-white rounded-lg border border-slate-200 p-4">
                  <p className="text-xs uppercase tracking-wide text-slate-500">Selected Scope</p>
                  <p className="text-lg font-bold text-navy-900 mt-1">
                    {selectedZone === "ALL_GCC"
                      ? `${region?.expected_zones ?? 15} Zones / ${region?.expected_wards ?? 200} Wards`
                      : `Zone ${selectedZone}`}
                  </p>
                  <p className="text-xs text-slate-600 mt-1">
                    Metric CRS: EPSG:{region?.crs_metric_epsg ?? 32644}
                  </p>
                </div>
              </div>
            </section>
          )}

          {activeModule === "settings" && (
            <section aria-labelledby="health-heading" className="space-y-4">
              <h3 id="health-heading" className="text-base font-semibold text-navy-900">
                External Integrations &amp; Compute Profile
              </h3>
              <div className="bg-white rounded-lg border border-slate-200 overflow-hidden">
                <table className="min-w-full divide-y divide-slate-200 text-sm">
                  <thead className="bg-navy-900 text-white text-left">
                    <tr>
                      <th className="px-4 py-3 font-medium">Component</th>
                      <th className="px-4 py-3 font-medium">Status</th>
                      <th className="px-4 py-3 font-medium">Details</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {deps ? (
                      Object.values(deps).map((dep) => (
                        <tr key={dep.name}>
                          <td className="px-4 py-3 font-medium text-navy-900">{dep.name}</td>
                          <td className="px-4 py-3">{dep.status}</td>
                          <td className="px-4 py-3 text-slate-600">{dep.detail}</td>
                        </tr>
                      ))
                    ) : (
                      <tr>
                        <td colSpan={3} className="px-4 py-4 text-slate-500">
                          Connect to backend API to inspect live dependency statuses.
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
            </section>
          )}

          {activeModule !== "command_centre" && activeModule !== "settings" && (
            <section className="bg-white rounded-lg border border-slate-200 p-6">
              <h3 className="text-base font-semibold text-navy-900">{currentNav.label}</h3>
              <p className="text-sm text-slate-700 mt-2">
                Module scaffolded in Phase 1. Backend intelligence pipelines for this view are
                scheduled in <strong>{currentNav.phase}</strong> and will display real processing
                outputs once implemented.
              </p>
            </section>
          )}
        </main>
      </div>
    </div>
  );
}
