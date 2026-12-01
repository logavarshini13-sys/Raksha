import { useEffect, useState } from "react";

interface MapContext {
  region_code: string;
  region_name: string;
  center: { lat: number; lon: number };
  bounds: { min_lon: number; min_lat: number; max_lon: number; max_lat: number };
  google_maps_server_configured: boolean;
}

export function ChennaiGoogleMapPanel() {
  const [context, setContext] = useState<MapContext | null>(null);
  const clientMapsKeyConfigured = Boolean(import.meta.env.VITE_GOOGLE_MAPS_API_KEY);

  useEffect(() => {
    fetch("/api/v1/integrations/maps/chennai-context")
      .then((res) => (res.ok ? res.json() : null))
      .then((data) => {
        if (data) setContext(data as MapContext);
      })
      .catch(() => setContext(null));
  }, []);

  return (
    <div className="bg-white rounded-lg border border-slate-200 p-4 space-y-2">
      <h4 className="text-sm font-semibold text-navy-900">
        Chennai Map &amp; Google Maps Platform Readiness
      </h4>
      <p className="text-xs text-slate-600">
        Center:{" "}
        {context
          ? `${context.center.lat.toFixed(4)}° N, ${context.center.lon.toFixed(4)}° E (${context.region_name})`
          : "Loading Chennai context..."}
      </p>
      <p className="text-xs text-slate-600">
        Client Maps SDK Key: {clientMapsKeyConfigured ? "Configured" : "Not configured (VITE_GOOGLE_MAPS_API_KEY)"} |{" "}
        Server Routes/Geocoding Key:{" "}
        {context?.google_maps_server_configured ? "Configured" : "Not configured"}
      </p>
    </div>
  );
}
