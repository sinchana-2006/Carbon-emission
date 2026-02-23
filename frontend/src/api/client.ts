// frontend/src/api/client.ts
export const API_BASE = import.meta.env.VITE_API_BASE || "http://127.0.0.1:8000";

function timeoutPromise<T>(ms: number, p: Promise<T>) {
  return new Promise<T>((resolve, reject) => {
    const t = setTimeout(() => reject(new Error("Request timed out")), ms);
    p.then((res) => {
      clearTimeout(t);
      resolve(res);
    }).catch((err) => {
      clearTimeout(t);
      reject(err);
    });
  });
}

function parseReportPayload(payload: any) {
  // Accepts either: [{date, total_co2e}, ...] or {data: [...]} or {report: [...]}
  let arr = [];
  if (Array.isArray(payload)) arr = payload;
  else if (payload?.data && Array.isArray(payload.data)) arr = payload.data;
  else if (payload?.report && Array.isArray(payload.report)) arr = payload.report;
  else arr = [];

  // Normalize objects to { date: string, total_co2e: number }
  return arr.map((item: any) => ({
    date: item.date ?? item.day ?? (item.timestamp ? new Date(item.timestamp).toISOString().slice(0, 10) : ""),
    total_co2e: Number(item.total_co2e ?? item.co2e ?? item.value ?? 0),
  }));
}

export async function getDailyReport(siteId = 1) {
  const qs = `?site_id=${siteId}&start_date=2025-11-01&end_date=2025-11-30`;
  const url = `${API_BASE}/api/v1/emit/report${qs}`;

  // Uncomment to use a quick mock (useful if backend is down):
  // return Promise.resolve([{ date: "2025-11-01", total_co2e: 12.3 }, { date: "2025-11-02", total_co2e: 8.1 }]);

  const resp = await timeoutPromise(
    8000,
    fetch(url, { method: "GET", headers: { "Accept": "application/json" } })
  );

  if (!resp.ok) {
    const txt = await resp.text().catch(() => "");
    throw new Error(`API ${resp.status} ${resp.statusText} - ${txt}`);
  }

  const payload = await resp.json().catch(() => null);
  if (!payload) throw new Error("API returned invalid JSON");

  const normalized = parseReportPayload(payload);
  return normalized;
}
