import { createContext, useContext, useEffect, useState, useCallback } from "react";

export function useLoad(fn, deps = []) {
  const [tick, setTick] = useState(0);
  const [state, setState] = useState({ loading: true, data: null, error: null });
  useEffect(() => {
    let cancelled = false;
    setState((s) => ({ ...s, loading: true, error: null }));
    fn()
      .then((data) => !cancelled && setState({ loading: false, data, error: null }))
      .catch((error) => !cancelled && setState({ loading: false, data: null, error }));
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick]);
  return { ...state, reload: () => setTick((t) => t + 1) };
}

// Minimal hash router: "#/gallery?dataset=3" -> { path: "gallery", params: { dataset: "3" } }
function parseHash() {
  const raw = window.location.hash.replace(/^#\/?/, "");
  const [path, query = ""] = raw.split("?");
  return { path: path || "dashboard", params: Object.fromEntries(new URLSearchParams(query)) };
}

export function useRoute() {
  const [route, setRoute] = useState(parseHash);
  useEffect(() => {
    const onChange = () => setRoute(parseHash());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

export function navigate(path, params = {}) {
  const q = new URLSearchParams(params).toString();
  window.location.hash = `#/${path}${q ? `?${q}` : ""}`;
}

export const NoticeContext = createContext(() => {});
export const useNotice = () => useContext(NoticeContext);

export function useDebounced(value, delay = 300) {
  const [debounced, setDebounced] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setDebounced(value), delay);
    return () => clearTimeout(t);
  }, [value, delay]);
  return debounced;
}

export const formatBytes = (n) => {
  if (n == null) return "–";
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 / 1024).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
};

export const formatDate = (iso) => (iso ? new Date(iso).toLocaleString() : "–");

export const STATUS_LABELS = { unlabelled: "Unlabelled", labelled: "Labelled", needs_review: "Needs review" };

export function useStable(fn) {
  return useCallback(fn, []); // eslint-disable-line react-hooks/exhaustive-deps
}
