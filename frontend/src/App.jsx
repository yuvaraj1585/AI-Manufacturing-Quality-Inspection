import { useEffect, useState, useCallback, useRef } from "react";
import { api } from "./api.js";
import { NoticeContext, useRoute } from "./hooks.js";
import Dashboard from "./pages/Dashboard.jsx";
import Products from "./pages/Products.jsx";
import Datasets from "./pages/Datasets.jsx";
import Upload from "./pages/Upload.jsx";
import Gallery from "./pages/Gallery.jsx";
import Stats from "./pages/Stats.jsx";

const PAGES = [
  { path: "dashboard", label: "Dashboard", Component: Dashboard },
  { path: "products", label: "Products", Component: Products },
  { path: "datasets", label: "Datasets", Component: Datasets },
  { path: "upload", label: "Upload images", Component: Upload },
  { path: "gallery", label: "Image gallery", Component: Gallery },
  { path: "stats", label: "Statistics", Component: Stats },
];

export default function App() {
  const { path, params } = useRoute();
  const [apiUp, setApiUp] = useState(null);
  const [notice, setNotice] = useState(null);
  const timer = useRef();

  useEffect(() => {
    const check = () => api.health().then(() => setApiUp(true)).catch(() => setApiUp(false));
    check();
    const id = setInterval(check, 15000);
    return () => clearInterval(id);
  }, []);

  const notify = useCallback((message, kind = "success") => {
    setNotice({ message, kind });
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setNotice(null), 4500);
  }, []);

  const page = PAGES.find((p) => p.path === path) ?? PAGES[0];
  const Page = page.Component;

  return (
    <NoticeContext.Provider value={notify}>
      <div className="shell">
        <aside className="rail">
          <div className="brand">
            Quality Inspection
            <small>Oil filter and other products</small>
          </div>
          <nav className="nav" aria-label="Main">
            {PAGES.map((p) => (
              <a key={p.path} href={`#/${p.path}`} aria-current={p.path === page.path ? "page" : undefined}>
                {p.label}
              </a>
            ))}
          </nav>
          <div className="api-state" role="status">
            <span className={`dot ${apiUp === null ? "" : apiUp ? "up" : "down"}`} />
            {apiUp === null ? "Checking backend" : apiUp ? "Backend online" : "Backend offline"}
          </div>
        </aside>
        <main className="main">
          {apiUp === false && (
            <div className="note error" style={{ marginBottom: 18 }}>
              The backend is not reachable. Start it with <code>uvicorn backend.main:app --reload</code> from the project folder.
            </div>
          )}
          <Page key={page.path + JSON.stringify(params)} params={params} />
        </main>
      </div>
      {notice && (
        <div className={`toast note ${notice.kind}`} role="status">
          {notice.message}
        </div>
      )}
    </NoticeContext.Provider>
  );
}
