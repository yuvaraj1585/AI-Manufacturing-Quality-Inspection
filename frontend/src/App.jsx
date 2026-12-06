import { useEffect, useState, useCallback, useRef } from "react";
import { api } from "./api.js";
import { NoticeContext, useRoute } from "./hooks.js";
import {
  BoxIcon,
  BrandLogo,
  ChartIcon,
  CpuIcon,
  DashboardIcon,
  DatabaseIcon,
  ImageIcon,
  MoonIcon,
  ScanIcon,
  SidebarToggleIcon,
  SunIcon,
  UploadIcon,
} from "./components/Icons.jsx";
import Dashboard from "./pages/Dashboard.jsx";
import Products from "./pages/Products.jsx";
import Datasets from "./pages/Datasets.jsx";
import Upload from "./pages/Upload.jsx";
import Gallery from "./pages/Gallery.jsx";
import Stats from "./pages/Stats.jsx";
import Models from "./pages/Models.jsx";
import Inspect from "./pages/Inspect.jsx";

const PAGES = [
  { path: "dashboard", label: "Dashboard", Icon: DashboardIcon, Component: Dashboard },
  { path: "products", label: "Products", Icon: BoxIcon, Component: Products },
  { path: "datasets", label: "Datasets", Icon: DatabaseIcon, Component: Datasets },
  { path: "upload", label: "Upload images", Icon: UploadIcon, Component: Upload },
  { path: "gallery", label: "Image gallery", Icon: ImageIcon, Component: Gallery },
  { path: "models", label: "Models", Icon: CpuIcon, Component: Models },
  { path: "inspect", label: "Inspect", Icon: ScanIcon, Component: Inspect },
  { path: "stats", label: "Statistics", Icon: ChartIcon, Component: Stats },
];

export default function App() {
  const { path, params } = useRoute();
  const [apiUp, setApiUp] = useState(null);
  const [notice, setNotice] = useState(null);
  const [collapsed, setCollapsed] = useState(false);
  const [theme, setTheme] = useState(() => localStorage.getItem("qi-theme") || "light");
  const timer = useRef();

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    localStorage.setItem("qi-theme", theme);
  }, [theme]);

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
      <div className={`shell ${collapsed ? "collapsed" : ""}`}>
        <aside className="rail">
          <div className="brand-row">
            <div className="brand">
              <div className="brand-mark"><BrandLogo size={24} /></div>
              <div className="brand-text">
                <span>Quality Inspection</span>
                <small>Industrial Vision AI</small>
              </div>
            </div>
          </div>

          <div>
            <div className="nav-section">Workspace</div>
            <nav className="nav" aria-label="Main">
              {PAGES.map((p) => {
                const NavIcon = p.Icon;
                return (
                  <a
                    key={p.path}
                    href={`#/${p.path}`}
                    title={collapsed ? p.label : undefined}
                    aria-current={p.path === page.path ? "page" : undefined}
                  >
                    <NavIcon size={17} />
                    <span>{p.label}</span>
                  </a>
                );
              })}
            </nav>
          </div>

          <div className="api-state" role="status" title={apiUp ? "Backend online" : "Backend offline"}>
            <span className={`dot ${apiUp === null ? "" : apiUp ? "up" : "down"}`} />
            <span>{apiUp === null ? "Checking backend" : apiUp ? "Backend online" : "Backend offline"}</span>
          </div>
        </aside>

        <div className="workspace">
          <header className="topbar">
            <div className="topbar-left">
              <button
                type="button"
                className="icon-btn"
                onClick={() => setCollapsed((c) => !c)}
                aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
                title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
              >
                <SidebarToggleIcon size={16} />
              </button>
              <div className="topbar-crumb">
                <span>Platform</span>
                <span>/</span>
                <b>{page.label}</b>
              </div>
            </div>
            <div className="topbar-right">
              <button
                type="button"
                className="icon-btn"
                onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
                aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
                title={`Switch to ${theme === "dark" ? "light" : "dark"} theme`}
              >
                {theme === "dark" ? <SunIcon size={16} /> : <MoonIcon size={16} />}
              </button>
            </div>
          </header>

          <main className="main">
            {apiUp === false && (
              <div className="note error" style={{ marginBottom: 18 }}>
                The backend is not reachable. Start it with <code>uvicorn backend.main:app --reload</code> from the project folder.
              </div>
            )}
            <Page key={page.path + JSON.stringify(params)} params={params} />
          </main>
        </div>
      </div>

      {notice && (
        <div className={`toast note ${notice.kind}`} role="status" aria-live="polite" style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 10 }}>
          <span>{notice.message}</span>
          <button
            type="button"
            className="icon-btn-inline"
            aria-label="Dismiss notification"
            onClick={() => setNotice(null)}
          >
            ✕
          </button>
        </div>
      )}
    </NoticeContext.Provider>
  );
}
