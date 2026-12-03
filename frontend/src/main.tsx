import React, { useEffect, useState } from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, NavLink, Route, Routes, useLocation } from "react-router-dom";
import "./styles.css";
import Experiments from "./pages/Experiments";
import ExperimentView from "./pages/ExperimentView";
import Compare from "./pages/Compare";
import Studies from "./pages/Studies";
import Robustness from "./pages/Robustness";

function ThemeToggle() {
  // starts from the saved choice, else the OS setting; the button flips light <-> dark
  const [t, setT] = useState<"light" | "dark">(() => {
    try { const s = localStorage.getItem("bf-theme"); if (s === "light" || s === "dark") return s; } catch { /* storage unavailable */ }
    return window.matchMedia?.("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  });
  useEffect(() => {
    document.documentElement.dataset.theme = t;
    try { localStorage.setItem("bf-theme", t); } catch { /* storage unavailable */ }
  }, [t]);
  return (
    <button className="theme-toggle" onClick={() => setT(t === "dark" ? "light" : "dark")} aria-label="Toggle light and dark mode">
      {t === "dark" ? "☀ Light mode" : "☾ Dark mode"}
    </button>
  );
}

function App() {
  const loc = useLocation();
  return (
    <div className="shell">
      <header className="topbar">
        <div className="topbar-inner">
          <NavLink to="/" end className="brand">Benchmark Forensics</NavLink>
          <nav className="navs">
            <NavLink to="/" end>Experiments</NavLink>
            <NavLink to="/compare">Model comparison</NavLink>
            <NavLink to="/robustness">Robustness matrix</NavLink>
            <NavLink to="/studies">Research findings</NavLink>
          </nav>
          <ThemeToggle />
        </div>
      </header>
      <main key={loc.pathname}>
        <Routes>
          <Route path="/" element={<Experiments />} />
          <Route path="/experiments/:id" element={<ExperimentView />} />
          <Route path="/compare" element={<Compare />} />
          <Route path="/robustness" element={<Robustness />} />
          <Route path="/studies" element={<Studies />} />
        </Routes>
      </main>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <BrowserRouter><App /></BrowserRouter>
  </React.StrictMode>,
);
