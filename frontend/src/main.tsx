import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import "./index.css";
import DashboardPage from "./pages/Dashboard";
import EvaluationDetailPage from "./pages/EvaluationDetail";
import EvaluationsPage from "./pages/Evaluations";
import FailuresPage from "./pages/Failures";
import KnowledgeBasePage from "./pages/KnowledgeBase";
import PlaygroundPage from "./pages/Playground";
import RegressionPage from "./pages/Regression";
import SecurityPage from "./pages/Security";
import SettingsPage from "./pages/Settings";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <BrowserRouter>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<DashboardPage />} />
          <Route path="knowledge-base" element={<KnowledgeBasePage />} />
          <Route path="playground" element={<PlaygroundPage />} />
          <Route path="evaluations" element={<EvaluationsPage />} />
          <Route path="evaluations/:id" element={<EvaluationDetailPage />} />
          <Route path="failures" element={<FailuresPage />} />
          <Route path="security" element={<SecurityPage />} />
          <Route path="regression" element={<RegressionPage />} />
          <Route path="settings" element={<SettingsPage />} />
          <Route path="*" element={<DashboardPage />} />
        </Route>
      </Routes>
    </BrowserRouter>
  </React.StrictMode>,
);
