import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { AudienceApp } from "./AudienceApp";
import { ModeratorApp } from "./ModeratorApp";
import { OverlayApp } from "./OverlayApp";
import { I18nProvider } from "./i18n";
import "./styles.css";

const audience =
  window.location.pathname === "/audience" ||
  window.location.pathname === "/audience-live";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <I18nProvider>
      {window.location.pathname === "/overlay" ? <OverlayApp /> : audience ? <AudienceApp /> : <ModeratorApp />}
    </I18nProvider>
  </StrictMode>,
);
