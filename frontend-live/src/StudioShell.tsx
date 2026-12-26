import {
  useEffect,
  useRef,
  type ReactNode,
} from "react";
import { LanguageSwitcher, useI18n } from "./i18n";

export type StudioView = "studio" | "published";

type IconName =
  | "audio"
  | "audience"
  | "check"
  | "close"
  | "history"
  | "live"
  | "play"
  | "review"
  | "settings"
  | "speaker"
  | "warning";

export function Icon({ name }: { name: IconName }) {
  const paths: Record<IconName, ReactNode> = {
    audio: (
      <>
        <path d="M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3Z" />
        <path d="M5 11a7 7 0 0 0 14 0M12 18v3M8 21h8" />
      </>
    ),
    audience: (
      <>
        <path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2" />
        <circle cx="9" cy="7" r="4" />
        <path d="M22 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75" />
      </>
    ),
    check: <path d="m5 12 4 4L19 6" />,
    speaker: (
      <>
        <path d="M4 9v6h4l5 4V5L8 9H4Z" />
        <path d="M16.5 8.5a5 5 0 0 1 0 7M19 6a8.5 8.5 0 0 1 0 12" />
      </>
    ),
    close: (
      <>
        <path d="m6 6 12 12" />
        <path d="m18 6-12 12" />
      </>
    ),
    history: (
      <>
        <path d="M3 12a9 9 0 1 0 3-6.7L3 8" />
        <path d="M3 3v5h5M12 7v5l3 2" />
      </>
    ),
    live: (
      <>
        <path d="M8.5 8.5a5 5 0 0 0 0 7M15.5 8.5a5 5 0 0 1 0 7" />
        <circle cx="12" cy="12" r="2" />
      </>
    ),
    play: <path d="m8 5 11 7-11 7V5Z" />,
    review: (
      <>
        <path d="M9 11 12 14 22 4" />
        <path d="M21 12v7a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11" />
      </>
    ),
    settings: (
      <>
        <circle cx="12" cy="12" r="3" />
        <path d="M19.4 15a1.7 1.7 0 0 0 .34 1.88l.06.06-2.83 2.83-.06-.06A1.7 1.7 0 0 0 15 19.4a1.7 1.7 0 0 0-1 .6 1.7 1.7 0 0 0-.4 1.1V21H9.6v-.09A1.7 1.7 0 0 0 8.5 19.4a1.7 1.7 0 0 0-1.88.34l-.06.06-2.83-2.83.06-.06A1.7 1.7 0 0 0 4.1 15a1.7 1.7 0 0 0-.6-1 1.7 1.7 0 0 0-1.1-.4H2.3V9.6h.09A1.7 1.7 0 0 0 4.1 8.5a1.7 1.7 0 0 0-.34-1.88l-.06-.06 2.83-2.83.06.06A1.7 1.7 0 0 0 8.5 4.1a1.7 1.7 0 0 0 1-.6 1.7 1.7 0 0 0 .4-1.1V2.3h4v.09A1.7 1.7 0 0 0 15 4.1a1.7 1.7 0 0 0 1.88-.34l.06-.06 2.83 2.83-.06.06A1.7 1.7 0 0 0 19.4 8.5a1.7 1.7 0 0 0 .6 1 1.7 1.7 0 0 0 1.1.4h.09v4h-.09A1.7 1.7 0 0 0 19.4 15Z" />
      </>
    ),
    warning: (
      <>
        <path d="M10.3 3.6 2.4 18a2 2 0 0 0 1.75 3h15.7a2 2 0 0 0 1.75-3L13.7 3.6a2 2 0 0 0-3.4 0Z" />
        <path d="M12 9v4M12 17h.01" />
      </>
    ),
  };
  return (
    <svg
      aria-hidden="true"
      className="ui-icon"
      fill="none"
      viewBox="0 0 24 24"
      stroke="currentColor"
      strokeLinecap="round"
      strokeLinejoin="round"
      strokeWidth="1.8"
    >
      {paths[name]}
    </svg>
  );
}

export function StudioHeader({
  title,
  status,
  statusTone = "neutral",
  sessionActive,
  activeView,
  publishedCount,
  advanced,
  controls,
  onView,
  onAdvanced,
  onAudience,
}: {
  title: string;
  status: string;
  statusTone?: "ready" | "warning" | "neutral";
  sessionActive: boolean;
  activeView: StudioView;
  publishedCount: number;
  advanced: boolean;
  controls?: ReactNode;
  onView: (view: StudioView) => void;
  onAdvanced: () => void;
  onAudience: () => void;
}) {
  const { t } = useI18n();
  const views: Array<{
    value: StudioView;
    label: string;
    icon: IconName;
    count?: number;
  }> = [
    {
      value: "studio",
      label: t("Studio"),
      icon: "live",
    },
    {
      value: "published",
      label: t("Published"),
      icon: "history",
      count: publishedCount,
    },
  ];
  return (
    <header className="studio-header">
      <div className="studio-header__main">
        <div className="brand-lockup">
          <span className="brand-mark" lang="ar">ب</span>
          <div>
            <strong>Bayān</strong>
            <small>{t("Live captions")}</small>
          </div>
        </div>
        <div className="studio-title">
          <h1 dir="auto">{title}</h1>
          <span className={`studio-status is-${statusTone}`} role="status">
            <i />
            {status}
          </span>
        </div>
        <div className="studio-header__actions">
          <LanguageSwitcher compact />
          <button
            aria-label={t("Advanced")}
            aria-pressed={advanced}
            className={`header-action ${advanced ? "is-active" : ""}`}
            onClick={onAdvanced}
            type="button"
          >
            <Icon name="settings" />
            <span>{t("Advanced")}</span>
          </button>
          <button
            aria-label={t("Outputs")}
            className="header-action"
            onClick={onAudience}
            type="button"
          >
            <Icon name="audience" />
            <span>{t("Outputs")}</span>
          </button>
        </div>
      </div>
      {sessionActive && (
        <div className="studio-header__workspace-bar">
          <nav className="studio-tabs" aria-label={t("Studio views")}>
            {views.map((view) => (
              <button
                aria-current={activeView === view.value ? "page" : undefined}
                className={activeView === view.value ? "is-active" : ""}
                key={view.value}
                onClick={() => onView(view.value)}
                type="button"
              >
                <Icon name={view.icon} />
                <span>{view.label}</span>
                {view.count != null && <b>{view.count}</b>}
              </button>
            ))}
          </nav>
          {controls && (
            <div className="studio-header__controls">
              {controls}
            </div>
          )}
        </div>
      )}
    </header>
  );
}

export function StudioDrawer({
  title,
  description,
  onClose,
  children,
}: {
  title: string;
  description?: string;
  onClose: () => void;
  children: ReactNode;
}) {
  const { t } = useI18n();
  const panel = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const previous = document.activeElement as HTMLElement | null;
    const focusable = () =>
      Array.from(
        panel.current?.querySelectorAll<HTMLElement>(
          "button:not([disabled]), a[href], input:not([disabled]), select:not([disabled]), textarea:not([disabled])",
        ) ?? [],
      );
    focusable()[0]?.focus();
    function handleKey(event: KeyboardEvent) {
      if (event.key === "Escape") {
        event.preventDefault();
        onClose();
        return;
      }
      if (event.key !== "Tab") return;
      const items = focusable();
      if (items.length === 0) return;
      const first = items[0];
      const last = items[items.length - 1];
      if (event.shiftKey && document.activeElement === first) {
        event.preventDefault();
        last.focus();
      } else if (!event.shiftKey && document.activeElement === last) {
        event.preventDefault();
        first.focus();
      }
    }
    document.addEventListener("keydown", handleKey);
    return () => {
      document.removeEventListener("keydown", handleKey);
      previous?.focus();
    };
  }, [onClose]);

  return (
    <div className="drawer-backdrop" onMouseDown={onClose}>
      <aside
        aria-describedby={description ? "studio-drawer-description" : undefined}
        aria-labelledby="studio-drawer-title"
        aria-modal="true"
        className="studio-drawer"
        onMouseDown={(event) => event.stopPropagation()}
        ref={panel}
        role="dialog"
      >
        <header>
          <div>
            <h2 id="studio-drawer-title">{title}</h2>
            {description && (
              <p id="studio-drawer-description">{description}</p>
            )}
          </div>
          <button
            aria-label={t("Close")}
            className="icon-button"
            onClick={onClose}
            type="button"
          >
            <Icon name="close" />
          </button>
        </header>
        <div className="studio-drawer__content">{children}</div>
      </aside>
    </div>
  );
}
