import { Suspense } from "react";
import { NavLink, Outlet } from "react-router-dom";
import { logout } from "../lib/api";
import { useAuth } from "../lib/auth";
import { Badge, Button, Spinner } from "./ui";

const link = ({ isActive }: { isActive: boolean }) =>
  `rounded-md px-3 py-1.5 text-sm font-medium ${isActive ? "bg-raised text-fg" : "text-muted hover:text-fg"}`;

export function Layout() {
  const { me } = useAuth();
  return (
    <div className="flex h-full flex-col">
      <header className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-line bg-surface px-4 py-2">
        <span className="font-semibold">Knowledge Assistant</span>
        <nav className="flex gap-1" aria-label="Main">
          <NavLink to="/chat" className={link}>
            Chat
          </NavLink>
          <NavLink to="/library" className={link}>
            Library
          </NavLink>
          {me?.role === "admin" && (
            <NavLink to="/admin" className={link}>
              Admin
            </NavLink>
          )}
        </nav>
        <div className="ml-auto flex items-center gap-2 text-sm">
          {me && (
            <span className="hidden text-muted sm:inline" title={me.organisation}>
              {me.email}
            </span>
          )}
          {me && <Badge>{me.role}</Badge>}
          <Button variant="ghost" onClick={() => void logout()}>
            Sign out
          </Button>
        </div>
      </header>
      <main className="min-h-0 flex-1">
        <Suspense
          fallback={
            <div className="flex h-full items-center justify-center">
              <Spinner />
            </div>
          }
        >
          <Outlet />
        </Suspense>
      </main>
    </div>
  );
}
