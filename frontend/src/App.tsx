import { lazy, Suspense, type ReactNode } from "react";
import { Navigate, Route, Routes, useLocation } from "react-router-dom";
import { Layout } from "./components/Layout";
import { Spinner } from "./components/ui";
import { useAuth } from "./lib/auth";
import { LoginPage, RegisterPage } from "./pages/AuthPages";
import { ChatPage } from "./pages/ChatPage";
import { LibraryPage } from "./pages/LibraryPage";

// The PDF viewer (pdf.js) and the admin screens are loaded only when opened.
const SourcePage = lazy(() => import("./pages/SourcePage"));
const AdminPage = lazy(() => import("./pages/AdminPage"));

function RequireAuth({ children, admin = false }: { children: ReactNode; admin?: boolean }) {
  const { signedIn, me, loading } = useAuth();
  const location = useLocation();
  if (!signedIn) return <Navigate to="/login" replace state={{ from: location.pathname }} />;
  if (loading) return <Centered />;
  if (admin && me?.role !== "admin") return <Navigate to="/chat" replace />;
  return <>{children}</>;
}

function Centered() {
  return (
    <div className="flex h-full items-center justify-center">
      <Spinner />
    </div>
  );
}

export function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route path="/register" element={<RegisterPage />} />
      <Route
        element={
          <RequireAuth>
            <Suspense fallback={<Centered />}>
              <Layout />
            </Suspense>
          </RequireAuth>
        }
      >
        <Route path="/chat/:conversationId?" element={<ChatPage />} />
        <Route path="/library" element={<LibraryPage />} />
        <Route path="/documents/:documentId" element={<SourcePage />} />
        <Route
          path="/admin"
          element={
            <RequireAuth admin>
              <AdminPage />
            </RequireAuth>
          }
        />
        <Route path="*" element={<Navigate to="/chat" replace />} />
      </Route>
    </Routes>
  );
}
