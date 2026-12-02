import { useState, type FormEvent, type ReactNode } from "react";
import { Link, Navigate, useLocation } from "react-router-dom";
import { Button, ErrorNote, inputClass } from "../components/ui";
import { login, register } from "../lib/api";
import { useAuth } from "../lib/auth";

const MIN_PASSWORD = 12; // backend MIN_PASSWORD_LENGTH

function AuthCard({ title, children, footer }: { title: string; children: ReactNode; footer: ReactNode }) {
  return (
    <div className="flex min-h-full items-center justify-center px-4 py-12">
      <div className="w-full max-w-sm">
        <p className="mb-1 text-sm text-muted">Knowledge Assistant</p>
        <h1 className="mb-6 text-2xl font-semibold">{title}</h1>
        <div className="rounded-lg border border-line bg-surface p-6">{children}</div>
        <p className="mt-4 text-center text-sm text-muted">{footer}</p>
      </div>
    </div>
  );
}

function Field({ label, children }: { label: string; children: ReactNode }) {
  return (
    <label className="block text-sm">
      <span className="mb-1 block font-medium">{label}</span>
      {children}
    </label>
  );
}

function useSubmit(action: () => Promise<void>) {
  const [error, setError] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const onSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await action(); // on success the session changes and the page redirects
    } catch (err) {
      setError(err);
      setBusy(false);
    }
  };
  return { error, busy, onSubmit };
}

export function LoginPage() {
  const { signedIn } = useAuth();
  const location = useLocation();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const { error, busy, onSubmit } = useSubmit(() => login(email, password));
  const from = (location.state as { from?: string } | null)?.from ?? "/chat";

  if (signedIn) return <Navigate to={from} replace />;
  return (
    <AuthCard
      title="Sign in"
      footer={
        <>
          New organisation? <Link className="text-accent hover:underline" to="/register">Create one</Link>
        </>
      }
    >
      <form className="space-y-4" onSubmit={onSubmit}>
        <Field label="Email">
          <input className={inputClass} type="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} />
        </Field>
        <Field label="Password">
          <input className={inputClass} type="password" autoComplete="current-password" required value={password} onChange={(e) => setPassword(e.target.value)} />
        </Field>
        <ErrorNote error={error} />
        <Button type="submit" variant="primary" className="w-full" disabled={busy}>
          {busy ? "Signing in…" : "Sign in"}
        </Button>
      </form>
    </AuthCard>
  );
}

export function RegisterPage() {
  const { signedIn } = useAuth();
  const [organisation, setOrganisation] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const { error, busy, onSubmit } = useSubmit(() => register(organisation, email, password));

  if (signedIn) return <Navigate to="/library" replace />;
  return (
    <AuthCard
      title="Create an organisation"
      footer={
        <>
          Already have an account? <Link className="text-accent hover:underline" to="/login">Sign in</Link>
        </>
      }
    >
      <form className="space-y-4" onSubmit={onSubmit}>
        <Field label="Organisation name">
          <input className={inputClass} required minLength={2} value={organisation} onChange={(e) => setOrganisation(e.target.value)} />
        </Field>
        <Field label="Your email">
          <input className={inputClass} type="email" autoComplete="username" required value={email} onChange={(e) => setEmail(e.target.value)} />
        </Field>
        <Field label="Password">
          <input
            className={inputClass}
            type="password"
            autoComplete="new-password"
            required
            minLength={MIN_PASSWORD}
            value={password}
            onChange={(e) => setPassword(e.target.value)}
          />
          <span className="mt-1 block text-xs text-muted">At least {MIN_PASSWORD} characters.</span>
        </Field>
        <p className="text-xs text-muted">You become the organisation's administrator.</p>
        <ErrorNote error={error} />
        <Button type="submit" variant="primary" className="w-full" disabled={busy}>
          {busy ? "Creating…" : "Create organisation"}
        </Button>
      </form>
    </AuthCard>
  );
}
