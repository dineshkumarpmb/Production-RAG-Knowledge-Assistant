import { useQuery, useQueryClient } from "@tanstack/react-query";
import { createContext, useContext, useEffect, useState, type ReactNode } from "react";
import { api } from "./api";
import { getSession, onSessionChange } from "./session";
import type { Me } from "./types";

interface AuthState {
  signedIn: boolean;
  me: Me | undefined;
  loading: boolean;
}

const AuthContext = createContext<AuthState>({ signedIn: false, me: undefined, loading: false });

export function AuthProvider({ children }: { children: ReactNode }) {
  const queryClient = useQueryClient();
  const [signedIn, setSignedIn] = useState(() => getSession() !== null);

  useEffect(
    () =>
      onSessionChange((session) => {
        setSignedIn(session !== null);
        // Signed out (here or in another tab): drop every cached response of that user.
        if (session === null) queryClient.clear();
      }),
    [queryClient],
  );

  const me = useQuery({
    queryKey: ["me"],
    queryFn: () => api.get<Me>("/auth/me"),
    enabled: signedIn,
    staleTime: 60_000,
  });

  return (
    <AuthContext.Provider value={{ signedIn, me: me.data, loading: signedIn && me.isPending }}>
      {children}
    </AuthContext.Provider>
  );
}

export const useAuth = () => useContext(AuthContext);

export function canManage(me: Me | undefined, ownerId: string): boolean {
  return !!me && (me.id === ownerId || me.role === "admin");
}
