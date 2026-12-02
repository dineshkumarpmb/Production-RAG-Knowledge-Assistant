import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent } from "react";
import { NavLink, useNavigate, useParams } from "react-router-dom";
import { AnswerView } from "../components/AnswerView";
import { Button, Empty, ErrorNote, Spinner } from "../components/ui";
import { answerFromMessage, applyEvent, emptyAnswer, type Answer } from "../lib/answer";
import { api, ApiError } from "../lib/api";
import { streamAnswer } from "../lib/sse";
import type { Conversation, ConversationDetail } from "../lib/types";

const MAX_QUESTION = 2000; // backend AskRequest.content

/** The turn being asked right now, shown until the server has stored it. */
interface Pending {
  conversationId: string;
  question: string;
  answer: Answer;
  saved: boolean; // the server accepted the question, so it will store the answer
  baseCount: number; // stored messages before this turn: +1 question, +2 answer
}

function ConversationList({ activeId }: { activeId?: string }) {
  const queryClient = useQueryClient();
  const navigate = useNavigate();
  const list = useQuery({ queryKey: ["conversations"], queryFn: () => api.get<Conversation[]>("/chat") });
  const [editing, setEditing] = useState<string | null>(null);

  const refresh = () => queryClient.invalidateQueries({ queryKey: ["conversations"] });
  const rename = useMutation({
    mutationFn: (v: { id: string; title: string }) => api.patch(`/chat/${v.id}`, { title: v.title }),
    onSettled: () => {
      setEditing(null);
      void refresh();
    },
  });
  const remove = useMutation({
    mutationFn: (id: string) => api.delete(`/chat/${id}`),
    onSuccess: (_, id) => {
      queryClient.removeQueries({ queryKey: ["conversation", id] });
      if (id === activeId) navigate("/chat");
      void refresh();
    },
  });

  return (
    <aside className="flex min-h-0 flex-col border-line bg-surface md:w-64 md:border-r" aria-label="Conversations">
      <div className="p-3">
        <Button variant="primary" className="w-full" onClick={() => navigate("/chat")}>
          New chat
        </Button>
      </div>
      <nav className="min-h-0 flex-1 overflow-y-auto px-2 pb-3 max-md:max-h-40">
        {list.isPending && <Spinner />}
        <ErrorNote error={list.error ?? rename.error ?? remove.error} />
        {list.data?.length === 0 && <p className="px-2 text-sm text-muted">No conversations yet.</p>}
        <ul className="space-y-0.5">
          {list.data?.map((c) => (
            <li key={c.id} className="group relative">
              {editing === c.id ? (
                <form
                  onSubmit={(e) => {
                    e.preventDefault();
                    const title = String(new FormData(e.currentTarget).get("title") ?? "").trim();
                    if (title) rename.mutate({ id: c.id, title });
                    else setEditing(null);
                  }}
                >
                  <input
                    name="title"
                    aria-label="Conversation title"
                    defaultValue={c.title}
                    autoFocus
                    maxLength={200}
                    onBlur={(e) => e.currentTarget.form?.requestSubmit()}
                    onKeyDown={(e) => e.key === "Escape" && setEditing(null)}
                    className="w-full rounded-md border border-accent bg-surface px-2 py-1.5 text-sm"
                  />
                </form>
              ) : (
                <NavLink
                  to={`/chat/${c.id}`}
                  className={({ isActive }) =>
                    `block truncate rounded-md px-2 py-1.5 pr-16 text-sm ${isActive ? "bg-raised font-medium" : "text-muted hover:bg-raised hover:text-fg"}`
                  }
                >
                  {c.title || "New chat"}
                </NavLink>
              )}
              {editing !== c.id && (
                <div className="absolute top-1 right-1 hidden gap-0.5 group-focus-within:flex group-hover:flex">
                  <button type="button" className="rounded px-1 text-xs text-muted hover:bg-line" onClick={() => setEditing(c.id)} aria-label={`Rename ${c.title}`}>
                    Rename
                  </button>
                  <button
                    type="button"
                    className="rounded px-1 text-xs text-bad hover:bg-bad-soft"
                    aria-label={`Delete ${c.title}`}
                    onClick={() => confirm("Delete this conversation?") && remove.mutate(c.id)}
                  >
                    ✕
                  </button>
                </div>
              )}
            </li>
          ))}
        </ul>
      </nav>
    </aside>
  );
}

function UserBubble({ text }: { text: string }) {
  return (
    <div className="flex justify-end">
      <p className="max-w-[85%] rounded-2xl rounded-br-sm bg-accent-soft px-4 py-2 whitespace-pre-wrap">{text}</p>
    </div>
  );
}

export function ChatPage() {
  const { conversationId } = useParams();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const [pending, setPending] = useState<Pending | null>(null);
  const [draft, setDraft] = useState("");
  const abort = useRef<AbortController | null>(null);
  const pendingRef = useRef<Pending | null>(null);
  pendingRef.current = pending;
  const scroller = useRef<HTMLDivElement>(null);
  const stickToBottom = useRef(true);

  const conversation = useQuery({
    queryKey: ["conversation", conversationId],
    queryFn: () => api.get<ConversationDetail>(`/chat/${conversationId}`),
    enabled: !!conversationId,
  });

  // Leaving the conversation while it streams stops the answer (the server keeps the partial).
  useEffect(() => {
    if (pendingRef.current && pendingRef.current.conversationId !== conversationId) {
      abort.current?.abort();
      setPending(null);
    }
  }, [conversationId]);
  useEffect(() => () => abort.current?.abort(), []);

  // Follow the answer as it streams, unless the reader scrolled up.
  useLayoutEffect(() => {
    const el = scroller.current;
    if (el && stickToBottom.current) el.scrollTop = el.scrollHeight;
  }, [pending, conversation.data]);

  const streaming = pending?.answer.status === "streaming";

  async function ask(question: string) {
    const text = question.trim();
    if (!text || streaming) return;
    setDraft("");
    stickToBottom.current = true;

    let id = conversationId;
    const isNew = !id;
    if (!id) {
      try {
        id = (await api.post<Conversation>("/chat", {})).id;
      } catch (err) {
        setPending({ conversationId: "", question: text, answer: failed(err), saved: false, baseCount: 0 });
        return;
      }
    }
    const baseCount = isNew ? 0 : (queryClient.getQueryData<ConversationDetail>(["conversation", id])?.messages.length ?? 0);
    let state: Pending = { conversationId: id, question: text, answer: emptyAnswer(), saved: false, baseCount };
    const set = (next: Pending) => {
      state = next;
      setPending(next);
    };
    set(state); // before navigating, so the conversation switch doesn't count as leaving
    if (isNew) navigate(`/chat/${id}`);

    const controller = new AbortController();
    abort.current = controller;
    try {
      const events = streamAnswer(id, text, controller.signal, () => set({ ...state, saved: true }));
      for await (const event of events) {
        set({ ...state, answer: applyEvent(state.answer, event) });
      }
      if (state.answer.status === "streaming") {
        const closed = new ApiError(0, "stream_closed", "The connection closed before the answer finished.");
        set({ ...state, answer: { ...failed(closed), text: state.answer.text, meta: state.answer.meta } });
      }
    } catch (err) {
      if (controller.signal.aborted) {
        set({ ...state, answer: { ...state.answer, status: "done", meta: { ...state.answer.meta, cancelled: true } } });
      } else {
        set({ ...state, answer: { ...failed(err), text: state.answer.text } });
      }
    } finally {
      if (abort.current === controller) abort.current = null;
    }

    void queryClient.invalidateQueries({ queryKey: ["conversations"] });
    if (state.saved) {
      // Swap the live answer for the stored one once the server has written it (it saves
      // just after the stream ends, a little later still after Stop).
      for (let attempt = 0; attempt < 6; attempt++) {
        const fresh = await queryClient.fetchQuery({
          queryKey: ["conversation", id],
          queryFn: () => api.get<ConversationDetail>(`/chat/${id}`),
          staleTime: 0,
        });
        if (fresh.messages.length >= baseCount + 2) {
          setPending((p) => (p === state || p?.conversationId === id ? null : p));
          return;
        }
        await new Promise((r) => setTimeout(r, 500));
      }
    }
  }

  const messages = conversation.data?.messages ?? [];
  // Hide the live turn as soon as the stored one is in the list (no double answer on hand-off).
  const showPending =
    pending &&
    (pending.conversationId === conversationId || !pending.conversationId) &&
    messages.length < pending.baseCount + 2;
  const lastQuestion = [...messages].reverse().find((m) => m.role === "user")?.content;

  const onKeyDown = (e: KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
      e.preventDefault();
      void ask(draft);
    }
  };

  return (
    <div className="flex h-full flex-col md:flex-row">
      <ConversationList activeId={conversationId} />
      <section className="flex min-h-0 min-w-0 flex-1 flex-col">
        <div
          ref={scroller}
          className="min-h-0 flex-1 overflow-y-auto"
          onScroll={(e) => {
            const el = e.currentTarget;
            stickToBottom.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
          }}
        >
          <div className="mx-auto max-w-3xl space-y-6 px-4 py-6">
            {conversationId && conversation.isPending && <Spinner />}
            <ErrorNote error={conversation.error} />
            {!conversationId && !showPending && (
              <Empty title="Ask a question about your documents">
                Answers come only from documents you can read, with numbered citations. Click a citation to open the page it came from.
              </Empty>
            )}
            {messages.map((m, i) =>
              m.role === "user" ? (
                <UserBubble key={m.id} text={m.content} />
              ) : (
                <AnswerView
                  key={m.id}
                  answer={answerFromMessage(m)}
                  question={messages[i - 1]?.content ?? ""}
                  onRetry={i === messages.length - 1 && !pending ? () => void ask(messages[i - 1]?.content ?? "") : undefined}
                />
              ),
            )}
            {showPending && (
              <>
                {messages.length <= pending.baseCount && <UserBubble text={pending.question} />}
                <AnswerView answer={pending.answer} question={pending.question} onRetry={streaming ? undefined : () => void ask(pending.question)} />
              </>
            )}
          </div>
        </div>

        <form
          className="border-t border-line bg-surface px-4 py-3"
          onSubmit={(e) => {
            e.preventDefault();
            void ask(draft);
          }}
        >
          <div className="mx-auto flex max-w-3xl items-end gap-2">
            <label className="sr-only" htmlFor="question">
              Question
            </label>
            <textarea
              id="question"
              rows={Math.min(6, Math.max(1, draft.split("\n").length))}
              maxLength={MAX_QUESTION}
              placeholder={lastQuestion ? "Ask a follow-up…" : "Ask about your documents…"}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={onKeyDown}
              className="min-h-10 flex-1 resize-none rounded-lg border border-line bg-bg px-3 py-2 text-[15px] focus:border-accent focus:outline-none"
            />
            {streaming ? (
              <Button variant="secondary" onClick={() => abort.current?.abort()} className="h-10">
                Stop
              </Button>
            ) : (
              <Button type="submit" variant="primary" className="h-10" disabled={!draft.trim()}>
                Ask
              </Button>
            )}
          </div>
          {draft.length > MAX_QUESTION - 200 && (
            <p className="mx-auto mt-1 max-w-3xl text-right text-xs text-muted">
              {draft.length} / {MAX_QUESTION}
            </p>
          )}
        </form>
      </section>
    </div>
  );
}

function failed(err: unknown): Answer {
  const e =
    err instanceof ApiError
      ? err
      : new ApiError(0, "error", err instanceof Error ? err.message : "Something went wrong.");
  return {
    ...emptyAnswer(),
    status: "error",
    error: { code: e.code, message: e.message, retryable: true, partial: false, request_id: e.requestId },
  };
}
