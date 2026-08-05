import { useEffect, useRef, useState } from "react";
import { Send, Volume2, AlertCircle } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ScrollArea } from "@/components/ui/scroll-area";
import { cn } from "@/lib/utils";

interface Message {
  id: string;
  role: "user" | "bot";
  text: string;
  original?: string;
}

function TypingDots() {
  return (
    <div className="flex items-center gap-1.5 px-1 py-1">
      {[0, 1, 2].map((i) => (
        <span
          key={i}
          className="h-2 w-2 rounded-full bg-muted-foreground animate-[dot-bounce_1.2s_ease-in-out_infinite]"
          style={{ animationDelay: `${i * 0.2}s` }}
        />
      ))}
    </div>
  );
}

export function Chat() {
  const [messages, setMessages] = useState<Message[]>([
    {
      id: "welcome",
      role: "bot",
      text: "Hi! I'm Beep Bot. Send me any message and I'll make it child-friendly.",
    },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, loading]);

  async function send() {
    const text = input.trim();
    if (!text || loading) return;

    setInput("");
    setError(null);

    const userMsg: Message = {
      id: crypto.randomUUID(),
      role: "user",
      text,
    };
    setMessages((prev) => [...prev, userMsg]);
    setLoading(true);

    try {
      const res = await fetch("/api/detoxify", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text }),
      });

      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        throw new Error(body.detail ?? `Server error ${res.status}`);
      }

      const data = await res.json();
      const botMsg: Message = {
        id: crypto.randomUUID(),
        role: "bot",
        text: data.detoxified,
        original: data.original,
      };
      setMessages((prev) => [...prev, botMsg]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Something went wrong");
    } finally {
      setLoading(false);
    }
  }

  function onKeyDown(e: React.KeyboardEvent<HTMLInputElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      send();
    }
  }

  return (
    <div className="flex flex-col h-full">
      <ScrollArea className="flex-1 px-6 py-8">
        <div className="flex flex-col gap-7 max-w-2xl mx-auto">
          {messages.map((msg) => (
            <div
              key={msg.id}
              className={cn(
                "flex flex-col gap-2 animate-[slide-up_0.22s_ease-out]",
                msg.role === "user" ? "items-end" : "items-start"
              )}
            >
              {msg.role === "user" ? (
                <div className="bg-primary text-primary-foreground rounded-xl px-5 py-3.5 max-w-[78%] text-base leading-relaxed">
                  {msg.text}
                </div>
              ) : (
                <div className="flex flex-col gap-2 max-w-[78%]">
                  <div className="flex items-center gap-2.5 px-1">
                    <div className="flex h-7 w-7 items-center justify-center rounded-md bg-secondary">
                      <Volume2 className="h-3.5 w-3.5 text-foreground" />
                    </div>
                    <span className="text-xs font-medium text-muted-foreground tracking-widest uppercase">
                      Beep Bot
                    </span>
                    {msg.original && (
                      <span className="text-xs text-muted-foreground border border-border rounded px-1.5 py-0.5">
                        cleaned
                      </span>
                    )}
                  </div>
                  <div className="bg-card border border-border rounded-xl px-5 py-3.5 text-base text-foreground leading-relaxed">
                    {msg.text}
                  </div>
                </div>
              )}
            </div>
          ))}

          {loading && (
            <div className="flex flex-col gap-2 items-start animate-[slide-up_0.22s_ease-out]">
              <div className="flex items-center gap-2.5 px-1">
                <div className="flex h-7 w-7 items-center justify-center rounded-md bg-secondary">
                  <Volume2 className="h-3.5 w-3.5 text-foreground" />
                </div>
                <span className="text-xs font-medium text-muted-foreground tracking-widest uppercase">
                  Beep Bot
                </span>
              </div>
              <div className="bg-card border border-border rounded-xl px-5 py-4">
                <TypingDots />
              </div>
            </div>
          )}

          {error && (
            <div className="flex items-center gap-3 rounded-xl border border-destructive/30 bg-destructive/8 px-5 py-3.5 text-base text-destructive max-w-[78%] animate-[slide-up_0.22s_ease-out]">
              <AlertCircle className="h-5 w-5 shrink-0" />
              {error}
            </div>
          )}

          <div ref={bottomRef} />
        </div>
      </ScrollArea>

      <div className="border-t border-border bg-card px-6 py-4">
        <div className="flex gap-3 max-w-2xl mx-auto">
          <Input
            placeholder="Type something..."
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={onKeyDown}
            disabled={loading}
            className="flex-1 h-12 text-base bg-background border-border focus-visible:ring-ring/40 placeholder:text-muted-foreground/50"
            autoFocus
          />
          <Button
            onClick={send}
            disabled={!input.trim() || loading}
            size="icon"
            className="h-12 w-12 shrink-0"
          >
            <Send className="h-5 w-5" />
          </Button>
        </div>
      </div>
    </div>
  );
}
