import { Volume2 } from "lucide-react";
import { Chat } from "@/components/Chat";
import "./index.css";

export default function App() {
  return (
    <div className="flex h-screen flex-col bg-background">
      <header className="flex items-center gap-4 border-b border-border bg-card px-8 py-5">
        <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-primary">
          <Volume2 className="h-5 w-5 text-primary-foreground" />
        </div>
        <div>
          <h1 className="text-base font-semibold leading-none text-foreground">
            Beep Bot
          </h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Child-friendly text compiler
          </p>
        </div>
      </header>
      <main className="flex-1 overflow-hidden">
        <Chat />
      </main>
    </div>
  );
}
