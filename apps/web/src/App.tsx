import { Volume2 } from "lucide-react";
import { Chat } from "@/components/Chat";
import "./index.css";

export default function App() {
  return (
    <div className="flex h-screen flex-col bg-background">
      <header className="flex items-center gap-3 border-b bg-card px-6 py-3 shadow-sm">
        <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-primary">
          <Volume2 className="h-4 w-4 text-primary-foreground" />
        </div>
        <div>
          <h1 className="text-sm font-semibold leading-none">Beep Bot</h1>
          <p className="text-xs text-muted-foreground mt-0.5">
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
