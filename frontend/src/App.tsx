import { useEffect, useState } from "react";
import { LabNotebook } from "@/components/LabNotebook";
import { QuantDesk } from "@/components/quant/QuantDesk";
import { cn } from "@/lib/utils";

const PAGES = [["", "Lab notebook"], ["quant", "Quant desk"]] as const;
const current = () => window.location.hash.replace(/^#\/?/, "");

function App() {
  const [page, setPage] = useState(current);
  useEffect(() => {
    const sync = () => setPage(current());
    window.addEventListener("hashchange", sync);
    return () => window.removeEventListener("hashchange", sync);
  }, []);
  const quant = page === "quant";

  return (
    <div className="flex h-screen w-full flex-col bg-black text-foreground font-sans antialiased selection:bg-white/20">
      <nav aria-label="Main" className="no-print flex shrink-0 gap-1 border-b border-white/10 px-4 py-2">
        {PAGES.map(([key, label]) => (
          <a key={key} href={`#/${key}`} aria-current={(key === "quant") === quant ? "page" : undefined}
            className={cn("rounded px-3 py-1 text-sm", (key === "quant") === quant ? "bg-white/10 text-white" : "text-[#9c9c9c] hover:text-white")}>
            {label}
          </a>
        ))}
      </nav>
      {/* Stays mounted so a running experiment survives switching pages. */}
      <div className={cn("min-h-0 w-full flex-1", quant ? "hidden" : "flex")}><LabNotebook /></div>
      {quant && <div className="min-h-0 w-full flex-1"><QuantDesk /></div>}
    </div>
  );
}

export default App;
