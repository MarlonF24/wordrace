import { Suspense } from 'react';
import { RecordsPreview } from './explore/records-preview';
import { cn } from "@/lib/utils";
import { ArrowRight } from "lucide-react";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import StartGameForm from "./start-game-form";
import type { Metadata } from "next";

export const metadata: Metadata = {
  alternates: {
    canonical: "/",
  },
};

/** Show how a word with two meanings can connect two unlikely entries. */
function ExampleRoute() {
  const tile = "flex items-center justify-center gap-1 rounded-lg border-2 border-border bg-card px-2 py-1.5 text-xs font-extrabold uppercase shadow-sm lg:gap-2 lg:px-3 lg:py-2 lg:text-base";
  const icon = "size-5 lg:size-6";

  return (
    <div
      role="img"
      aria-label="Two clicks from vampire to baseball. A vampire can turn into a bat, and a bat is used in baseball."
      className="hidden items-center gap-1.5 text-card-foreground min-[360px]:[@media(min-height:660px)]:flex md:flex lg:gap-3"
    >
      <span className={cn(tile, "-rotate-6")}>
        <svg className={icon} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinejoin="round">
          <path d="M2 5Q12 10 22 5L19 17L16 10Q12 12 8 10L5 17Z" fill="white" />
          <path d="M14 18Q14 16 16 14Q18 16 18 18A2 2 0 0 1 14 18Z" fill="#dc5145" />
        </svg>
        Vampire
      </span>
      <ArrowRight className="size-4 text-foreground lg:size-6" />
      <span className={cn(tile, "rotate-3")}>
        <svg className={icon} viewBox="0 0 24 24" fill="currentColor">
          <path d="M0 5Q6 5 9 10L10 6L12 8L14 6L15 10Q18 5 24 5Q21 9 23 14Q19 12 18 17Q14 15 12 21Q10 15 6 17Q5 12 1 14Q3 9 0 5Z" />
        </svg>
        Bat
      </span>
      <ArrowRight className="size-4 text-foreground lg:size-6" />
      <span className={cn(tile, "-rotate-3 bg-primary")}>
        <svg className={icon} viewBox="0 0 24 24" fill="white" stroke="currentColor" strokeWidth="1.8">
          <circle cx="12" cy="12" r="10" />
          <path d="M6 4Q13 12 6 20M18 4Q11 12 18 20" fill="none" stroke="#ba352b" strokeDasharray="2 1" />
        </svg>
        Baseball
      </span>
    </div>
  );
}

/** Explain how a click moves the player, then let them choose the words and rules. */
export default function WelcomePage() {
  return (
    <main className="welcome flex grow shrink-0 flex-col items-center justify-center gap-10 px-4 py-5 sm:px-7 md:py-8">
      <div className="welcome-layout grid w-full max-w-5xl grid-cols-1 items-center justify-items-center gap-5 md:grid-cols-[minmax(0,max-content)_minmax(21rem,42%)] md:justify-center md:gap-[clamp(2rem,6vw,5rem)]">
        <div className="welcome-intro flex flex-col items-center gap-3 text-center md:items-start md:gap-6 md:text-left">
          <h1 className="font-(family-name:--font-space-grotesk) text-[clamp(2.5rem,11vw,3.5rem)] font-bold leading-[0.98] tracking-tight md:text-[clamp(3rem,6.6vw,5.25rem)]">
            Race from{" "}
            <span className="block text-primary">word to word</span>
          </h1>
          <p className="max-w-sm text-pretty text-sm font-medium leading-relaxed sm:text-base lg:text-lg">
            WordRace is an online word connection game. Follow linked dictionary entries to reach your target in as few moves as possible, or meet in the middle with Collide.
          </p>
          <ExampleRoute />
        </div>

        <Card id="start-race" className="w-full max-w-md gap-4 py-4 shadow-[6px_6px_0_var(--shadow-color)] sm:gap-5 sm:py-6">
          <CardHeader className="gap-0 border-b-2 border-border px-4 pb-3 sm:px-6 sm:pb-4">
            <CardTitle className="font-(family-name:--font-space-grotesk) text-xl font-bold tracking-tight sm:text-2xl">New game</CardTitle>
          </CardHeader>
          <CardContent className="px-4 sm:px-6">
            <StartGameForm />
          </CardContent>
        </Card>
      </div>
      <Suspense fallback={<div className="h-28 w-full max-w-5xl" aria-label="Loading distance records" />}><RecordsPreview /></Suspense>
    </main>
  );
}
