/** Give every page the same navigation, anonymous player ID and notifications for Undo. */
import { HistoryDeletionProvider } from './explore/history-deletion-provider';
import Link from 'next/link';
import Image from "next/image";
import type { Metadata } from "next";
import localFont from "next/font/local";
import { getPlayerIdFromCookie } from "@/lib/server/player-cookie";
import { DATA_DB } from "@/lib/db";
import { SITE_URL } from "@/lib/site";

import "./globals.css";

const spaceGrotesk = localFont({
  src: "./fonts/space-grotesk.ttf",
  variable: "--font-space-grotesk",
  weight: "400 700",
  display: "swap",
});

const manrope = localFont({
  src: "./fonts/manrope.ttf",
  variable: "--font-manrope",
  weight: "400 800",
  display: "swap",
});

export const metadata: Metadata = {
  metadataBase: SITE_URL,
  title: {
    default: "WordRace",
    template: "%s | WordRace",
  },
  verification: {
    google: "VFrIsJsRtW3hsTKSAouBuIOIBbA5oqSV70TssEI879c",
  },
  description: "WikiRace with dictionary definitions; Play a word link game: follow words through dictionary definitions to reach your target in as few moves as possible.",
  openGraph: {
    type: "website",
    locale: "en_US",
    siteName: "WordRace",
    title: "WordRace | Word Link Game",
    description: "WikiRace with dictionary definitions: Follow words through dictionary definitions and race to your target in as few moves as possible.",
    url: "/",
  },
  twitter: {
    card: "summary",
    title: "WordRace | Word Link Game",
    description: "WikiRace with dictionary definitions: Follow words through dictionary definitions and race to your target in as few moves as possible.",
  },
};

/**
 * Register the anonymous player before rendering the start form or race.
 * The proxy supplies the browser's player ID. The server reads it from the
 * cookie again when the player starts a race or makes a move.
 *
 * @param props.children - Current page, including any nested layouts.
 * @returns The page and navigation. The shared layout keeps Undo available as the player changes pages.
 */
export default async function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {

  // Concurrent first visits with the same cookie must create only one player.
  const playerId = await getPlayerIdFromCookie();
  await DATA_DB.ensurePlayerExists(playerId);

  // Keep the notification provider outside individual pages so it survives navigation.
  return (
    <html lang="en">
      <body
        className={`${manrope.variable} ${spaceGrotesk.variable} antialiased flex flex-col h-dvh bg-background text-foreground`}
      >
        <header className="shrink-0 border-b-2 border-border bg-primary text-primary-foreground">
          <div className="flex h-12 w-full items-center justify-between gap-2 px-4 sm:h-14 sm:px-7 [@media(max-height:450px)]:h-10">
            <Link href="/" className="flex items-center gap-2" aria-label="WordRace home"><Image src="/icon.svg" width={28} height={28} alt="" className="border-2 border-border" />
            <span className="font-(family-name:--font-space-grotesk) text-2xl font-bold tracking-tight">WordRace</span></Link>
            <Link href="/explore" className="rounded border-2 border-border px-3 py-1 text-xs font-extrabold transition-colors hover:bg-card sm:text-sm">Explore connections ↗</Link>
          </div>
        </header>
        <HistoryDeletionProvider>{children}</HistoryDeletionProvider>
      </body>
    </html>
  );
}
