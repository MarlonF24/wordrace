import Image from "next/image";
import type { Metadata } from "next";
import { Space_Grotesk, Manrope } from "next/font/google";
import { getPlayerIdFromCookie } from "@/lib/server/player-cookie";
import { DATA_DB } from "@/lib/db";
import { SITE_URL } from "@/lib/site";

import "./globals.css";

const spaceGrotesk = Space_Grotesk({
  variable: "--font-space-grotesk",
  subsets: ["latin"],
  weight: ["400", "500", "600", "700"],
});

const manrope = Manrope({
  variable: "--font-manrope",
  subsets: ["latin"],
  weight: ["400", "500", "600", "700", "800"],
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
 */
export default async function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {

  // Concurrent first visits with the same cookie must create only one player.
  const playerId = await getPlayerIdFromCookie();
  await DATA_DB.ensurePlayerExists(playerId);

  return (
    <html lang="en">
      <body
        className={`${manrope.variable} ${spaceGrotesk.variable} antialiased flex flex-col h-dvh bg-background text-foreground`}
      >
        <header className="shrink-0 border-b-2 border-border bg-primary text-primary-foreground">
          <div className="flex h-12 items-center justify-center gap-2 sm:h-14 [@media(max-height:450px)]:h-10">
            <Image src="/icon.svg" width={28} height={28} alt="" className="border-2 border-border" />
            <span className="font-(family-name:--font-space-grotesk) text-2xl font-bold tracking-tight">WordRace</span>
          </div>
        </header>
        {children}
      </body>
    </html>
  );
}
