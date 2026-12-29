import type { Metadata } from "next";
import { Space_Grotesk, Manrope } from "next/font/google";
import { getPlayerIdFromCookie } from "@/lib/server/player-cookie";
import { DATA_DB } from "@/lib/db";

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
  title: "WordRace",
  description: "A fun word racing game",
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
        className={`${manrope.variable} ${spaceGrotesk.variable} antialiased flex flex-col min-h-screen bg-background text-foreground`}
      >
        <header className="sticky top-0 z-50 w-full border-b border-white bg-chart-1 text-nav-foreground">
          <div className="container flex h-14 items-center justify-center px-6 max-w-6xl mx-auto">
            <span className="text-2xl font-black tracking-tight uppercase">WordRace</span>
          </div>
        </header>
        {children}
      </body>
    </html>
  );
}
