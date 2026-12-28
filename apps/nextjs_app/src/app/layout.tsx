import type { Metadata } from "next";
import { Space_Grotesk, Manrope } from "next/font/google";
import { getPlayerIdFromCookie } from "@/lib/server/player-cookie";
import { DATA_DB } from "@/lib/db";
import { PlayerProvider } from "@/components/context/player";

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
 * Load the cookie-identified player and supply it to all application pages.
 *
 * Create the database player row only when this cookie identity has none. The
 * proxy assigns the cookie; this layout provides the resulting full player row.
 *
 * @param props - App Router layout content.
 * @param props.children - Page/layout content rendered inside PlayerProvider.
 * @returns The HTML document, shared header, and player-aware application content.
 * @throws Error when getPlayerIdFromCookie cannot obtain the cookie identity.
 */
export default async function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {

  // Resolve the cookie identity, creating its database row only on the first visit.
  const playerId = await getPlayerIdFromCookie();

  let player = await DATA_DB.db.query.playerTable.findFirst({where: {id: playerId}});
  
  if (!player) {
    player = await DATA_DB.createPlayerAction(playerId);
  }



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
        <PlayerProvider value={player}>
          {children}
        </PlayerProvider>
      </body>
    </html>
  );
}
