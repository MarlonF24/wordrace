


/**
 * Render the retained iframe prototype. This _page.tsx file is not an active
 * App Router page; playable games use game/[gameId]/page.tsx.
 */
export default function GamePage() {
  return (
    <div>
      <h1>Game Page</h1>
      <p>Here is where the game will be played!</p>
      <iframe src="https://en.wiktionary.org/wiki/start" width={800} height={800}>

      </iframe>
    </div>
  );
}