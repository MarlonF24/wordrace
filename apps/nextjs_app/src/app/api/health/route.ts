/**
 * Return HTTP process liveness without querying PostgreSQL or the search service.
 * A successful response means this Next.js route can execute, not that games or
 * route hints can currently be loaded.
 */
export function GET(): Response {
    return Response.json({ status: "ok" });
}
