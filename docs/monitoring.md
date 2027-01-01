# Monitor WordRace

Open the WordRace dashboard to see whether players can get hints, how often
search reuses an answer and whether the game history worker is keeping up with saved races.
Prometheus reads measurements from the web app, game history worker and search API every
15 seconds. Grafana displays the history. You don't need to create an account
or import a dashboard.

## Open the dashboard

**On your computer**, follow the [Docker setup](../README.md#run-both-apps-and-postgresql-in-docker)
and run `make docker-dev` from the repository root. Open
[http://127.0.0.1:3001/](http://127.0.0.1:3001/). The separate `make dev`
command runs the apps directly and leaves monitoring off by default.

**For production**, first deploy both applications with
[the usual workflows](deployment.md#production-deployment). The web workflow
starts Prometheus and Grafana. The search workflow updates the API that
reports cache hits. On your computer, open a terminal and run the following
command. Replace `wordrace` with your SSH destination if you use another name.

```bash
ssh -N -L 127.0.0.1:3002:127.0.0.1:3001 wordrace
```

Leave that terminal open and visit [http://127.0.0.1:3002/](http://127.0.0.1:3002/).
Port 3002 lets you compare production with a local dashboard on port 3001.
Press Ctrl+C in the terminal to disconnect.

Anyone with access to the local port can view the measurements. Keep Grafana
bound to the loopback address and out of Caddy. Prometheus and the three
application metrics ports are reachable only within the Compose network.

## Read the dashboard

Allow a couple of collection intervals after startup. The first panel should
show **Up** for `web`, `Game history` and `search`. This checks that Prometheus can
read their metrics. The worker also asks the search API whether it can accept
work. **Search ready?** shows the result of that check.

Use the time picker to inspect a particular period. Counts start at zero each
time the process that reports them starts. Zooming in changes which samples
you see. It does not reset those counts at the left edge of the chart.

### Is the cache helping?

**Cache hit rate** covers the current search process since startup. If three
lookups reuse a saved proof and one requires a new search, the panel shows
75%. A request that skips the cache entirely contributes to neither count.
No lookups means the percentage is still unknown.

Compare **Cache lookups** with **Cache errors**. A miss can simply mean that
nobody has tried this pair of words with these rules. An unreadable answer
also counts as a miss. If read errors rise, search is still computing answers
but cannot reuse the affected entries. A write error means the caller got its
answer but the cache could not save it for later.

### Are hints slow or unavailable?

In **Time waiting for search**, `web` measures live hint requests and
`Game history` measures checks of saved positions. Each point estimates the time
within which 95% of requests ended over the preceding five minutes. This
includes the network round trip, response checks and failed requests. Gaps
are expected when nobody asks for a hint. A handful of requests gives a
rough estimate.

Check **Requests to search** alongside **Search answers**. A request can
succeed (`ok`) even if the solver ran out of time (`incomplete`). A reply for
an unconfirmed dictionary version is marked `unconfirmed`. Timeouts at the
caller, network failures and malformed replies count as `error`.

### Is the game history worker falling behind?

**Jobs ready** counts evaluations the worker could claim right now. Several
races can share one evaluation. Jobs already in progress, waiting to retry,
blocked by a dictionary mismatch or out of automatic attempts are excluded.
If the count keeps growing, check **Search ready?**, then compare worker
response times with CPU and memory use. For individual jobs, see the
[database and log checks](deployment.md#check-search-and-game-history-activity).

**Races** counts starts and finishes once the database saves them. Replaying
a race counts as another start. Starts and finishes during an hour can refer
to different games, so dividing them won't tell you what fraction of players
finished.

## Check or change collection

If the page is empty, check the services from the repository root with
`docker compose ps` and `docker compose logs --tail 50 prometheus grafana`.
On the production host, run the commands from `~/wordrace` and replace
`docker compose` with `docker compose --env-file .env.production -f docker-compose.yml`.
If just one service shows **Down**, inspect that service's logs. The
[Prometheus configuration](../monitoring/prometheus.yml) lists the container
names and ports for each job.

Prometheus saves samples in the `prometheus_data` volume. It keeps up to
15 days of history, removing older blocks sooner if stored blocks exceed
512 MB. Allow extra space for recent data and the write-ahead log. A restart
preserves collected samples. Events between the last collection and a
process exit can be missed.

Edit the [dashboard](../monitoring/grafana/dashboards/wordrace.json) in the
repository. To apply monitoring changes locally, run
`docker compose up -d --no-deps --force-recreate prometheus grafana`.
The next web deployment applies them in production.

Keep metric labels limited to fixed choices such as mode, result and operation.
The dashboard contains no words, paths, player IDs or game IDs. Search logs
can contain solutions and should stay private.
