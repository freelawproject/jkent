# Rate limiting and lanes

We want to be kind to the servers we scrape. Almost none of them tell us
what "kind" means in numbers, so a scraper declares a pace we believe is
polite, and the run never goes faster than that. This page covers how a
declared pace is enforced, why we pace instead of using a bucket, and how
pacing fits with the priority queue and the worker pool.

```python
class MyScraper(BaseScraper[Case]):
    # At most one request every half second.
    rate_limits = CappedPace(seconds=0.5)

    # One download at a time, with a five-second rest after each.
    named_rate_limits = {"downloads": ReactivePace(seconds=5)}
```

The limiter controls when requests *start*. How many are in flight at once
is the worker pool's job; see [Tune concurrency](../adjustments/tune-concurrency.md).
Limiter state lives in memory and resets when a run restarts.

## Two ways to pace

Both kinds take one number, a gap in seconds. They differ in where the gap
is measured from. A third kind, `AdaptivePace`, is a capped pace that slows
down when the server objects; see
[Probing for a kinder pace](#probing-for-a-kinder-pace).

| | `CappedPace(seconds=d)` | `ReactivePace(seconds=d)` |
| --- | --- | --- |
| The next request starts | at least `d` after the previous one *started* | `d` after the previous one *finished* |
| In flight at once | up to the worker count | one |
| When the server slows down | starts keep coming every `d` until every worker is busy | the pace slows by exactly as much as the server did |
| Use it for | most lanes | heavy work, like large downloads from a server short on bandwidth |

Take a gap of one second against a server that needs three seconds to
answer. A capped lane starts requests at 0s, 1s, 2s and 3s, and by then four
are in flight. A reactive lane starts them at 0s, 4s and 8s.

`CappedPace` is the default because the pace is the one you wrote down and
the length of a run is easy to predict. Gaps can be well under a second;
some of our scrapers run at 120 requests a second.

`ReactivePace` is how CourtListener's scrapers have always behaved: fetch,
sleep, fetch. Slow responses are the main way a court server tells us it's
struggling, since very few send a 429, and a reactive lane backs off on that
signal without any extra machinery. The price is that the lane is serial no
matter how many workers the run has.

We considered a third reading of "rest between requests", where each worker
sleeps `d` after its own response. We don't offer it, because the rate
becomes `workers / (latency + d)` and a scraper's courtesy would change
whenever an operator changed `num_workers`.

## A capped pace earns no credit

Suppose a scraper walks a chain of slow pages, one link at a time, and each
takes ten seconds at a declared pace of one per second. Then it reaches a
search result with a hundred links. By one way of counting, the lane is owed
about nine requests for every slow page it sat through.

We don't count that way. A `CappedPace` lane keeps one piece of state, the
time its last request started, and the next request waits until `d` after
that. Time the lane didn't use is gone. The hundred links go out one per
second.

The credit in that example built up because the server was slow. Spending it
would mean sending a burst at a server that just showed signs of strain. What
we give up is run time: the run finishes later by however long the slow
responses took.

This also decides what happens when our own event loop stalls. The next slot
is measured from when the previous request really started, so a late wake-up
pushes later requests back. The rate we achieve is at or slightly under the
one declared, and never over it.

## Why not a bucket

A token bucket is the general form of everything above. Tokens arrive one
every `d`, the bucket holds up to `C` of them, and a request spends one.
`C` is the credit a lane can save up, and `CappedPace` is the case where it
can't save any.

Buckets are good at two things. They let a lane catch up after a quiet
spell, which is the hundred-links case. And they match a server that
publishes a quota like "600 requests per ten minutes", using the whole
allowance including the bursts.

We don't offer one today. We have no site with a published quota, and
catching up after a slow spell is the behaviour we just decided against. If
a site does publish "n per t", a `CappedPace` of `t / n` seconds keeps you
inside it.

The lane types are a set we can add to, and a bucket type with an explicit
capacity fits beside the other two without changing them.

We did use `pyrate-limiter` for this, and stopped. Its `Rate(n, t)` is a
sliding window, which lets `n` requests go at once and then hands all `n`
slots back at about the same moment, so the bursts repeat for as long as
there's demand. In testing it also let requests through early when the event
loop was blocked, and added a fixed 50 ms to each wait by default, which
turns 20 requests a second into 10.

## Lanes

A lane is a named pace. Every request belongs to one, and each lane has its
own limiter shared by all the workers, so a lane's pace is a limit for the
whole run.

Every scraper has two lanes without asking: `default`, which uses
`rate_limits`, and `none`, which never waits. A scraper adds more with
`named_rate_limits`, and a request or a step picks one with
`rate_limit="downloads"`.

Most scrapers need only `default`. The ones that add a lane almost always
add one, for downloads, for one of two reasons:

- The files live on a different server, such as an S3 bucket. That server
  isn't the one we're being careful with, so the downloads get their own
  faster pace, or `none`.
- The files live on the same server and it struggles with bandwidth. The
  downloads get a slow lane, usually a `ReactivePace`, so they move along
  one at a time while page requests carry on.

Lanes are independent. Each one paces by itself and knows nothing about the
others, which means two lanes pointed at the same server add up: pages at
one a second plus downloads at one every five seconds is 1.2 requests a
second at that server. If you need a single limit on what one server sees,
use one lane and give it the slower pace.

We looked at two ways of tying same-server lanes together and took neither.
One gives a download a weight, so it costs several slots of a shared pace;
but a download's real cost is how long it runs and how many bytes it moves,
and we don't know either until it's done. The other makes a download pass
its own lane and the server's pace as well, which needs a new idea of which
lanes share a server. Independent lanes are simpler than both, and the
one-lane fallback covers the case where the sum matters.

## Lanes and the priority queue

The request queue hands out the most urgent pending request first. Lanes
complicate that, because the most urgent request may be in a lane that isn't
ready to send.

The usual shape is a main lane holding requests at many priorities and a
downloads lane holding requests at one priority, often the most urgent in
the run. So the question that comes up in practice is whether page requests
may go out while downloads are waiting on their lane.

There are two places to put the limiter.

| | Claim, then gate | Gate, then claim |
| --- | --- | --- |
| A worker | takes the most urgent request, then waits for that request's lane | finds the lanes that can send now, then takes the most urgent request in one of them |
| A slow lane at the front of the queue | can hold every worker, while other lanes go unused | holds nobody |
| Order across lanes | strictly by priority | a ready lane can go ahead of a more urgent request in a waiting one |
| Moving parts | few: the dequeue ignores lanes | more: the dequeue filters by lane, and needs an index for it |

We use gate, then claim. When no lane is ready, the worker sleeps until the
earliest one is. Within a lane, requests still go out in priority order, and
the choice is made at the moment the lane can send.

Claim, then gate is a workable design and it's simpler. With downloads as the
most urgent work it behaves as "downloads first, then pages", and the server
sees less load than declared. We passed over it for two reasons:

- How the lanes interact depends on the worker count. While the download
  backlog is deeper than the pool, every worker is waiting on the downloads
  lane and the run moves at that lane's pace. Once the backlog is shallower,
  spare workers fall through to pages and both lanes run together. Changing
  `num_workers` moves that boundary.
- A run takes roughly the pages' time plus the downloads' time. With gate,
  then claim it takes roughly the longer of the two.

Neither choice depends on how a lane paces. It's the same question for a
capped lane, a reactive lane, `none`, or a lane being probed.

A lane's clock moves only when a request is really sent. A claimed request
that turns out to need no network, such as an archive download we decide to
skip, doesn't use up the lane's turn.

## `STRICTLY_SERIAL`

Some sites keep state on their side that we can't see or reset, and the only
safe way to scrape them is one request at a time in exactly the order the
scraper intends. A scraper says so with the `STRICTLY_SERIAL` driver
requirement, and the run gets one worker.

Under `STRICTLY_SERIAL` the worker takes the most urgent request and waits
for that request's lane, even when another lane is ready. It also waits out
a retry's backoff instead of doing other work in the meantime. Order matters
more than throughput here.

We expect a strictly serial scraper to have one lane. With one worker a
second lane can't run alongside the first, so all it does is change the gap
before certain requests. You can declare more, at your own risk.

We also considered a looser requirement, `STRICT_PRIORITY`: finish
everything at one priority before starting anything less urgent, with
workers still running concurrently inside a priority. We didn't add it. The
sites it was meant for are the ones that need our state kept in step with
theirs, and for those we want the full guarantee of `STRICTLY_SERIAL`, not
most of it.

## Probing for a kinder pace

The declared pace is our guess. A lane declared as an `AdaptivePace` tests
that guess against the server:

```python
class MyScraper(BaseScraper[Case]):
    rate_limits = AdaptivePace(seconds=0.5)
```

Any lane can be declared this way, the default or a named one. We treat it
as a diagnostic: you run it to learn something about a site, then write what
you learned into the declaration as a `CappedPace`.

A probed lane starts at the declared pace and moves along a ladder of slower
ones:

- A 429 moves it one step slower.
- A `Retry-After` header, on any status, holds the lane until the time the
  server asked for, and also moves it one step slower.
- Pushback on a request that was sent before the last step down is ignored.
  One throttling incident answers every in-flight request with a 429, and
  those are all reports on a pace we've already left.
- After five minutes without pushback it moves one step faster, up to the
  declared pace and no further. Time spent held by a `Retry-After` doesn't
  count toward the five minutes.

Reaching the slowest step is logged as an error, because the lane can't slow
down any more and somebody should look at the site. When the run ends we log
the pace each probed lane settled at and the pushback it saw:

```text
Rate-limit probe on lane 'default' of MyScraper: declared 1 request per 0.5s, settled at 1 per 2s (slowest 1 per 3s); 4 pushback response(s) counted, 11 stale, 4 step-down(s), 1 recovery(ies)
```

The probe never goes faster than the declared pace. Searching upward for the
server's real ceiling would mean pushing until it objects, and most court
servers object by slowing down or failing instead of sending a 429. If you
think a site can take more, start another run with a faster declared pace.

The declaration is the only switch. There is no run option that turns
probing on, so what a run does to a server can be read off the scraper.
