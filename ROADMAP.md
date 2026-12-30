# Roadmap

Phases are ordered but not dated. An item is checked when the code is written,
exercised end to end, and covered by tests that run.

Fixed income is a field where the arithmetic is easy and the conventions decide
the answer. A bond priced with the wrong day count is wrong by a few basis
points, which is the size of the spread anybody is trying to measure — so every
convention here is an argument with a name, never a default, and every one is
checked against a published worked example where one exists.

## Phase 1 — Dates, day counts and schedules

- [x] Day count fractions: ACT/360, ACT/365F, ACT/ACT ISDA, and all three 30/360
- [x] Each checked against the published rules, case by case
- [x] Business day conventions: following, modified following, preceding
- [x] Holiday calendars, composable across currencies
- [x] Payment schedule generation from an effective date, maturity and frequency
- [x] End-of-month and stub handling, with the stub reported rather than implied

"30/360" turned out to name three distinct rules — ISDA Bond Basis, 30E/360 and
the US convention — which give 183, 182 and 180 days for the same six months.
They are separate conventions here rather than one with a flag.

## Phase 2 — Discount curves

- [x] Discount factors, zero rates and forward rates, with the compounding stated
- [x] Interpolation: linear on zero rates, log-linear on discount factors
- [x] Monotone convex interpolation, which keeps forwards positive
- [x] Conversion between any two of discount, zero and forward without drift
- [x] Extrapolation refused rather than silently flattened

Log-linear on discount factors already guaranteed positive forwards wherever the
discount factors decrease, at the cost of forwards that are flat inside each
interval and jump at every pillar. The Hagan-West scheme keeps the guarantee and
drops the cost: forwards that vary across each interval and join continuously
across the pillars. It buys that by imposing positivity as a clamp rather than
inheriting it, which is also its one refusal — pillars implying a negative
discrete forward put the clamp's range out of reach and are rejected as the
arbitrage they are.

## Phase 3 — Bootstrapping

- [x] Curve built from deposits, futures and par swaps
- [x] Every input instrument reprices to par, as an identity the tests assert
- [x] Futures convexity adjustment, applied explicitly and reported
- [x] A curve that cannot be built says which instrument broke it

Solving each instrument in turn for the discount factor at its own maturity is
the standard method and it is wrong for any interpolation whose shape at one
maturity depends on its neighbours. Adding a pillar moves the curve before it as
well, so the instruments already solved stop repricing — silently, by about ten
basis points in the middle of an interval. The sequential pass is therefore
followed by sweeps until every instrument reprices at once, and the number of
sweeps is reported: one for the local schemes, seven for monotone convex over
this strip.

## Phase 4 — Bond analytics

- [x] Price from yield and yield from price, with the solver's convergence reported
- [x] Accrued interest, clean and dirty price
- [x] Macaulay, modified and effective duration; convexity
- [x] DV01 and PV01, and the difference between them stated

The difference between DV01 and PV01 has two sources, not one. Shape — a yield
is a weighted average of the curve over the bond's own flows — is worth +1.01%
on a fifteen-year bullet here. Compounding, because a basis point of
continuously compounded rate is not a basis point of the semi-annual rate that
discounts identically, is worth −1.54%, and applies even on a flat curve where
shape cannot. They have opposite signs, so making both mistakes at once leaves
the two numbers 0.23% apart — closer than either error alone.

## Phase 5 — Curve risk

- [x] Key rate durations against a set of curve buckets
- [x] Key rate durations sum to the total duration, as an identity the tests assert
- [x] Parallel, slope and curvature shifts
- [x] Bucketed DV01 against the bootstrapped instruments

The two decompositions are not one set of numbers regrouped. Key rates shift the
zero curve in a shape around one bucket; instrument risk shifts a quote and
rebuilds the curve, which moves every zero rate out to that quote's maturity.
The second is the one a hedge is put on in, and it is the one that depends on
the interpolation: across the three schemes here the total agrees to 1.3% while
the ten-year entry moves by 64% and the five-year changes sign.

## Phase 6 — Spreads and embedded options

- [x] Z-spread and I-spread over a curve
- [x] A short-rate lattice calibrated to reprice the curve exactly
- [x] American call and put exercise on the lattice
- [x] Option-adjusted spread, and the option cost it implies

I-spread is kept for contrast rather than for use. A bond priced exactly on the
curve - with no spread at all - shows an I-spread of -0.14bp at two years and
-6.0bp at fifteen, purely because the benchmark is a single par rate at the
maturity. Its Z-spread is zero, as it should be.

The lattice steps in uniform half-years where a bond pays on actual dates, so a
spread measured on the tree and the same spread measured on the curve differ by
about a quarter of a basis point. That is recorded rather than tolerated
silently; closing it would mean a tree whose steps follow the coupon dates.

## Phase 7 — Interface, documentation and continuous integration

- [x] Command line entry point over a curve and an instrument file
- [x] Worked example reproducing a published figure end to end
- [x] README covering the conventions and the design decisions
- [x] Continuous integration across supported Python versions with types and lint

The command line requires `--basis` rather than defaulting it. Conventions are
accepted by enum name as well as by the market's spelling, because the market's
spelling has spaces in it.

The worked example exists to reproduce figures from outside this repository -
the three ISDA thirty-day-month rules, Hull's futures convexity adjustment - and
to exercise the identities between phases, which no single module's tests can
see. It exits non-zero if any of them moves.

## Phase 8 — Distribution

- [x] `py.typed` inside the package, so the annotations reach anyone who installs it
- [x] Distribution metadata an index can present: authors, keywords, classifiers,
      project URLs, and the licence as an SPDX expression carrying the LICENSE text
      into the artefact, which the legacy licence table did not
- [x] `tenor --version`, asserted against both the installed metadata and the version
      declared in `pyproject.toml`
- [x] A release driven by a version tag, publishing with the index's trusted
      publishing flow, so no upload credential exists in the repository — and
      refusing to publish when the tag and the declared version disagree
- [x] The sdist and the wheel each installed into a clean environment and made to
      bootstrap the bundled quote screen, on pull requests as well as on a tag
- [x] A first release on the index: `tenor-curves` 0.1.0, published by the tag
      workflow once the publisher was registered for this project

## Phase 9 — Holding-period return

The library could price a bond and measure its risk, and could not answer the
question a position is held for: if nothing happens, what does this earn?

- [x] A forward curve — today's curve seen from a future date
- [x] A rolled curve — the same zero rate at each tenor, reference date moved,
      which is a different object and the one carry-and-roll-down needs
- [x] Coupons inside the window, reinvested at the curve's own forward rates
- [x] The decomposition, with carry asserted equal to the financing cost rather
      than described as roughly equal to it
- [x] Both market meanings of "carry" reported, each named for what it is
- [x] A sequence of lengthening horizons, stopping at maturity rather than
      raising
- [x] A `horizon` command over a quote screen and a bond

"Nothing happens" means two different things and the gap between them is the
entire expected excess return. Under the arbitrage-free reading the curve
evolves to its own forwards and the bond earns its funding cost exactly — an
identity, measured here at 2e-15 per 100 across coupons from 0% to 9%, three
curve shapes and every interpolation. Under the trader's reading the zero rate
at each tenor is unchanged, the bond ages into a different point on it, and the
difference is roll-down.

On the bundled screen a 3% 2031 held for a year returns 279bp: 50bp financing,
249bp roll-down.

The two curves must not be confused. Building the forward curve and using it as
the rolled curve makes roll-down come out as exactly zero, which is plausible
enough to survive review and answers a different question. On a flat curve they
genuinely coincide, which is why roll-down is zero there and nowhere else.

Reporting only income-minus-financing would have been the conventional choice
and it ranks positions backwards: a 9% bond shows +4.83 against a zero-coupon
bond's -2.00, and the zero-coupon bond earns 27bp more over the year.

## Phase 10 — Floating rate notes

The library priced fixed-coupon bullets, solved yields and three kinds of spread,
and measured key rate and shape risk. It could not price the one instrument whose
whole behaviour is a statement about the curve, and the one place where rate risk
and spread risk are not approximately the same number.

- [x] Projected coupons, each period's index rate taken from the discount factors
      against the coupon's own accrual fraction
- [x] The current period's coupon taken from a supplied fixing rather than
      projected, with the approximation named and measured where it is projected
- [x] A price off the curve, clean and dirty, and accrued interest that refuses
      rather than guess a fixing
- [x] A discount margin solved against the observed price, applied period by
      period to the projected forwards rather than added to a zero rate
- [x] Spread duration, rate duration and the margin value of a basis point,
      reported separately
- [x] A command line report printing both durations, with the coupon projection
      behind a flag
- [x] The mypy version pin removed, which was making the checker read installed
      stubs as 3.11 and fail inside numpy's on a 3.12 interpreter

The identity everything here rests on: with the discount margin equal to the
quoted margin, each coupon is exactly its own discount denominator minus one, the
sum telescopes, and the price is exactly par — for any curve of any shape at any
level on any day count basis. Asserted to 5e-13 across four curve shapes, four
bases and three frequencies.

Measuring it showed the consequence is stronger than the usual statement of it.
Collapsing the telescoping sum leaves the whole price equal to
`(1 + (fixing + m) tau_1) / (1 + (fixing + m) tau_remaining)`, which contains no
curve. So rate duration is exactly zero on *any* settlement date once the current
fixing is known, not only on a reset date. A floater does not have a little rate
risk because its coupon resets soon; at par it has none.

What it has away from par is the rate sensitivity of the leftover annuity when the
discount margin differs from the quoted one — linear in that difference and
changing sign with the side of par. Against a quoted 75bp on the five-year note in
the tests: +0.061 years at a 25bp margin, 0.000 at 75bp, −0.061 at 125bp, −0.250
at 275bp. A floater trading cheap to its quoted margin gains when rates rise.
Projecting the current fixing instead of knowing it adds −0.057 years at par three
weeks into a quarterly period, and costs 2.9bp of price when the real fixing is
50bp away from the projection.

Spread duration is 1.014 times the modified duration of a fixed bond of the same
maturity at three years, 1.005 at five and 0.974 at ten.

**The par identity does not validate the projection**, and that is worth recording
because it is the obvious thing to rely on. The telescoping needs the coupon and
the discount denominator to use the same rate over the same fraction; it does not
need that rate to be right. A note projected with its index scaled by an arbitrary
factor prices at exactly par, so there is a test asserting that rather than a
false sense that par covers it. The projection convention is measured separately:
an ACT/360 note on an ACT/365F curve reads 20.72bp against 21.01bp on its first
period, worth half a basis point of price at a wide margin and 0.05bp of implied
margin.

Two defects found by the tests and fixed. A settlement date inside a period that
began before the curve's reference date raised `OffCurve` from inside the curve;
it is not an approximation but an impossibility — there is no discount factor at
the reset to take a forward from — and it now refuses with the fixing named. And a
settlement date past maturity left no flows, so the sum over an empty sequence
priced a matured note at 0.0 and every risk number built on it would have divided
by it.

## Phase 11 — Index-linked bonds

The library priced fixed-coupon bullets, floating rate notes and callables, and
had nothing for the third major cash government instrument. Almost nothing about
an index-linked bond is arithmetic: it is a stack of conventions, and swapping any
one of them for the plausible alternative gives a number in the right
neighbourhood.

- [x] A published monthly index with the three-month lag and day-of-month
      interpolation, refusing a series with a gap in it rather than interpolating
      an absent print into a plausible number
- [x] The monthly-step convention alongside the daily one, and an arbitrary lag,
      since both exist in the market
- [x] Real and index space kept apart in every method name: the quoted price and
      yield real, the invoice the real dirty price times the ratio at settlement
- [x] Projection past the published history as a required argument, never a
      default, with the flows that needed it flagged in the output
- [x] The deflation floor on the principal only, reported rather than applied
      silently, with the final coupon separated from the redemption it is wired
      with
- [x] Breakeven inflation in both the quoted and the exact Fisher form, plus the
      inflation implied by a nominal curve and an invoice
- [x] Accretion between two dates split into what is published and what is
      assumed
- [x] A `linker` command taking an index series file, with the parser naming the
      line as the quote parser does

The number the lag exists to produce is how much of the near-term accretion is
already arithmetic, and it is smaller than the lag suggests. The reference index is
determined to the first of the month three months after the last print, so from
mid-September with a series through August it reaches 1 November — six weeks, not
three months. On a 2% path: 51.4% of the next quarter is published, 25.7% of six
months and 12.7% of a year, falling through each month until the next print.

The interpolation is worth having named. By the 28th of a month the daily
convention reads 107.159 against 107.000 stepped, 15bp of index level, which is
15bp of invoice on a bond at par.

Breakeven measured in both forms: 250.0bp quoted against 245.1bp exact at a 4.5%
nominal on a 2.0% real, and 19.2bp of difference at 9% on 4%. The gap is the cross
term and it is wider than the bid-offer on the spread it is quoted as.

Real duration is not comparable with a nominal bond's: 6.19 years on the 1.5% real
of 2032 against 5.59 for a 4% nominal of the same maturity, which is the coupon
difference and not an inflation effect.

One defect found by the tests. The fixed-coupon bond bundles the final coupon into
the redemption payment, correctly — they are one wire — and flooring that bundle's
index ratio floors the final coupon too, which is a more valuable bond. It can
only appear on a bond in cumulative deflation, so no other test here would have
reached it. The two are now separate flows on the same day. And the guard against
projecting backwards sat after the year fraction, which refuses a backwards
interval itself with a message about day counts; it now runs first and names the
anchor.

## Phase 12 — Default risk

- [x] A survival curve as a piecewise-constant forward hazard rate, carrying the
      recovery assumption it was stripped under
- [x] Protection and premium legs in closed form on the union of the two curves'
      pillars, with accrual on default computed rather than approximated by a
      half-period
- [x] Par spreads, upfront values and the risky annuity
- [x] A sequential bootstrap from par spreads that reprices every quote it was
      given
- [x] Risky bond pricing, with recovery on face rather than on the remaining
      cashflows
- [x] The credit triangle implemented, and the size and shape of its error
      measured rather than repeated
- [x] A command-line entry point reading quoted spreads in basis points

## Phase 13 — Deliverable bond futures

- [x] Conversion factors on the exchange convention, with the remaining life
      rounded down to a whole quarter, checked against pricing the rounded bond
      through the package's own schedule generator rather than against the same
      algebra written twice
- [x] Gross basis, carry and net basis for a cash-and-carry, with the coupons
      that fall inside the holding period received and reinvested rather than
      assumed away
- [x] The implied repo rate in closed form, because the break-even is linear in
      the financing rate, checked against a bisection on the cash flows
- [x] Cheapest to deliver by all three of the conventional criteria, with
      whether they agree reported rather than assumed
- [x] The delivery switch walked across a flat yield, described and deliberately
      not valued
- [x] The contract's own sensitivity: the deliverable's, divided by the factor
- [x] A command-line entry point taking a basket file and a quote

The measurement that changed the design. The expectation going in was that the
implied repo rate and the net basis would rank a basket differently, because a
deep-discount long bond finances around half the balance of a high-coupon short
one. That is backwards. The three criteria rank on the same gap between a bond's
break-even futures price and the quote, scaled by one, by the conversion factor,
and by the factor over the financed balance — and the factor over the balance
barely moves, because the balance is nearly the dirty price and the dirty price
is nearly the factor times the futures price, so the factor cancels. On the
four-bond basket the factors span a ratio of 2.00 and that scaling spans 4.65%.

It is the net basis that is in a different unit, points per 100 of the bond's own
face rather than per contract, and it takes a quote 5.00 points — 4.20% — from
the basket-implied price before it names a different bond. The module docstring
said the opposite before it was measured, which is the second time a plausible
claim in this package has turned out to be reversed.

Two defects the tests found, both in the tests rather than in the code. A bond
paying a coupon inside the holding period was asserted to carry better; it
carries worse, because income over a fixed 41 days is the same 41 days of coupon
whenever it lands, so what separates two such bonds is the accrued interest they
finance — 2.158 against 0.912, costing 0.00596 against the 0.00467 the coupon
earns back. And the walk searching for the point where the rankings split was
bounded one hundredth of a point short of the split, so it found nothing and read
as agreement.

One guard removed rather than kept. `Bond` bundles the final coupon into the
redemption flow, so a bond redeeming inside the holding period would contribute
102.5 to the coupons received rather than 2.5. Subtracting the principal back off
would handle a case that cannot arise: such a bond has redeemed before delivery
and is refused. The refusal is the proof, and the test sweeps every maturity for
a month either side of the delivery month at a daily step looking for the
counterexample.

## Phase 14 — Discounting and forecasting, separated

- [x] A forecast index — tenor, day count, calendar, rolling rule and payment
      lag — and the simply compounded forward it implies, read off a projection
      curve in the index's own day count
- [x] A floating leg projected on one curve, discounted on another, with a
      spread, reporting every period's forward and discount factor rather than
      only the total
- [x] A par swap that answers how far off par it is against the *pair* of
      curves, so pricing and bootstrapping remain the same code
- [x] The telescoping identity as a test: forty projected coupons against the
      single-curve leg's one subtraction, agreeing to 7.2e-16
- [x] A projection bootstrap taking the discount curve as given, sequential then
      swept, with every quote repricing to 1e-16
- [x] A tenor basis swap, and the longer tenor's curve solved out of the quoted
      spreads with the shorter one taken as known
- [x] Risk split into a discount response and a forecast response, in money
      rather than in years, attributed across buckets that add back to the
      parallel shifts
- [x] A command-line entry point over two quote files, reporting the forward
      basis between the curves and the split

What the identity actually needs, which is narrower than it looked. The
cancellation that collapses a floating leg to `P(start) - P(maturity)` is
between one period's `P(end)` and the next period's `P(start)`, so it needs the
payment to land on the accrual end. The rolling convention was the suspect and
it is innocent: under modified following a period ending on a Saturday rolls to
the Monday and the payment rolls with it, so the dates still meet and the
agreement is the 7.2e-16 above. A payment lag is the culprit, because it moves
the payment without moving the accrual. At the two business days an
overnight-indexed leg settles on, the gap is 0.095 basis points of par rate, and
at five days 0.262. So the lag is an explicit field that defaults to zero, and
that zero is load-bearing.

What the discount curve is worth, which is the reverse of the usual telling.
Separating the curves is introduced as the thing that repriced swaps, and for a
*par* rate it does almost nothing: a 100 basis point shift to the projection
curve moves the ten-year par rate by 101.62 basis points and the same shift to
the discount curve moves it by **-0.12** — the other way, and smaller by a
factor of 843. A par rate is a discount-weighted average of the forwards the leg
projects, so the projection curve moves every term and the discount curve only
reweights them, and on an upward-sloping curve heavier discounting tilts the
weights towards the earlier and lower forwards. On a swap that is *not* at par
the position reverses: a ten-year swap struck 100 basis points off the market
moves 4.67% of its own mark under that discount shift, against the 0.031% the
par rate's level moves. Third-order for a new trade, first-order for a book of
old ones.

The basis pass-through factorises exactly, which is the check worth having. A
flat 20 basis point lift to every projected forward raises the ten-year par rate
by 20.29 basis points, a ratio of 1.0146 rather than one. Two reasons pull in
opposite directions: the legs' annuities stand in the ratio 1.0191, actual/360
against 30/360, and a flat shift to a continuously compounded curve lifts a
simply compounded quarterly forward by 0.9956 of itself. The product is
1.014643 against a measured 1.014643, agreeing to 5.8e-15 — a decomposition
rather than a story that comes out near the right size.

And a curve that reprices every quote is not the curve that produced them. Fed
par rates generated off a known projection curve, the bootstrap recovers it to
within 0.03 basis points of zero rate beyond a year and sits **5.30 basis
points** away at 0.49 years, in the gap between the three-month forward quote and
the one-year swap where no input reaches. The same hole shows in the basis curve:
tenor basis spreads of 5 to 9 basis points with nothing pinning the short end
imply a 16.87 basis point forward basis over the first period, three times the
quote it was spread backwards out of. One forward quote on the long index puts it
at 5.00.

Four defects, all in the tests. The forward-rate identity was written with the
two discount factors the wrong way round; two annuity guards were asserted
against a curve at 1e-300, where the product does not underflow and the guard
cannot fire, rather than at 5e-324, where it does; and a difference of two sums
of forty terms was held to one ulp rather than three. Two defects in the code,
both found by running the command line rather than the library: a payment lag
puts a leg's final flow past a curve quoted to its maturity, which arrived as an
unexplained off-curve error out of the pillar seeding, and the forward lines in a
basis file were being dropped when the basis quotes were adapted to the
one-unknown protocol — which no repricing check can see, because the curve
reprices whatever it was actually handed.

## Phase 15 — Swaptions, caps and floors

- [x] European swaptions on the annuity measure, in which the forward swap rate
      is a martingale and Black's formula applies with no approximation beyond
      the lognormality assumed of the rate
- [x] The Bachelier convention alongside it, because a negative forward swap
      rate has no lognormal volatility and two major currencies had one for a
      decade
- [x] Caps and floors as strips of caplets, each on its own forward with its own
      accrual and discount factor, the already-fixed first period excluded by
      default and priced at intrinsic when asked for
- [x] Both parity identities as tests: a payer less a receiver is the
      forward-starting swap, and a cap less a floor is the same statement for
      the strip
- [x] A premium read back as a volatility in either convention, bisected on a
      bracket that is widened rather than assumed
- [x] A command-line entry point pricing the option and the strip side by side

The measurement this phase exists for follows directly from the last one. A par
swap rate is almost independent of the curve it is discounted on — the previous
phase measured a factor of 843 between what the projection curve and the
discount curve are worth to it. A swaption is the *annuity* times a call on that
rate, and the annuity is nothing but discount factors. So the same 100 basis
point shift that moves the ten-year into ten-year forward swap rate by 0.5067
basis points, 0.125% of its level, moves the option's value by **-13.57%** —
108 times as much. The move decomposes exactly as it should: the annuity falls
13.845% and the rate's rise claws 0.125% back.

The two conventions agree at the money only to leading order, and that is worth
measuring rather than assuming, because the conversion looks exact. Both give
`numeraire * vol * sqrt(2T/pi)` to first order, so a normal volatility is about
a lognormal one times the forward — 39.78 basis points against the product's
39.80 at a 10% volatility over one year, agreeing to 4.2e-04; 4.2e-03 over ten
years; and 1.6e-02 at a 20% volatility over ten years. The error grows with
`sigma sqrt(T)` and is a per cent and a half by the time anyone is quoting a
ten-year expiry.

A cap is a portfolio of options and a swaption is an option on the portfolio,
and the gap is large rather than a correction: on the five-year quarterly
structure the strip is worth **78.1% more** at a 20% volatility. The premium
*shrinks* as volatility rises — 82.8% at 10% against 74.8% at 40% — which is the
reverse of the natural guess that more volatility means more to choose between.

The check that found something was Jensen's inequality: the strip is worth at
least the option on it. Over twenty-five strikes and volatilities it holds
twenty-four times and fails once, by 6.98e-05, deep in the money at a low
volatility. That is not a pricing error. The fixed leg's annuity accrues on
unadjusted boundaries under 30/360 and the caplet weights on adjusted ones under
actual/360, so the annuity and the weight sum differ by 4.655e-05 relative and
the forward swap rate and the weight-average forward by 4.654e-05. At a strike
of 0.6 times the forward both prices are their intrinsics and the ratio is
`(1 + 4.655e-05)(1 - 1.1635e-04)`, which is 0.99993019 against a measured
0.99993019. The inequality is exact in the mathematics and violated in the
conventions, by precisely the amount the conventions differ — which is the most
useful thing an inequality can do.

## Phase 16 — A short rate model, so one parameter set prices everything

- [x] Hull-White's one factor, with the drift fitted to the initial curve
      through `A(t,T)` rather than by solving for `theta`
- [x] The analytic zero-coupon bond option, and put-call parity on it asserted
      rather than assumed
- [x] Jamshidian's decomposition for an option on a coupon bond, and so for a
      swaption
- [x] A second route by quadrature over the terminal short rate, so the
      decomposition has something independent to be measured against
- [x] The forward measure's mean implied from the martingale property of
      forward bond prices, and over-determined on purpose
- [x] Volatility calibration at a given mean reversion, with the trade-off
      between them measured rather than hidden inside a two-parameter fit
- [x] A command-line entry point reporting the identities before the price

Phases 14 and 15 put a swaption on the annuity measure, which takes a
volatility as an input, and phase 6 put a callable bond on a lattice, which has
no closed form and says nothing about a swaption. Neither is a model in the
sense of one specification pricing both. This is the smallest thing that is.

**The curve repricing is an identity, so it is exact.** `A(t,T)` carries the
whole of the initial curve, so at `t = 0` the model's bond price *is* the
curve's discount factor. Across a seventeen-pillar humped curve, every mean
reversion from 0.01 to 0.5 and every volatility from zero to 2%, the worst
relative error is **exactly 0.0**. Nothing is being fitted; a failure there
would mean the instantaneous forward is not what the formula assumes.

**The forward-measure mean came out cleaner than expected.** Pricing by
quadrature needs the law of `r(T)` under the `T`-forward measure, and copying a
drift adjustment from a reference would have been a third of a line and checked
by nothing. Implying it instead, from the fact that every forward bond price is
a martingale under that measure, over-determines it: each probe maturity gives
its own answer and they all have to agree. They agree to **0.0**, and the
reason is that the terms cancel identically — the `B²v/2` from the lognormal
expectation is exactly the convexity term inside `A`, leaving
`E^T[r(T)] = f(0,T)` with nothing left over. The forward-measure expectation of
the future short rate *is* the instantaneous forward.

**The obvious quadrature is wrong by twelve per cent.** A Gaussian weight
invites a Gauss-Hermite rule, and a sixty-four point one priced the
near-the-money options to five digits and a deep out-of-the-money one wrong by
**1.25e-01 relative**. A Gauss rule converges at that rate on a kink and an
option payoff is nothing but a kink. The symptom was misleading in a specific
way: the two routes agreed on the *difference* between a payer and a receiver
to 1e-12 while both were wrong, because the error is in the straddle and
cancels in parity — so every identity still held and only the level was out.
Putting the exercise boundary at a panel edge of a composite Gauss-Legendre
rule turned five digits into fifteen, and the two routes now agree to
**3.1e-14** relative over eighteen combinations of expiry, coupon and side, and
to 1.3e-15 on a ten-year-into-ten-year swaption.

**Mean reversion and volatility are not separately identified by one quote.**
A ten-into-ten payer struck at its forward is repriced *exactly* at every
reversion from 0.01 to 0.30 — the refitted volatility runs 0.492% to 3.226%, a
factor of **6.55** for a factor of 30 in `a`, and the refit error is at most
2.2e-16 at every point. There is no residual to choose between them, which is
why `calibrate` takes the reversion as an argument: a routine fitting both to
one quote would return whichever point on the ridge its initial guess fell
nearest and would report a residual of zero either way. What separates them is
the term structure: the pair fitted to the ten-year expiry prices a
one-year-into-ten-year anywhere from **23.4% below to 57.2% above** the
`a = 0.08` answer across that range.

**And the model's native convention is the normal one, measurably.** Reading
its own swaption prices back through `implied_volatility`, the normal
volatility across strikes from 60% to 140% of the forward moves 1.06 basis
points on a level of 45.55 — a smile **2.33%** wide, and monotone rather than
curved, so it is a skew and not a smile at all. The lognormal convention on the
same prices moves **41.91%** of its own level, eighteen times as much. A
Gaussian short rate makes a nearly Gaussian swap rate.

Two defects in the code, both found by identities.

The notional legs were on the swaption's nominal effective and maturity rather
than on the schedule's own adjusted start and last payment. A rolling
convention moves those by days, and the payer-less-receiver identity broke by
1.02e-04 on a swap worth 0.0491 — 0.21%, which reads as a pricing error rather
than as a date. The par rate a test compares against has to be computed on the
same dates for the same reason, and getting one of the two right is worse than
getting both wrong, because then only one number looks off.

And the default probe maturities for the forward measure reached thirty years
past the expiry, so a twenty-year expiry walked off a thirty-year curve and
arrived as `OffCurve` out of a diagnostic. The defaults are short offsets now.

One defect in the tests: a payer swaption was asserted to rise with its strike.
Paying a higher fixed rate is worse, so it falls, and the first run of the
suite said so.

## Phase 17 — A second factor, because one cannot decorrelate two rates

- [x] The five parameters, each with the constraint it has, and equal speeds
      allowed rather than refused
- [x] The bond price with the exact fit in the formula, not fitted
- [x] The deterministic shift, so the two factors connect to a short rate
- [x] The zero-coupon bond option in closed form, and caps and floors as the
      strips of them they exactly are
- [x] The correlation between two zero rates, in closed form
- [x] Exact simulation of the terminal factor law, as something independent to
      check the closed forms against
- [x] A fit of the fast volatility to a cap price, with the bracket searched
      for rather than assumed
- [x] A command-line entry point that prices a cap and then shows what the cap
      cannot identify

Phase 16 is a real model and has one limitation calibration cannot touch. With
a single factor every bond price is affine in the same scalar, so
`log P(t, T1)` and `log P(t, T2)` are affine in one Gaussian and their
correlation is **exactly one** for every pair of maturities at every parameter
setting. The short end and the long end move together, always. For anything
whose value depends on the shape of the curve rather than its level that is not
a small approximation, and `r = x + y + phi(t)` with two speeds fixes it
without giving up a single closed form.

**The exact fit is better than Hull-White's, and for the same reason.** Both
factors start at zero and the three variance terms telescope at `t = 0`, so the
curve reprices with an error of **identically 0.0** rather than to a tolerance.
Nothing is fitted; the whole initial curve enters as a ratio of its own
discount factors.

**Equal mean reversions collapse the model to the one-factor one, exactly**, and
that is why `a == b` is permitted rather than refused. With both speeds equal
the bond price depends on `x + y` alone, which is itself an Ornstein-Uhlenbeck
process with volatility `sqrt(sigma^2 + eta^2 + 2 rho sigma eta)` — so the
model *is* Hull-White there and every formula has to reduce. Measured against
`tenor.hullwhite`: the bond option volatility to **1e-16**, the option price to
**1e-15** across both payoffs and four strikes, the bond price to **1e-14**, and
the implied correlation to 1.0 within **1e-12**. A caller who reaches `a == b`
has written a one-factor model in two-factor notation, which is a waste rather
than an error, and refusing it would have cost the strongest check in the
module.

It is a check that crosses modules, and it earned its keep immediately: the
bond option was first written with its own `call`/`put` flag, clearer than
`tenor.options.Payoff` and the opposite way round, so the same call against the
two models in this package returned opposite options. The reduction test caught
it by disagreeing with Hull-White by exactly the parity amount at every
parameter setting. One convention per package beats a readable argument name.

**What the second factor buys, measured.** At a 0.50 fast speed, a 0.05 slow
speed and a driver correlation of -0.9, the one-year and ten-year zero rates
come out correlated **0.3592** at a one-year horizon against the one factor's
forced 1.0, and the six-month against the ten-year **0.1549**. The work is done
by the *gap* between the speeds rather than by the second factor's existence,
and it closes as they meet: 0.3592, 0.3387, 0.4255, 0.8862, 0.9999 and exactly
1.0000 as the slow speed walks up to the fast one. Not monotone — there is a
shallow minimum near 0.1 — which is worth knowing before fitting the pair.

**And a cap cannot identify any of it, structurally.** A cap is a strip of
options on *single* bonds, so its price depends only on each bond's own
volatility and never on the joint law of two maturities. Refitting the fast
volatility so that a one-year to ten-year semi-annual cap struck at 3.8%
reprices to the same number, seven driver correlations from -0.9 to 0.9 give
cap prices equal to within **2.4e-15 relative** — the same number, to rounding
— while the one-year-to-ten-year zero-rate correlation runs from **0.0674 to
0.9965**. Seven calibrations a cap market cannot distinguish, describing curves
that bend in completely different ways. That is the quantitative form of the
usual advice that caps calibrate volatility and swaptions calibrate
correlation.

**The refit is where this phase's bug was.** Written as a bisection from a
floor to a ceiling, it returned a price a third away from the target while
reporting success. A cap price is not monotone in the fast volatility: the bond
option variance is `sigma^2 A + eta^2 B + 2 rho sigma eta C` with all three
coefficients positive, so at a negative `rho` it is a parabola in `sigma` with
its minimum strictly inside the domain, and raising `sigma` from nothing makes
the cap *cheaper*. So `fit_fast_volatility` searches for its bracket on a
geometric grid and hands the first crossing from below to Brent, which picks
the branch where more volatility means a dearer cap; a target under the
cheapest attainable price raises `NoRoot` naming that price. The command
reports those rows as unreachable with the reason rather than as numbers, since
an unreachable target is itself part of the answer about what a cap constrains.

Two smaller findings. The accrual factor is not a second-order input: moving it
from 0.5 to 0.5055 — the 30/360 against the actual/365 figure for the same half
year, 1.1% apart — moves a two-year caplet struck at 3.6% by **7.0%**, because
the accrual enters through `1 + accrual * strike`, which is both the quantity
and the reciprocal of the bond strike, so it shifts a near-the-money option's
moneyness rather than scaling it. And the integrated factors are strictly less
correlated than their drivers at every finite horizon — the two mean reversions
weight the same history differently, so the levels cannot inherit `rho`, which
is why the result object carries both numbers.

One test defect of my own, corrected rather than loosened. The bond-price
reduction was first checked by passing Hull-White the curve's instantaneous
forward plus one factor, which found a 1.5e-03 relative gap. That is the size
of the convexity term in `phi`, not a defect: the state map is
`r(t) = phi(t) + x(t) + y(t)`, and the mapping is now the point of the test
rather than an incidental detail of it.

## Phase 18 — A rate paid outside the measure it is a martingale under

- [x] The annuity mapping function as a function of the rate, with its first
      two derivatives, under the flat-curve model
- [x] The mapping scaled onto the curve, and the residual arbitrage reported
      rather than left in
- [x] Static replication of an arbitrary payoff by the Carr-Madan expansion,
      over the swaptions the package already prices
- [x] Graded panels, so widening the ceiling cannot cost accuracy at the
      forward
- [x] CMS swaplets, caplets and floorlets, and the strip of them a CMS leg is
- [x] The convexity adjustment as a number in rate terms, not folded into a
      price
- [x] A surface the integral does not converge against refused, with the
      measured share beyond the ceiling in the message
- [x] A smile taken as a function of strike, since the adjustment reads the
      whole surface
- [x] A command-line entry point, with the payment-date and skew tables that
      say why the adjustment is not one number

Every instrument before this one pays a swap rate against the annuity that rate
is a martingale under, so the measure never had to be left. A CMS leaves it: the
rate is observed once and paid once, on a single date, so the expectation wanted
is under that date's forward measure and the forward read off the curve is a
biased forecast of what the contract pays. On a ten-year rate fixing in five
years, paid six months later, at a flat 24% volatility, the bias is **26.06
basis points** on a 4.1053% forward — 0.63% of the rate.

**A single period reduces exactly, and that is the check that carries the
file.** One fixed period with the CMS paying at the end of it makes
`A(T) = delta P(T, Tp)` identically, so the mapping is `1 / delta`, flat in the
rate, every derivative zero and the adjustment **identically 0.0**. It has to
be — that contract is a forward rate paid in arrears, which needs no adjustment
and never did. The replication is then the point mass at the kink and nothing
else, and it matches `tenor.options` to **5e-16** across four strikes and both
payoffs. It is the only check here that would catch the point mass carrying the
wrong sign, which is exactly the error Phase 17 made with a call and a put.

The quadrature is checked against arithmetic from outside the package rather
than against itself. Against that flat mapping, replicating `S**2` has to return
`F**2 exp(sigma**2 T)` under Black and `F**2 + sigma**2 T` under Bachelier; both
come back at rounding, and that is the only statement here with no model in it.

**Widening the ceiling made it worse, which is the second time this has
happened.** The second moment is the one functional sensitive to the far tail.
The lognormal ceiling is `F exp(w sigma sqrt(T))`, so it moves out exponentially
in the width while the panel count stays put, and every extra standard deviation
coarsens the mesh at the forward where the integrand lives. Uniform panels gave
1.4e-09, 3.2e-08, 7.9e-04 and 1.8e-01 relative as the ceiling went from six
standard deviations to twenty — monotonically worse for covering more of the
distribution, the same mechanism as widening a finite-difference domain at a
fixed node count. Spacing the edges evenly in `log K` holds every ceiling from
eight to thirty at rounding.

**The flat-curve model is arbitrageable twice over, and both are measured.**
Raw, it returns the flat curve's own ratio at the forward rather than the real
one, pricing a zero-coupon bond 0.88% wrong on an upward-sloping curve — a
quarter of the adjustment. Scaled onto the curve at the forward, the constant
payoff is *still* worth 0.217% more than the bond it is, because matching at a
point does not match an expectation. Dividing by the replicated unit payoff
enforces the one no-arbitrage condition there is, moves the adjustment by 3.6%,
and is a no-op wherever the mapping is constant or the volatility is zero, so no
reduction above is disturbed.

**Paying later unwinds the convexity rather than compounding it**, which came
out against the guess written down before it was measured. The adjustment runs
29.28, 26.06, 22.92, 16.83, 5.43, 0.07 and -23.86 basis points as the payment
moves from the fixing out to ten years past it — monotonically down, and through
zero. The sign is the sign of `alpha'(F)`, and `alpha'(F)` vanishes where the
payment date meets the annuity's own annuity-weighted mean payment time: 5.1872
years, against a slope crossing zero at 62 months, which is 5.1667. Structural,
not coincidental — the mapping is one discount factor over a weighted sum of
them, so a payment at the weighted mean makes numerator and denominator respond
to the rate alike.

**And it is a smile instrument, which is the practical reason the module
exists.** The adjustment integrates swaption prices across every strike, so it
reads the whole surface. Against surfaces leaving every at-the-money swaption
worth exactly what the flat one does, it comes to 100.0%, 96.9%, 94.3%, 92.1%
and 88.5% of the flat number at skews of 0 to -0.50 per unit of rate — an 8%
error from a marking choice no at-the-money quote can see. A surface sloping
*up* has no answer at all: a volatility rising without bound stops the swaption
price decaying, the integral diverges, and the same fixing reads 35.6 basis
points at a six standard deviation ceiling and 36565 at fourteen. None of those
looks wrong, so the measured share of the value beyond the ceiling — 5.5e-24
flat, exactly 0.0 against a downward skew, 120% there — is reported and the
replication refused.

One defect of my own, fixed rather than tolerated. A zero-volatility
replication was being routed through the mapping and a degenerate integration
range, which left the adjustment at -6.9e-18 instead of zero and could not cover
an option's kink at all, so a strike away from the forward was refused where its
intrinsic value was the answer. A known rate makes the payoff a fixed cashflow
on a known date; it is now answered as one, with no model and no quadrature.

## Phase 19 — Several exercise dates, and no formula for any of them

- [x] A trinomial tree on the Hull-White state variable, with the exact
      conditional moments of the step rather than their Euler approximations
- [x] Branching to the nodes around each node's own conditional mean, so every
      probability is positive without a cap on the tree width
- [x] Shifts by forward induction on Arrow-Debreu prices, so the grid's zeros are
      repriced rather than approximated
- [x] One state spacing across steps of differing length, so every exercise date
      lands exactly on a node
- [x] Backward induction with an exercise decision, the exercise value read
      analytically at the node
- [x] The co-terminal Europeans, the best of them, and the switch value over it
- [x] The exercise boundary and the share of mass that takes it, at each date
- [x] The error a bond outliving the grid reprices to, reported rather than
      inferred from a price
- [x] A command-line entry point that leads with the switch value and keeps the
      exact diagnostic apart from the approximate one

Every option before this one has a single exercise date, which is what makes
`tenor.hullwhite` able to price it twice in closed form: the payoff is a function
of the short rate at that date, and both routes integrate it against that rate's
density. A Bermudan breaks the structure rather than complicating it. The value
of not exercising today is the value of still holding the right tomorrow, so the
quantity being integrated is the answer to the same problem one date later and
there is nothing to write down.

`tenor.lattice` was not the answer, and not for reasons of convenience. Its tree
carries a volatility of its own, expresses early exercise as a schedule of call
prices held by an issuer, and has no relationship to the `(a, sigma)` fitted to a
swaption market. Pricing a Bermudan swaption there would mean holding two
unrelated models of one short rate and hoping they agreed.

**Rounding to the nearest node is the whole construction.** The textbook
Hull-White tree branches up-mid-down from a fixed offset and needs a cap on its
width, because far from the centre the mean reversion pulls the conditional mean
past the neighbouring node and a probability goes negative. Branching instead to
the three nodes around each node's *own* conditional mean bounds the residual
drift by half a spacing, which makes `pm = 1 - v - u**2` and
`pd = (v + u**2 - u) / 2` positive everywhere for `v` near a third. Nothing is
truncated, so total state-price mass at each step is the discount factor to it
rather than a share of it, and the width stops growing on its own: once `j a dt`
exceeds half a spacing the centre comes back a node and the top stays put.

**Exercise dates land on nodes, which equal time steps cannot deliver.** An
exercise decision is a kink in the value function and a step that straddles one
smears it. The dates are swap anniversaries whose day counts differ by a day or
three, so the grid is built interval by interval with a single spacing shared
across steps of slightly different length. Positivity then needs the step
variance between a quarter and three quarters of `dx**2`, which the uniform case
satisfies at a third with room on both sides, and the bound is checked against
the grid produced rather than assumed from the request.

**Forward induction recovers the convexity term, which was not expected.**
Fitting one rate per step to reproduce the next zero looks like a statement about
the step's average instantaneous forward — a curve quantity with no model in it.
The fitted shift sits above that average by exactly the second term of `phi(t)`:
8.9e-04 against an analytic 8.9e-04 at `a = 0.05, sigma = 0.01` and five years,
agreeing to 1.3e-05 relative at four steps a year and 9.0e-08 at forty-eight, and
identically on flat, sloped and humped curves. The discount-weighted spread of
the state across a step *is* that convexity, so fitting a discount factor finds
it. Exercise values are still read at the analytic `phi`, because that is what
the closed forms are written in and because a decision is about an instant rather
than an interval.

**Two identities hold exactly and are asserted as such.** The grid's zeros
reprice to 2.2e-16, which is the induction's own construction. And a model with
no volatility has no decision to make, so the price collapses to the best
discounted intrinsic value computed off the curve alone — to **5.9e-17** across
twelve curve, payoff and mesh combinations, with no tree quantity in the
benchmark.

That second one was reached through a defect worth recording. A zero-volatility
tree was still being widened, which added nodes of exactly zero probability whose
*rates* were a placeholder spacing apart; a bond price at one of them overflowed
to infinity and the leg subtraction returned **NaN** — a number-shaped
non-number, which is the worst available outcome. A degenerate model now gets a
degenerate tree.

**Convergence is a band, not a point, and the reason is where the kink sits.**
The exercise boundary does not fall on a node, and it moves between nodes as the
mesh changes, so the error against the analytic European oscillates in sign and
size. At 48 steps a year this instrument came within **1.9e-06** of the analytic
price while the worst case over its neighbouring meshes was **1.8e-05**, and a
convergence ratio read off that point came out at **-865**. Measured on bands
instead, the worst case runs 4.8e-05, 1.8e-05 and 6.5e-06 across 24-40, 48-64 and
96-112 steps a year: about 2.7 per doubling.

The underlying rate is first order, and it is visible without going through a
price at all. The state prices at a node, weighted by analytic prices of a bond
that outlives the grid, fall short of today's discount factor by **9.7e-05** at
twelve steps a year and halve at every doubling — a ratio of **2.00** each time,
the same on all three curves, and always negative. That is the rectangle rule the
discounting uses, and forward induction removes only the part of it that does not
depend on the state.

**Two test claims were wrong and were corrected rather than loosened.** A deep
in-the-money payer was asserted to be worth exactly the forward swap it would be
exercised into, since a payoff positive everywhere has nothing left to wait for.
A positive payoff loses its kink, not its choice: the price is above that swap by
**1.33e-03** on 0.202, stable to three figures from 24 to 96 steps a year, and 7
to 9 per cent of the state-price mass waits. The co-terminal swap shortens with
every date, so date one dominates *in expectation*; per path it does not, and
where rates have fallen the right is worth more than the swap.

And the exercise boundary was asserted to fall over time, on the reasoning that a
shorter remaining swap gives up less by being taken. True, and incomplete. Flat,
it falls from 3.92% to 2.95% over seven annual dates. On a curve rising 15 basis
points a year it reverses once, from 3.128% to 3.212%, because the swap starting
a year later pays against higher forwards; on a humped curve it rises over four
consecutive dates. Only the last date is reliably the lowest bar. The assertion
would have passed on the one curve it was tried on.

**Payer-receiver parity is the identity to *not* reach for here.** A European
payer less a European receiver is the forward swap exactly, because the two
payoffs are the positive and negative parts of one number. Two Bermudans are
maxima over different stopping rules, and a difference of maxima is not the
maximum of a difference: measured at 0.00212 against a swap worth 0.00136, so
treating it as a check would report a 56% pricing error on correct prices.

## Phase 20 — Reading a quote convention back into a model input

- [x] A cap quote type carrying a maturity and a flat volatility, with the
      strike on the call rather than on the quote
- [x] A bucket type carrying the periods one quote added and the volatility
      that explains them
- [x] A piecewise-constant caplet volatility curve, looked up by fixing date
      and flat outside the quoted range
- [x] The bootstrap in maturity, one monotone root solve per step
- [x] Schedules checked to nest, since `generate` runs backward from maturity
- [x] Every quote repriced from the stripped curve, as the only check that goes
      through nothing else
- [x] A flat volatility recovered back out of a caplet curve, and a flat curve
      shown to quote flat at every maturity
- [x] The sensitivity of each bucket to the quote that set it, reported
- [x] The width of the set of volatilities that reprice each cap, reported, and
      a bucket wider than a basis point of volatility refused
- [x] The steepening between quoted and stripped curves measured
- [x] The feasibility boundary measured rather than assumed to be about
      negative variance
- [x] Monotonicity recorded as a measurement, not asserted as a property
- [x] A command-line entry point printing the curve beside both conditioning
      columns

`Cap.value` takes one volatility for the whole strip, which is how a cap is
*quoted* and not how anything is priced. A quoted flat volatility is the single
number reproducing a cap's premium; what prices anything else is the volatility
of each forward underneath. This phase is the inverse, and it is a bootstrap in
maturity: the shortest cap's periods come from its own quote, and each longer
cap's new periods get one volatility from a root solve while the earlier ones
stay where previous steps put them.

Three things that are not the loop. The schedules have to nest, and
`schedule.generate` runs backward from maturity, so a shorter cap's periods are
a prefix of a longer one's only when every maturity sits on the index's own roll
grid from the shared effective date — checked against the realised schedules and
refused by name. The strike lives on the call rather than on the quote, because
volatilities at two strikes are not the same quantity and a set of
at-the-money caps struck at their own par rates is not a term structure of one
thing. And each bucket reports its own conditioning, because this problem is
ill-posed in a way that a single number hides.

### The stripped curve outruns the quotes, and by a lot

A flat volatility is a premium-weighted average of the caplet volatilities under
it, not an average of the volatilities themselves, so a rising quote curve has to
be explained by a caplet curve that rises faster. On a five-year quarterly
structure with quotes running 18% to 26%, the buckets run 18.0% to **31.2%**: the
far bucket sits 5.2 volatility points above the quote that set it and the slope
between the last two buckets is 1.77 times the slope between the last two quotes.
The first bucket's volatility is its quote exactly, because a one-bucket strip
has nothing to average — the one row of the table that can be checked by hand.

A hump is worse than a slope. Quotes of 18, 26, 30, 26 and 22 per cent strip to
18.0, 29.3, **34.5**, 18.6 and 11.5, so a four-point fall in the quotes is a
sixteen-point fall in the buckets: the later periods have to undo an average the
earlier ones are holding up. Monotone quotes give monotone buckets on this
structure and nothing guarantees it, which is why the tests record the
measurement rather than the expectation.

### Monotone is not steep, and that is the trap at both ends

The premium rises with the volatility everywhere, so a bracket on `[0, ceiling]`
always contains a root and a solver always returns something. At the far
maturities it returns something badly conditioned: a basis point on the one-year
quote moves its bucket by 1.00 basis points and a basis point on the five-year
quote moves the last bucket by **3.63**, because each bucket is a smaller share
of its cap's premium than the last.

Deep in the money it returns nonsense. An option eleven standard deviations into
the money is worth its intrinsic value to *the same double*, so every volatility
explains the quote equally well. Each bucket therefore carries the width of the
set of volatilities repricing its cap to within the premium tolerance, and a
bucket wider than one basis point of volatility is refused as unidentified rather
than reported. Measured at an 18% quote against forwards of 3.23% to 3.39%: the
answer is pinned to 1.2e-13 at a strike of 3.5%, 1.3e-09 at 2%, 6.2e-06 at 1.5%,
and the lowest strike the quote says anything about at all is **1.3901%**.

That guard also turns out to be what stops a falling quote curve. Holding the
one-year quote at 18% and walking the two-year quote down, the strip survives a
fall of **1202 basis points** and not 1203 — and at the last quote it accepts,
the bucket's indeterminacy has come within 0.3% of the 1.0e-04 limit, with
the premium unattainable one step below. The two refusals coincide because they
are one statement measured two ways: the premium has stopped responding to the
volatility. The usual worry about a sequential volatility bootstrap is a negative
variance, and that is not what binds here.

The last consequence is the least obvious. **A zero quote identifies a zero
volatility only exactly at the money.** Vega vanishes with the volatility away
from the strike — both `d1` and `d2` run off to infinity and take the density
with them — so an interval of volatilities all produce the intrinsic value. At
the money the premium is linear in the volatility with a slope near
`0.4 F sqrt(T)`, and zero is pinned to 2.8e-16.

## Phase 21 — Two currencies, and the quantity that is left over

- [x] Covered interest parity in both directions, with the round trip returning
      the same float rather than a close one
- [x] The spot settlement lag carried explicitly, since parity runs from the
      spot date and not from today
- [x] Forward points, in the pip of the quote currency, with the pip named
      rather than assumed
- [x] The foreign discount curve a strip of forwards implies, built by
      inversion because a forward depends on one pillar and not on every pillar
      before it
- [x] The one quantity the strip cannot determine — the foreign discount factor
      to the spot date — made an argument, with the cost of its default measured
- [x] The basis term structure between the implied curve and the foreign
      currency's own
- [x] The par spread on a constant-notional cross-currency leg, from the
      telescoping of the notional exchange rather than from a valuation solve
- [x] The accrual convention and the compounding correction measured
      separately, because they pull opposite ways and the net hides both
- [x] A command-line entry point whose lag column is printed to be looked at

A foreign exchange forward is an identity rather than a model, which makes this
the only module here whose checks can be assertions on equality. It is also the
first place in the library where the market quotes more than the mathematics
determines: two curves, a spot and a strip of forwards are four quantities with
one relation between them, so something has to give, and what gives is the
assumption that a currency has one discount curve.

### The convention nobody can see is the one that costs

The spot lag is two business days and the error from ignoring it is the rate
differential over those days applied to the spot — so it hardly changes with
maturity while the forward points grow with it. Under a quarter of a per cent of
a five-year forward's points and nearly five per cent of a three-month one's,
which is the wrong way round for noticing. The same two days are what a strip of
forwards cannot pin down, and defaulting them to the domestic curve moves the
implied one-year basis by 1.47 basis points.

### A spread on an accrual is not a continuously compounded rate

Two corrections separate them and they have opposite signs: quarterly payment
against continuous compounding is worth +0.785%, and an ACT/360 accrual against
an ACT/365F curve is worth -1.37%. The net, -0.595%, is smaller than either, so
reporting only the net would suggest the correction has one direction. The gap
is proportional to the basis rather than quadratic in it, which is the signature
of a convention rather than an approximation.

### And a basis curve is averaged the way an annuity averages

The par spread is the annuity-weighted average of the *forward* basis. With a
zero basis rising from 10 to 40 basis points the forward basis reaches 70, and
the spread is 39.02 — against 25 for a time average of the zero basis and 11.5
for its short end.

## Phase 22 — A rate observed every day, and where the window sits

A floating leg here projects a term index: one fixing at the start of a period,
over the period it pays for. Most of the market now pays an overnight index
compounded over the accrual instead, and that raises a question a term leg never
has to answer — which days is the rate read on? The accrual's own days are the
obvious choice and nobody uses them unmodified, because the last fixing would
then be published on the payment date.

- [x] The observation window as business days with their own day counts, so a
      holiday removes an observation and lengthens the day before it
- [x] All four conventions in use — in arrears, lookback, observation shift,
      lockout — with the rate and the weight each taken from the right place
- [x] Compounded and arithmetic averaging, treated as different contracts
      rather than as one of them estimating the other
- [x] Payment delay, kept apart from the four because it changes no rate
- [x] Fixings read rather than projected, with a past observation that has none
      refused instead of filled with the first projectable rate
- [x] A leg: coupons on the adjusted boundaries, a value, and the spread that
      makes one convention worth what another is worth, solved rather than
      searched because value is linear in spread
- [x] A command line route that prints the replication error beside each rate

### The plain case is an identity, and that is the reason to build it here

A projected overnight rate is `P(a)/P(b) - 1` over its day count, so each daily
growth factor is a ratio of discount factors and the product over the period
telescopes to `P(start)/P(end)`. Compounded in arrears is replicated by two
zero-coupon bonds and needs no convexity adjustment of any kind — asserted at
4.4e-16 relative on a curve with a 50bp step inside the period rather than to a
chosen tolerance. An observation shift keeps the identity over the shifted
window, to 6.7e-16. A lookback and a lockout cannot: the first pairs one day's
rate with another day's weight, the second repeats a factor. That is read off
the structure and refused in `replication_factor`, rather than inferred from the
size of a difference.

### A smooth curve hides the entire subject

The size of a window convention is the curve's local slope times the lag. On a
curve built by interpolating zero rates, a five-day lookback over three months
is worth 0.000bp and a two-day one 0.007bp. Put a 50bp policy step inside the
period and the same five-day lookback is worth -3.84bp and a ten-day one
-7.67bp. The conventions exist because of the steps, so a model that smooths
them away cannot be used to decide whether they matter.

### The difference between a lookback and a shift is a redistribution

A lookback keeps each accrual day's weight; a shift takes the observation day's.
On a weekends-only calendar five business days is exactly seven calendar days,
so **not one of the sixty-six days in the test period carries a different
weight** and the two conventions agree bit for bit — at five days and at ten.
At two, three and four days, 26 of the 66 do, with the total untouched, and the
same curve gives -1.10bp for the lookback against -2.19bp for the shift. At one
day the total itself moves by two calendar days' worth, because the period runs
Monday to Tuesday and only the start crosses a weekend.

A first draft of the test asserted that a two-day shift breaks the sum of the
weights. It does not; the shifted window there spans the same number of calendar
days. What breaks is the pairing, not the total.

### A lockout is worth nothing unless the step is inside the locked window

Exactly 0.0000bp at every lag with the step in the middle of the period, because
the days it freezes all carried the same rate. Move the period so the step falls
five business days before its end and the same lockout is worth -4.46bp,
identically at five and ten days since both windows already reach past it.
Quoting a lockout's effect without saying where the step is says nothing.

### Compounding against averaging has a closed form, and it is consistent

The product exceeds the sum by about `r^2 T / 2`: 1.33bp against 1.37bp
predicted at three months on the step curve, and 1.10bp, 2.76bp and 7.22bp at
three, six and twelve months on the smooth one. The closed form is high by 2.1%
to 3.0% in all six measurements, always the same way, which is the third-order
term it drops — a correction that is consistent is a different thing from an
error that is not. The gap grows with the square of the tenor, which makes an
averaged leg quoted against a compounded one a level-dependent basis rather than
a spread.

### At the level of a leg they compress, and one of them moves no rate

On a three-year quarterly leg across a single 50bp step only one period of
twelve spans it, so the -3.84bp a five-day lookback is worth inside that period
becomes -0.337bp as a spread — the same for the shift, -0.241bp for the lockout,
-1.493bp for arithmetic averaging. A five-day payment delay is worth -0.236bp
while changing every period's rate by exactly zero.

Which convention is worth most is a property of the curve and not of the
convention. On the bundled quote curve, steep and at 20 to 220 basis points, the
window conventions dominate the averaging basis; on a 3% curve with a step, the
averaging basis dominates them.

### Two things the schedule produced without being asked

A lookback leg's first observation is the lag's worth of business days before
the accrual starts, so a leg traded on its effective date is already asking for
fixings published before the trade existed. And a schedule runs backward from
maturity, so an effective date that is not a whole number of periods before it
leaves a short stub — on which a lockout as long as the stub has nothing left to
observe. Both are refused with the period named.

## Phase 23 — A measure on the line the switch walk draws

- [x] The futures price as the expectation of the lowest normalised price, with
      the yield level at delivery normal around a forward
- [x] The convexity term and the switch term reported apart, because their
      signs are fixed and opposite
- [x] Delivery probabilities, exact rather than quadrature
- [x] The envelope's kinks solved for pairwise rather than scanned
- [x] Priced at the delivery date, which is not where `delivery_switch` prices
- [x] Per-bond spreads, so an intermediate bond can be made live
- [x] The convexity term against half the second derivative times the variance,
      and the futures price against a simulation
- [x] A `--volatility` flag on the `futures` command

### The sign trap

`delivery_switch` said in its own docstring that it was the geometry of the
option and not its value. Putting a measure on that line turns up something the
phrase "the delivery option" hides: two effects with fixed and opposite signs.
The right to choose can only lower the price, because a minimum over the basket
is at most any member of it. Each bond's price is convex in its yield, so
letting the level move raises the expectation of whichever bond is delivered,
and that is not a delivery option at all — on a basket of one the switch term is
exactly zero and the net is positive.

At the crossing, with 90 basis points of annualised yield volatility, the
convexity is +0.124 and the switch -0.398, for a net of -0.274 or 8.8
thirty-seconds. The switch is roughly linear in the deviation and the convexity
quadratic, so at 400 basis points the net has turned positive. It turns positive
in the level too: twenty basis points either side of the crossing one bond is
cheapest with probability 0.999 and only the convexity is left. So the two are
reported apart, and a single number for the option is not.

### Two live bonds out of four

With the conversion factors unrounded the 4.500% of 2047 is cheapest inside a
window 1.195 basis points wide; with the published four decimal places, 0.131.
The rounding narrows it by a factor of nine and the bond's chance of being
delivered from 1.57% to 0.17%, and the 3.000% of 2046 is never cheapest at
either rounding.

Numbers that small are only meaningful if they do not depend on how the envelope
was found, and the first implementation's did. It scanned the envelope and
bisected where the argument of the minimum changed, and a grid fine enough to
resolve a tenth of a basis point at one volatility is not fine enough at
another — so the kinks and the probabilities moved with the volatility for no
reason but the grid. Solving the pairs instead removes the grid: every candidate
is a crossing of some pair, each pair's difference brackets a sign change over
the range, and the envelope's kinks are the subset at which the minimum's
argument actually changes.

### A convention read, not assumed

`delivery_switch` prices the basket at settlement. This has to price it at
delivery. The two sets of crossings are nine to ten basis points apart on this
basket, which against a window a tenth of a basis point wide is not a detail:
borrowing one date's crossings for the other's measure puts every region in the
wrong place. The test that measures the gap is there because the first draft
asserted the two agreed.

### Where the panel rule earns less than usual

The regions have to be found anyway, which is what makes the delivery
probabilities exact — differences of the normal distribution function rather
than a quadrature. But the alignment buys much less accuracy here than
elsewhere in this library, and that is worth stating rather than claiming the
usual gain: the discontinuity is in the first derivative only and the two
crossing bonds have nearly the same slope, so a uniform grid is wrong by about
2e-6 of a price point against the 35 to 700 times a jump in the value has cost
before. What it does cost is monotone convergence. The uniform grid's error at
24, 48, 96, 192 and 384 panels runs -2.3e-6, +1.6e-8, +7.7e-7, +4.7e-7,
+4.5e-8, so a two-point convergence check on it reports the method diverging.

## Phase 24 — A curve that cannot pass through every quote

- [x] Nelson-Siegel and Svensson instantaneous forwards, with the integral as
      the primitive rather than the average
- [x] A small-argument series for the hump integral, where the direct form
      cancels
- [x] Householder least squares, because the normal equations square a
      condition number this form supplies
- [x] A fit to observed zero rates, exact in the levels for each candidate decay
- [x] A fit to observed bond prices by Gauss-Newton on the analytic Jacobian
- [x] A decay search that ends in a simplex, because coordinate sweeps stop in
      Svensson's valley
- [x] The band of decays that reprice within a tolerance, and the level travel
      across it
- [x] `PRICE` and `YIELD` weighting, with what each costs measured in the
      other's units
- [x] A route into `DiscountCurve`, so everything downstream works unchanged
- [x] A `fit` subcommand that prints the band beside the parameters

### What the phase is for

Every other curve here passes exactly through its inputs. `bootstrap` solves one
pillar per instrument, so the parameter count equals the quote count and the fit
is an identity. For a swap curve that is right. For a government bond curve it
is not: thirty bonds of differing coupon, age and liquidity disagree with one
another, there is no curve that prices all of them, and a construction that
insists on passing through every quote turns the disagreement into shape.

### The integral, not the average

Every textbook writes the zero rate as the average forward, which puts a
`(1 - exp(-x)) / x` in it and a division by zero at the anchor. Discounting does
not want the average; it wants the integral, which is the average times `t` and
has no division in it at all. So the primitive is the integral and the zero rate
is derived from it. The integral is zero at `t = 0` with no special case, the
discount factor is one, and the anchor of every curve stops being a boundary
case. Checked against a Simpson rule on the forward to 1e-13, with the panel
count set from the interval because a fixed count at fifty years is a quadrature
error of 1e-10 — large enough to be mistaken for the closed form's.

The hump integral `1 - (1 + x) exp(-x)` still needs care: it is a difference of
two terms of order `x` whose answer is of order `x**2`, so the direct form loses
about `log10(1 / x)` digits. At `x = 1e-9` the series has eight more of them.

### The optimiser is part of the answer

With the decays fixed, the zero rate is linear in the level parameters, so each
candidate decay costs one least-squares solve and only the one or two decays are
searched. That was the reason to separate them, and it made the search look
easy. It is not. Svensson's objective has a diagonal valley — lengthening one
decay and shortening the other barely moves the curve — and coordinate-wise
golden section stops at the valley wall. On a Svensson curve fitted to **its own
exact zero rates** the sweeps return decays of 1.73 and 5.99 against a truth of
1.6 and 9.0, at a root mean square of 3.2e-05 that reads as a respectable fit.
The objective at the truth is 1e-17. A simplex over the log decays, started from
the same point, finds it.

That is the shape of the trap: the failure was not a crash or an obviously wrong
number, it was a plausible parameter set. Only generating the data from a known
curve exposes it, which is why recovery is a test here and not a demonstration.

### The curve is determined and its parameters are not

So every fit reports the band of decays that reprice the quotes within a stated
tolerance, measured by stepping outward from the optimum and bisecting rather
than read off the search grid. On ten government bonds:

| tolerance | decay band | factor | level travel |
|---|---|---|---|
| a tenth of a basis point | 2.36 to 2.63 | 1.11 | 0.0006 to 0.0022 |
| one basis point | 1.92 to 3.06 | 1.59 | 0.0022 to 0.0069 |
| ten basis points | 0.10 to 10.77 | 104 | 0.028, then 4,700 |

The last row is the one worth reading. Across a band every point of which
reprices the same ten quotes within ten basis points, the level parameter moves
by 0.028 and the slope and hump coefficients move by about 4,700. The long end
is pinned because that is what `b0` is; the shape is not pinned at all, because
a decay going to zero and a slope coefficient going to infinity are the same
curve. Quoting a fitted `b1` as "the slope of the curve" is quoting a number
nobody measured, and the band is reported so that it cannot be done by accident.

The band is per axis, with the other decays held at the optimum. A joint region
would be larger, and reporting the smaller of the two as the uncertainty is the
direction an honest answer errs in.

### What the conditioning costs, measured

Svensson's two humps become the same function as `t1` approaches `t2`, and the
design matrix's condition number says so: 3.1e+04 with the decays a thousandth
apart. The normal equations work at the square of that and lose nine digits.
Recovering a known parameter set, the reflections are wrong by 6.4e-14 and the
normal equations by 6.6e-10 — four orders of magnitude, on a matrix with four
columns, which is why the reflections are used at this size.

The condition number is not monotone in the ratio of the decays, either. It is
3,125 at a ratio of 1.01, falls to 46 at 3.0, and rises again to 239 at 8.0: the
humps coincide at one end and the second hump leaves the quoted range at the
other. A sweep that stopped at one end would conclude the form is fine.

And the ill-conditioning reaches further than accuracy. On a near-singular decay
pair the linear warm start returns level parameters of thousands, discounting
them overflows a double before Gauss-Newton takes a step, and one step later the
Jacobian's entries do the same. Both are caught where they happen and score that
grid point as infeasible, which is what it is.

### Weighting, measured in both directions

Equal weight on price errors is not equal weight on yield errors: a one-year
bond's yield moves its price a fortieth as much as a thirty-year bond's does, so
a price-weighted fit spends its accuracy where the prices are sensitive and
leaves the short end to drift. On the same ten quotes the worst yield error is
3.94 basis points under price weighting and 2.60 under yield weighting, and
almost the whole difference is the one-year point: 3.94 against 1.10.

It is not free, and the figure that says so is the one a one-sided measurement
would leave out. The worst *price* error goes the other way, 0.063 to 0.120 per
100 — yield weighting buys the short end by giving up the long. Both numbers are
in the tests, because the improvement reads as unconditional without the second.

### Svensson against Nelson-Siegel, on the same quotes

Nested, so it cannot fit worse, and it does not: 4.2e-05 against 1.7e-04, four
times better. At a condition number of 1,401 against 23 — sixty times worse. Two
extra parameters bought a quarter of the residual and most of the
identifiability, and which of those matters depends on whether the fitted
parameters are going to be read or only the curve.

## Phase 25 — A contract margined daily, and the measure that leaves it in

- [x] The risk-neutral mean of the short rate, checked against a quadrature of
      the model's own drift rather than against itself
- [x] The mean and variance of the integrated rate, with the variance split into
      what was already uncertain and what happens inside the window
- [x] A small-argument series for the integrated drift, where three terms of
      size `t` sum to one of size `a^2 t^3 / 3`
- [x] All three settlement conventions: a term rate, a rate compounded in
      arrears, and an arithmetic average
- [x] The reference chosen by the convention, because an average lines up with
      the continuous forward and not the simple one
- [x] The adjustment split into the drift piece every convention shares and the
      Jensen piece the average does not have
- [x] The Ho-Lee approximation measured, with the range in which it is safe
      stated as a number and the crossover found by bisection
- [x] A futures strip bootstrapped with and without the adjustment, so the curve
      impact is measured
- [x] A `convexity` subcommand that prints a strip rather than a contract

### What the phase is for

`Future` has taken a `convexity` argument since Phase 1 and refused a negative
one. Nothing computed it except `ho_lee_convexity`, whose docstring claimed that
any one-factor model with the same short-rate volatility agrees with it to first
order. The claim had never been measured, and it is wrong in both directions
inside the range of a single futures strip.

### The error changes sign, so no tolerance makes it safe

The exact three-month adjustment against the Ho-Lee figure, on a flat 4% curve
at a hundred basis points of absolute rate volatility:

| `T1` | `a = 0.01` | `a = 0.03` | `a = 0.3` |
| ---- | ---------- | ---------- | --------- |
| 0.25y | +50.8% | +49.4% | +32.2% |
| 1y    | +19.8% | +17.1% | -13.7% |
| 5y    | +0.6%  | -9.1%  | -72.3% |
| 10y   | -6.4%  | -23.0% | -89.7% |

Two effects pull opposite ways. Ho-Lee's formula is the adjustment to a
*continuously* compounded rate, and the contract settles on a simply compounded
one, so it is missing the Jensen term — in the zero-reversion limit the two
pieces stand in the ratio `1 + T1/L`, which understates by half at a one-year
accrual one year out. And Ho-Lee has no mean reversion in it, so it overstates
wherever the rate is actually reverting. The crossover, bisected rather than read
off the grid above, sits at `T1 = 5.31` years when `a = 0.01`, 2.82 when
`a = 0.03` and 1.39 when `a = 0.1`.

### Three conventions, and the one that is linear

A term rate and a rate compounded in arrears have the same value under the
end-of-period forward measure — the telescoping identity Phase 22 is built on —
and different values under the risk-neutral one. The compounded adjustment is
never the smaller of the two and is barely the larger: 11.952 basis points
against 11.931 for a three-month contract five years out, because the extra path
dependence inside a quarter is worth very little.

The average is a different matter. It is linear in the short rate, so curvature
contributes nothing and its entire adjustment is the drift: 11.285 basis points
at the same point, against the compounded one's drift piece of 11.400 — not
equal, because the compounded contract's drift is passed through the simple
compounding its settlement carries and the average's is not. Its reference is
different too, and that turns out to matter more than its adjustment. The simple
forward over a quarterly window five years out sits 2.01 basis points above the
continuously compounded forward over the same window, where the convexity
adjustment one year out is 0.73. Taking the wrong reference for an averaging
contract is a larger error than ignoring convexity altogether anywhere inside
two years.

### What it does to a curve, rather than to a quote

Twenty quarterly contracts generated from a known flat 4% curve, then rebuilt
from the prices alone. With the adjustment supplied the bootstrap returns the
curve it started from to better than a ten-thousandth of a basis point. With it
left at zero — which is what treating a futures rate as a forward rate does —
the five-year zero comes out 3.99 basis points high, and the error grows
monotonically along the strip: 0.20, 0.74, 1.56, 2.65, 3.99 at one through five
years. The largest single contract adjustment in that strip is 11.6 basis
points, so the curve error is neither the largest adjustment nor the first one;
it is an accumulation, which is why measuring it on one contract would have
been reassuring and wrong.

### A cancellation that hides the whole check

The integrated drift `int (1 - e^-au)^2 du` has the antiderivative
`t - 2 B(t) + (1 - e^-2at) / 2a`: three terms of size `t` whose sum is of size
`a^2 t^3 / 3`. At `a t = 1e-5` that is eleven digits gone, and the zero-reversion
limit the module is checked against is precisely the place where `a t` is small.
Before the series was written the compounded and averaged limits appeared to
converge to the wrong numbers — 0.56 and 0.40 of the limit at one point, 1.03 at
another, non-monotone in `a` — which reads like an algebra error rather than a
conditioning one. The term convention was unaffected and looked fine throughout,
which is what made it convincing.

## Phase 26 — The spread the bond is actually swapped into

- [x] A floating leg described independently of the bond, because in an asset
      swap it is
- [x] The par-par spread, derived from the package's value rather than quoted
      from a formula, so the cancellation it rests on is visible
- [x] The proceeds spread, with the same money and a different notional
- [x] Both in closed form, and the inverse in closed form too, including the
      convention where the price appears in the notional
- [x] The quote split into the bond's coupon against the curve and its distance
      from par
- [x] The residual the textbook cancellation leaves when the leg's rolled
      boundaries and the bond's part company, carried on the result
- [x] A table of leg conventions, which is one amount of money and several
      annuities
- [x] An `assetswap` subcommand, and the structure in the worked example

### What the phase is for

Phase 6 measures a bond against the curve two ways and neither is what a credit
desk transacts on. That one is the asset swap spread: what a buyer receives
over the floating index once the fixed coupons have been handed to a swap
counterparty. It is not a relabelling of the Z-spread, because it answers a
question about a structure rather than about a discounting convention, and the
structure has conventions of its own.

### Both conventions are the same money, and they are not the same number

Writing the package's value at settlement and setting it to zero gives
`(curve price - market price) / (100 * annuity)` for a par-par swap and the
same numerator over `price * annuity` for a proceeds one. So the two differ by
exactly `100 / dirty price`, verified here to a relative 1e-15 rather than
asserted. A bond at 80 quotes **478.4bp** on the proceeds convention against
**391.8bp** par-par — 22.1% wider on the same bond, the same curve and the same
day. At 120 it is 18.0% narrower. They coincide at exactly one price, a dirty
price of par, where the distance-from-par component of the quote is zero.

### Exactly affine in the price, where the Z-spread is convex

Every price enters the par-par spread once, so the spread is affine in it with
slope `-1/(100 * annuity)`; as a second difference that is zero to 2.8e-15
basis points per squared price point. The Z-spread's second difference over the
same bond is 0.222 at a price of 80, 0.135 at 100 and 0.091 at 120.

Different shapes means **neither bounds the other**. On a 4% twelve-year bond
the two agree at exactly two prices — 104.661, and 116.435 where both are zero
because the bond is on the curve — and the gap has a different sign on either
side: 61.5bp below the Z-spread at a price of 80, 1.9bp above it at 110.

### It is not a credit spread, and the size of that is measurable

Five bonds on the same curve with the same maturity and the **same Z-spread**,
differing only in coupon:

| coupon | price | asset swap |
|---|---|---|
| 1% | 80.94 | 86.8bp |
| 2% | 89.63 | 91.6bp |
| 4% | 107.02 | 101.2bp |
| 6% | 124.41 | 110.9bp |
| 8% | 141.80 | 120.5bp |

33.7bp of dispersion across bonds that are by construction equally risky,
monotone in the coupon, and widening with the level: 65.2bp at a Z-spread of
200bp and 94.8bp at 300bp.

### The leg's convention is worth basis points, and nobody writes it down

The structure's value does not depend on the leg's frequency or day count at
all — the leg telescopes — so every convention amortises the same money and
differs only in the annuity it divides by. On the 4% bond at 90: 284.25bp
quarterly ACT/360, 285.04bp semi-annual, 286.63bp annual, 288.20bp quarterly
ACT/365F, 289.13bp semi-annual 30/360. A range of 4.87bp on a 284bp quote.

### Where the textbook formula is exact, and where it is not

The cancellation assumes the leg accrues from settlement to the bond's own
redemption payment. When it does, the residual is 3.6e-15. When it does not:

- one holiday in the leg's calendar that is not in the bond's, landing on the
  redemption payment — residual 0.0073 price points, **0.08bp** of spread;
- a leg struck to start six months forward — residual -0.120, **1.37bp**.

Under a mismatch the `100 / price` relation between the conventions also stops
holding exactly, 1.0882953 against 1.0882709 in the holiday case. Both numbers
are known only because the residual is computed rather than assumed away.

## Phase 27 — The command line explains itself

- [x] Help text on every option, not just the ones whose meaning is obvious
      from the flag name
- [x] Where the setting materially moves the answer, the text says which way:
      the asset swap's leg basis is worth over a per cent, the lattice
      volatility is the whole of the option value, Svensson trades long-end
      flexibility for identifiability
- [x] A parametrised sweep that renders `--help` for the root parser and every
      subcommand, since a help string is expanded only when it is displayed and
      nothing exercised that path
- [x] Commands enumerated by walking the parser, recursively, rather than listed
      by hand — the list is what goes stale
- [x] A completeness check that every argument carries help at all
- [x] Both guards verified against the regressions they exist for
- [x] The same sweep in CI against the built wheel, so a help string that fails
      to render cannot reach a release

## Phase 28 — A contract marked from inside its own schedule

Everything before this prices an instrument from the day it starts. A credit
default swap is never looked at on that day: the standard contract rolls on the
IMM dates and is marked every day in between, so the valuation date sits inside
a premium period that has partly accrued and not yet paid. That was the one
state `tenor.credit` could not price — `protection_leg` opened with a year
fraction that refuses a date in the past, and the `max(start, 0.0)` on the next
line was written for exactly this case and could never be reached.

- [x] A signed time from the valuation date, negative into the past, with the
      asymmetry of the thirty-day conventions stated rather than assumed away
- [x] The premium leg restricted to the periods that have not paid, tested on
      the payment date and not the accrual end, so a payment lag does not
      discard a coupon still owed
- [x] The protection leg integrated from the valuation date or the effective
      date, whichever is later, which makes the existing clamp reachable in
      both directions
- [x] The whole of the current period's coupon paid at the next payment date,
      since the contract does not pro-rate it
- [x] The accrual owed on a default measured from the period's own start while
      the integration clamps to the remaining stub — the two clamps separated,
      because clamping both is the mistake
- [x] The gap between the two origins derived as an exact product rather than
      bounded as a residual: the elapsed accrual times the discounted chance of
      defaulting inside the stub
- [x] Where that convention is worth anything, measured across the surface:
      0.0005bp of par spread at 57bp, 18.3bp at 4826bp
- [x] The accrued premium as the market quotes it, and the settlement split
      into principal and accrued as a split of one amount
- [x] The same slice of coupon valued the way the rest of the leg is valued,
      so the gap between the quoted convention and its worth is reported
      rather than left for the reader to assume is zero
- [x] A matured contract worth nothing rather than an error, and a fully
      settled one refused by name rather than blamed on the credit
- [x] The premium leg pinned against a midpoint rule that shares none of the
      closed form's algebra, with the grid chosen by measuring convergence and
      both halves of the tolerance asserted
- [x] Eight ways of breaking the conventions, each confirmed to fail the suite
- [x] One contract marked from the command line against the curve it strips,
      exercised over the wire with the inputs it takes and three it refuses

### The two vacuous assertions this phase found in its own gate

Adding a section to the worked example meant updating the count the README
states, which is pinned — and the pin read `f"all {n}" in README or "eight" in
README`. The second disjunct is true of any README containing the word eight,
so the check had stopped being able to fail. The bound check beside it was the
same string or-ed with itself. Both now read the document back and compare it
to what the code produced, and the first of them caught a row quoting an
observed value without stating the bound it is gated at.

## Phase 29 — A price is a price on a date

`risky_bond_price` has taken a `settlement` argument since it was written, and
for any value but its default it returned a present value today where the rest
of the package returns a price on the settlement date. Every term carried a
discount factor and a survival probability from the curve's reference date and
nothing divided them back out. The default is the only value anything passes,
so every test of the function was reading the one settlement where both factors
are one.

- [x] The result divided by the discount factor and the survival probability to
      the settlement date, which makes it the quantity
      `Bond.price_from_curve` returns and the one this package means by a price
- [x] The survival half as well as the discounting half: a forward price is for
      a bond you only own if it has not already defaulted
- [x] The default path bit-identical, asserted rather than assumed
- [x] The cross-module identity that would have caught this, pinned at four
      settlements: at no hazard and no recovery a risky bond is a riskless one,
      so its forward price is the one the bond machinery returns
- [x] The two halves of the division pinned separately, by switching off the
      hazard and the rate in turn, since one division fixes both and a test on
      the product cannot say which factor was missing
- [x] The two halves shown to be different sizes, so the pair is not one number
      read twice: 6.192% against 10.532% two years out at a 5% hazard
- [x] The recovery leg's conditioning checked against a midpoint rule
- [x] A settlement before the curve's reference refused with a message about
      the settlement rather than about a year fraction
- [x] Six ways of getting the division wrong, each confirmed to fail the suite
- [x] The rest of the package swept for the same class of error, since a
      convention is rarely wrong in one place. `spread.discounted_with_spread`
      and both of `lattice`'s calibration paths already divide by the
      settlement date's discount factor, and `horizon` and `lattice`'s span
      arithmetic works in differences where it cancels. `risky_bond_price` was
      the only site that did not, which is worth recording: the claim is that
      the convention is now uniform, not that one function was fixed

### What the gate caught that the suite did not

The cross-module identity was published as an exact zero, because that is what
it printed. It is not an exact zero. The two routes to a forward price are the
same quantity and not the same arithmetic: one divides each flow by the
settlement discount factor and sums, the other sums and divides once, and
floating point does not preserve summation order. The residue is 1.4e-14 on
CPython 3.11 and exactly zero on 3.12 and 3.13, so the row as written was a
claim about an interpreter rather than about the library.

CI failed it on 3.11, which is the only version the worked example runs on, and
the figure is now published as a bound. The two rows beside it stay exact
because they are exact: one compares two runs of the identical code path, and
the other subtracts a number from itself after adding back what was taken off.

Worth stating as a gap rather than fixing here: the worked example runs on one
interpreter while the suite runs on four, so a figure that is reproducible on
3.11 and not elsewhere would still get through.

## Phase 30 — A bad date says which option it came from

Phase 27 made every option's help text say what the option means. The errors
did not keep up. Forty-two places read a date as
`date.fromisoformat(arguments.something)`, and what reached the user was the
standard library's `Invalid isoformat string: 'next-march'` — the value, and
nothing about where it came from. Several commands take four or five dates, so
that told a user who had mistyped one of `--expiry`, `--effective` and
`--swap-maturity` only that one of them was wrong.

- [x] One helper that reads a named option as a date and names it when the
      value is not one, deriving the attribute from the option the way argparse
      does rather than carrying a second mapping
- [x] Applied at all forty-two sites, so the claim is that the behaviour is
      uniform and not that it improved where somebody happened to look
- [x] A static check that nothing reads a date out of the namespace without
      going through the helper, which is what "all forty-two" means
- [x] The option name in every message checked against the parser, since that
      string is the part that goes stale: renaming an option would otherwise
      leave a message naming one that no longer exists
- [x] The date options enumerated from the source rather than listed here, and
      a guard that the enumeration found them, so the sweep cannot pass by
      sweeping nothing
- [x] The transparent case asserted too — a good date goes through unmentioned
      — since a sweep of error messages passes handsomely on a parser that
      rejects everything
- [x] Four ways of breaking it, each confirmed to fail the suite: a site naming
      an option that does not exist, a site bypassing the helper, a message
      that stops naming the option, and a helper that swallows a bad date

## Phase 31 — Options nobody has chosen

- [x] A gate over the source, parsed rather than grepped: every defaulted
      parameter of every public function, and every defaulted field of a type
      the package does not itself return, has to be supplied somewhere outside
      the file that declares it
- [x] The result rule made transitive, because a type handed back inside
      something handed back is handed back too — a stripped curve's caplet
      buckets are never a return annotation of their own
- [x] Supply counted positionally as well as by keyword, since in Python those
      are the same choice, and no exemption mechanism
- [x] The forward difference keeps its window centred on the time asked about
      instead of clamping its two ends independently, which moved the midpoint
      by up to half the bump and turned a second-order error into a first-order
      one — twenty-five basis points on the bundled curve
- [x] A non-positive bump refused, rather than reported as a time that is not
      on the curve
- [x] The bracket tested for a sign change before a widening is spent on it, so
      a zero budget stops refusing an interval that already contains the root
      while printing the two opposite-signed values that contradict it
- [x] The widening's reach measured against roots on the powers of ten: the
      span is multiplied by one plus the growth each attempt, so sixty attempts
      at 1.6 cover twenty-five orders of magnitude and not the ten claimed
- [x] The flat leg a basis quote falls back to chosen, and checked against the
      tenor written on the line beating it
- [x] The front page's suite size checked wherever it is stated, not only where
      it is stated first: the page says it twice and the second figure had
      drifted a quarter low behind a guard that stopped at the first match

## Phase 32 — The surface is what the modules say it is

- [x] `bermudan` re-exported from the package root, which it never was: a
      trinomial tree, coterminal Europeans and `bermudan_swaption`, ten names in
      the module's own `__all__`, none of them reachable as `tenor.<name>`
- [x] Seven more names a module declares public and the root did not carry —
      `cms.Fixing`, `cms.Smile`, `g2.bond_option`, `horizon.IDENTITY_TOLERANCE`,
      `multicurve.DualValuation`, `risk.Valuation`, `risk.nearest_bucket` — four
      of them type aliases, which is the worst kind to lose
- [x] The surface recomputed from the modules rather than compared against a
      second hand-kept list, with a module's own `__all__` as the authority so
      the judgement about what is public stays beside the code it is about
- [x] A module absent from the root entirely reported as the module, not as its
      names one at a time
- [x] An `__all__` entry that is not an attribute of the package refused, since
      a rename that updates the import and not the list only fails for somebody
      doing `import *`
- [x] The set of modules carrying no `__all__` pinned in both directions, so a
      new module arriving without one is a decision rather than a silent
      exemption from every check above
- [x] Both roadmap items claiming a first release on the index is still pending
      resolved: `tenor-curves` 0.1.0 has been on the index since the release
      went out, and one of the two was filed under the overnight-rates phase,
      which has nothing to do with publishing

### Why the suite could not see any of this

Every test file here imports submodules directly — `from tenor.bermudan import
...` — which is the right style for a test and exactly the style that cannot
see a missing re-export. The module is exercised in full; the surface it is
absent from is never touched. The command line reached it too, through its own
`bermudan` subcommand. The only caller the omission stopped was one following
the package's own convention, that public names live at the root, which is the
convention the other twenty-nine modules keep.

That is the general shape worth remembering: a gap between two things, each of
which is tested on its own. Neither test is wrong and neither can see it.

### What is still not asserted

Twenty-four names reach the root without appearing in any module's `__all__`.
`floating` and `inflation` declare none at all, and a handful of constants
elsewhere were never added to theirs. The containment is asserted; the equality
is not, because asserting it would mean deciding here which of those
twenty-four are public — the judgement this phase just moved out of the gate
and into the modules. Closing it means giving those two modules an `__all__`
and completing the others, after which the equality replaces the containment.

*Closed by the phase below, which found the judgement was not needed: in every
module concerned the public definitions were already exactly what `__init__`
imports.*

## Phase 33 — A percentage of which quantity

- [x] A tenth worked-example section for the Bermudan, so the four figures the
      front page quoted are produced by the gate that runs in CI rather than
      copied into the document once
- [x] The reference taken from `tenor.hullwhite` — the co-terminal Europeans by
      Jamshidian's decomposition, which shares no code with backward induction —
      rather than from arithmetic restated in the example
- [x] `price - best_european == switch_value` deliberately not published: it
      holds to the last bit because the switch value is defined as the
      difference, and an identity that cannot fail is not evidence
- [x] The one-date reduction published as the worst of four meshes rather than
      as a convergence rate, because the residual is not monotone in the mesh —
      8.2e-5 at 96 steps a year and 1.2e-4 at 192, the exercise boundary not
      sitting on a node
- [x] The inline comment's denominator named: it read "29.4% of it" below a
      line ending in `best_european` and two below one ending in `price`, and
      against the price the share is 22.7% — right figure, unnamed denominator,
      6.7 percentage points between the two readings
- [x] The share quoted as the band it is: 29.395%, 29.364%, 29.310% and 29.313%
      at 24, 48, 96 and 192 steps a year, with both ends enforced rather than a
      tolerance drawn around the default mesh's answer
- [x] The four rendered percentages pinned as well as the fractions, since the
      example prints fractions and the prose renders percentages, which is a
      second place the number can be wrong and the first place a reader looks

### The check that was satisfied by the rest of the page

The first version of the gate asserted that `29.4% of the best European`
appeared in the README. It does — in the paragraph below the example, which was
added in the same change. So reverting the comment to the exact defect the test
was written for left it green.

A figure quoted outside a table has to be pinned to the element that renders
it, not searched for across the document, and a value and the quantity it is a
share of belong in one string so that their order is part of the claim. The
assertion is now the whole comment line.

Worth keeping in mind for the two tests here that read the worked example's
output: a figure that stops reproducing fails them as a fixture *error* rather
than a failure, because the fixture is what asserts the example exited zero.
Both are red; only one says FAILED.

## Phase 34 — A declaration, not a curated list

- [x] `__all__` for `floating` and `inflation`, which carried none and were
      therefore exempt from every check the previous phase added
- [x] Five names a module defines and had forgotten to declare: `cms.RatePayoff`,
      whose siblings `OptionPayoff` and `PowerPayoff` were declared;
      `futures.DEFAULT_DIGITS` and `DEFAULT_NOTIONAL_COUPON`;
      `parametric.GRID_POINTS` and `SERIES_LIMIT`
- [x] The root asserted to be exactly the union of the modules' declarations
      plus `__version__`, so a name the root offers and no module claims fails
      as well as the other way round
- [x] A module's `__all__` required to contain every public name the module
      defines, which catches the next omission at the module instead of letting
      it travel to the root
- [x] A name declared but not defined treated as a re-export, with the one case
      in the package pinned: `curve` re-exports `rates.BadRate`, imports it and
      never raises it, so the entry's only effect is a second import path to a
      name already at the root
- [x] The probe reading source with `ast` rather than attributes, and tested
      against source written for it rather than only against the package

### Why none of this needed a judgement

The previous phase stopped at containment on purpose: asserting the equality
meant deciding, in the gate, which of twenty-four names were public. Measuring
them answered it instead. In every module concerned the public top-level
definitions were **exactly** what `src/tenor/__init__.py` already imports, so
each `__all__` records the surface the package has been shipping. The gate got
stronger without anybody's opinion entering it.

### Why the probe reads source and not attributes

The obvious implementation asks the imported module which attributes it defines
rather than imports, and the usual test for that is `obj.__module__`. A bare
`int`, `float` or `str` does not have one. Four of the five forgotten names —
`DEFAULT_DIGITS`, `DEFAULT_NOTIONAL_COUPON`, `GRID_POINTS`, `SERIES_LIMIT` —
are bare numbers, so the attribute sweep is blind to exactly the cases this
phase was written for.

Three of the probe's branches are the only ones `src/tenor` exercises: plain
functions, classes and plain assignments. No module here declares an `async
def` or an annotated assignment at the top level, and none assigns two names in
one statement, so those paths were carried by reading rather than by running.
They are now run against a source string written for the purpose, with the
exclusions asserted as well as the inclusions — a probe that counted imports
would report every module as failing to declare `math`, and one that missed
`__all__` itself would report every module as failing to declare its own
declaration.

## Phase 35 — The release the front page still denied

Phase 32 resolved two roadmap items that still claimed the first release was
pending. The README's Installing section said the same thing — "Not on the
package index yet" — and was not reached, because nothing compared the two.

- [x] The Installing section saying the package is on the index, with
      installing from `main` kept for work merged since the last release
- [x] Phase 8's release item pinned as checked, since a published version is
      permanent, and the Installing section held to agreeing with it
- [x] The section read alone, up to the next heading, so the same words further
      down the page are not a claim
- [x] The note's old wording matched across a blockquote line break, which the
      first version of the pattern could not do
- [x] The reference probe skipping only a heading's own number, so a phase
      named in a heading's title is still held to pointing backwards

## Phase 36 — A model of the kind the calculation is written for

`HullWhite` and `G2` are both exported from the root and both carry an `a` and a
`sigma`. Nothing checked which one a function was handed, so a two-factor model
passed to a one-factor calculation did whatever the first attribute it read
allowed. `risk_neutral_drift`, `short_rate_level` and `build_tree` answered as
Hull-White with the second factor dropped. Six more failed on an attribute the
`G2` lacks, or with `'float' object is not callable`, because `G2.b` is a field
where `HullWhite.b` is a method.

- [x] Every public function that takes a Hull-White model refusing anything
      else with `BadModel`, naming itself and what it was given, before reading
      an attribute — fifteen across `hullwhite`, `convexity` and `bermudan`
- [x] The same for the seven `g2` functions, given a `HullWhite`
- [x] The functions found by the annotation on their `model` parameter rather
      than listed, so a new one is checked as soon as it exists
- [x] Called with `None` for every other argument, so a guard placed after the
      first read fails the test rather than passing it
- [x] The three that used to answer, called with real arguments, and the whole
      file run against the previous source first: 28 of 30 fail there, and the
      two that pass are the probe's own tests

The command line constructs the model itself and always builds the right one.

## Phase 37 — What the package does not do

The front page listed what is built and nowhere what is not. The gaps were
surveyed for absences with an entry point to call; the package's many
deliberate refusals are documented where they apply and were left off.

- [x] A known-gaps section: the Bermudan tree is one-factor, G2++ prices no
      swaption, no holiday calendar is bundled, inflation projects at one rate
- [x] One predicate per line in `tests/test_known_gaps.py`: a Bermudan priced
      under Hull-White and refused under G2++, the `g2` declaration pinned,
      every `Calendar` instance in every module scanned rather than names
      searched, and the projected index's annualised growth measured month by
      month
- [x] The page and the predicates held to the same lines in the same order,
      the section to ending at the heading after it, and no bold lead allowed
      to wrap a line, which the bullet reader cannot see across
- [x] Nine breaks caught, one of them only after it was redone

### The break that was not one

The first way of simulating a two-factor Bermudan arriving was to delete
`bermudan_swaption`'s own model check, and the gate stayed green. Not a miss:
the functions it calls refuse a `G2` too, since phase 36, so the input still
never priced. A feature arriving means the call returning a price, and the
break that does that — the model converted rather than refused — is caught.

The wrap rule came from shortfall, whose first draft of the same list had a
lead broken across two lines; the page reader saw one gap fewer and the
same-lines check was the only thing that noticed.

## Phase 38 — One public name, one type

`risk` and `parametric` both declared a public `Weighting`. In `risk` it was
the shift shape, `Callable[[float], float]`, that `level`, `slope`,
`curvature`, `tent_weights`, `shifted_by` and `shape_duration` are written in;
in `parametric` it was the enum `fit_bonds` takes. The root bound the enum, so
`tenor.level()` was annotated as returning a `tenor.Weighting` that was not
what it returned.

- [x] `risk`'s alias renamed `ShiftShape` and exported from the root, so each
      public name means one thing and the shift functions' type can be named
      without reaching into `tenor.risk`
- [x] A surface check that two modules declaring one name bind the same
      object, compared by identity; `BadRate`, re-exported by `curve`, passes
- [x] `tests/test_signatures.py`: every package class and every package alias
      that a reachable signature or root-class field is written in is bound at
      the root, by identity, walking into a callback's parameter list
- [x] Six breaks caught, each confirmed applied, and the tree restored
      byte-identical

### Why the name checks passed

Every surface check before this one compared names, and the root's `__all__`
is a set of strings, so the two declarations collapsed into one entry. Asking
whether the root binds the object each module declared is the question none of
them asked.

The alias check resolves each name an annotation spells in the globals of the
module that wrote it. Matching alias names instead, as the first version of
this probe did, reports `CurveFit`'s `weighting` field: that field is written
with `parametric`'s enum, which the root binds, and a name match cannot tell it
from `risk`'s alias.

## Phase 39 — A swaption under two factors

`g2` priced caplets, caps and zero-coupon bond options, and the known-gaps list
said so: the one European swaption pricer was Hull-White's. That left the
two-factor model without the instrument that identifies its driver
correlation, which phase 17's identification table had shown a cap cannot do.

- [x] `g2_swaption` and `G2Swaption`: one factor in closed form given the
      other, integrated over the other, beside a plane integral of the payoff
      itself; `price` prefers the first and `gap` reports the difference
- [x] `forward_factor_means`, the two means under the expiry-forward measure,
      checked by repricing every bond on the curve as a lognormal moment
- [x] The swaption's bond built by one model-free function that Hull-White's
      `swaption_price` now calls too, so the two models read the same dates
- [x] The exercise boundary located by Descartes' rule of signs for sums of
      exponentials, so a mid-curve swap's negative notional flow still has one
      crossing and both routes price it; more than one sign change is refused
      as unknown rather than guessed
- [x] With equal speeds, prices equal Hull-White's to 1e-12 (measured 3e-15);
      with either volatility at zero, Hull-White in the factor that is left,
      which is the only case that conditions on the other factor
- [x] A one-flow bond equals `bond_option`'s closed form and a payer less a
      receiver is the forward swap, spot and mid-curve, to 1e-14
- [x] Seven calibrations holding one cap to rounding put a swaption on the same
      dates anywhere from 0.00833 to 0.01967
- [x] The known-gaps line for G2++ swaptions removed with its predicate
- [x] Six breaks caught, each confirmed applied, and the tree restored
      byte-identical

### The kink nobody split

The plane route was written first with Hull-White's rule for a bond with a
negative flow: no panel edge at the exercise boundary, because a mid-curve
bond was not known to have just one. Against its own mesh-converged value it
was 8.8e-05 out, and Hull-White's shipped `swaption_price` on the same
mid-curve option, which uses that rule, was 2.0e-04 out. Counting the sign
changes settles how many crossings there can be, and with the crossing as an
edge the two G2 routes agree on mid-curve options to 3e-14. Hull-White's
quadrature still integrates across the kink.

## Phase 40 — The kink in Hull-White's mid-curve integral

Phase 39 found it: Hull-White's quadrature put the exercise boundary on a
panel edge only for a monotone bond, and a mid-curve swaption's bond pays the
notional away at the swap's start, so its kink was integrated across. On the
test curve the 6% mid-curve payer was 2.2e-03 relative out and the 3.8% one
1.1e-04, and quadrupling the mesh moved both.

- [x] `_crossing` moved from `g2` to `hullwhite`, beside the quadrature that
      now uses it, so neither module imports the other in a circle
- [x] Hull-White's quadrature adds the crossing as an edge for any bond with
      one sign change, monotone or not; spot-start prices still take the
      Jamshidian boundary and do not move
- [x] A mid-curve price at the shipped mesh equals its price at four times the
      mesh to 1e-12, payer and receiver at three strikes; all six failed
      before the fix
- [x] G2++ with equal speeds equals Hull-White on mid-curve swaptions to
      1e-12, a cross-model check that the old rule missed by up to 2e-4
- [x] No published figure moved: the evidence gate and the worked example
      price no mid-curve option

## Phase 41 — The column that moves

`tenor g2 --identify` printed seven fits that hold one cap to rounding and
ended by saying that identifying the driver correlation needs an instrument
the module did not have. Phase 39 built it, and the command did not use it.

- [x] `tenor g2` prices the co-terminal swaption beside the cap, both routes
      and their gap, checked against `g2_swaption` called directly
- [x] Every `--identify` row carries that swaption under the row's own fit
- [x] A payer beside a cap and a receiver beside a floor; a cap fixing on the
      valuation date still prices and says why there is no swaption
- [x] Section 11 of the worked example: G2++ at equal speeds against
      Hull-White over twelve spot-start and mid-curve swaptions, worst
      3.7e-15, and the seven fits on the humped test curve, cap spread
      7.1e-15 and the payer from 0.008325 to 0.01967, rising at every step
- [x] Two evidence rows, two bounded figures, two quoted figures and one
      exact count added to the gate; eight breaks caught, four of the CLI
      wiring and four of the gate, two of those as fixture errors

## Phase 42 — The correlation, fitted

The module said caps calibrate volatility and swaptions calibrate
correlation, and phase 41 printed both columns side by side, but nothing
solved for `rho`.

- [x] `fit_correlation` and `CorrelationFit`: every trial `rho` paired with
      the fast volatility that reprices the cap, and `rho` solved so that the
      swaption reprices too; round trips recover `rho` to 1.1e-13 and `sigma`
      to 3.2e-16
- [x] The slope of the premium in `rho` along the cap-fitted ridge, reported
      at the answer and tested by what it claims: nudge the premium by 1e-6,
      refit, and `rho` moves by the nudge over the slope to 1%
- [x] A negative correlation identified far better than a positive one:
      0.0207 per unit of `rho` at -0.8 against 0.000404 at 0.6
- [x] The scan counts its crossings, takes a premium that lands exactly on a
      scanned correlation, skips correlations where the cap cannot be reached,
      and refuses a premium no fit attains with the range the fits do attain
- [x] `tenor g2 --premium`: the identification table's swaption at
      `rho = -0.6`, handed back as a premium, fits -0.6 to 1e-9 under two
      model-time bases
- [x] Eight breaks tried and five caught at first. Of the three missed, a
      one-sided slope is caught by the test below and a dropped model-time
      basis by a round trip under a second basis; a dropped accrual list is a
      no-op for every cap the command builds, whose accruals are the gaps
      between its payment times

### The break that passed for the wrong reason

A slope computed from one side of the answer is half the slope, everywhere.
The first test compared slopes with one another and checked their sign, and a
uniform factor of two keeps every ordering and every sign, so it passed. The
test that replaced it does what the slope is documented to mean.

## Phase 43 — The end of the correlations a cap can reach

Phase 42's scan skipped a correlation at which the cap could not be reached,
and no test ran that path: every fit in the suite used a cap that every
correlation reaches. A cap below the slow factor's own price is reachable only
up to a correlation that lies between two nodes, and the scan refused the model
`sigma = 0.012, rho = -0.7` with "no correlation reaches", although it reprices
both quotes on the branch the function searches.

- [x] The end of each run of reachable correlations located by bisection and
      scanned as a point of its own, so a root between the last reachable node
      and that end is bracketed; the model above comes back with `rho` to
      4e-15 and `sigma` to 3.5e-16
- [x] No bracket spans a correlation at which the cap cannot be reached
- [x] The slope at an answer closer to the end than its step is taken on one
      side, instead of asking for a fit beyond the end
- [x] The refusal says the upper branch was searched, and names the lower
      branch only when the cap is below the slow factor's price; a lower-branch
      model, `sigma = 0.004, rho = -0.9`, reprices both quotes and is refused
      with that message, where the old one said no correlation fits
- [x] Four of the five new tests fail against the old scan (the fifth asserts
      the fixture, and holds either way), and restoring the centred slope alone
      is caught by the slope test

## Phase 44 — A seasonal pattern over the projected index

Past the published history the reference index grew at one annual rate, so
every month of a projected year rose by the same amount. A price index does
not, and a linker indexed three months back carries the season of the months
it references, which moves money between payment dates.

- [x] `Seasonality`: twelve monthly log adjustments, January first, refused
      unless they sum to zero within 1e-12, so a pattern moves when in the year
      the index rises and never how much over a year; `centred` for a pattern
      that means to be centred
- [x] `Seasonality.estimate`: month-on-month log changes averaged per calendar
      month, then centred, recovering a pattern from a history built from it to
      1e-14 at 13, 19 and 96 months and three starting months; `years=` keeps
      only the most recent changes
- [x] `ReferenceIndex.projected(..., seasonality=)`, read through the index's
      own lag and interpolation and scaled to one at the anchor; any two dates
      a year apart on the same day of a month of the same length grow at the
      flat rate to 1e-14
- [x] The pattern lands on the reference month at lags of three and eight
      months, and a monthly index steps once a month under it too
- [x] A held-out year is reproduced to 1e-14 when the series has no trend,
      against a flat path that misses by 1% to 2%; with a 2.5% trend the
      residual stays under 3e-4 and is the flat path's ACT/365 compounding
- [x] The same argument on `redemption_ratio`, `nominal_cashflows`,
      `nominal_price_from_curve`, `implied_inflation_from_price` and
      `index_accretion`, and `tenor linker --seasonal`; published flows and the
      published share of the accretion do not move under it
- [x] The known-gaps line now names what is still missing, a forward-implied
      path, and its predicate measures every year of a seasonal projection
      growing at the one rate it was given

## Phase 45 — An inflation curve

Phase 44 shaped a projected year and left its annual rate the same for every
year, so breakeven quotes at several maturities could not become one path.
That was the last inflation line in the known gaps.

- [x] `InflationCurve`: zero-coupon inflation rates by horizon, in ACT/365
      years from the projection's anchor; horizons strictly increasing and
      positive, rates above -100%, at least one pillar
- [x] Cumulative log growth interpolated linearly, so every pillar reprices
      to 1e-14 and the forward rate is flat between pillars to 1e-11; the
      linear-zero alternative written out in a test, whose one-year forwards
      between two pillars spread by more than a basis point
- [x] Refused past the last pillar and before the anchor, through
      `projected` and through a linker that matures beyond the curve
- [x] `projected`, `redemption_ratio`, `nominal_cashflows`,
      `nominal_price_from_curve` and `index_accretion` take a curve wherever
      they took a rate; a one-pillar curve is the flat projection to 1e-14,
      and each projected year grows at the curve's own forward
- [x] A seasonal pattern still cancels over a year on a curved path
- [x] `tenor linker --inflation-curve YEARS:RATE,...`, exclusive with
      `--projection`; a malformed curve is a usage error naming the option
- [x] The known-gaps line on inflation is removed, its predicate failing on
      the new signature as it was written to

## Phase 46 — The years a calendar is true for

A calendar was a set of dates with no record of which years they were loaded
for, so a date past the last loaded year answered as an ordinary weekday. The
module's own error message named holidays loaded for the wrong year as the
usual misconfiguration, and nothing caught it before it was a wrong date.

- [x] `Calendar.span`: the first and last dates, inclusive, that its holidays
      are complete for; `None` claims nothing and answers for every date, so
      every calendar built before this behaves exactly as it did
- [x] `is_business_day` refuses a date outside the span and names the span it
      holds, so rolling, business-day counts and a whole schedule refuse with it
- [x] A span ending before it starts is refused, and so is a holiday outside
      the span it is said to complete
- [x] `joined` covers only the overlap of two spans, drops holidays outside
      it, and refuses two calendars with no common date
- [x] `calendar_from(..., span=...)`

## Phase 47 — Two calendars, bundled

Every euro and dollar schedule needed its caller to type holidays in by hand,
and that was the remaining calendar line in the known gaps. Both calendars are
rules rather than lists, so they are generated, for the years asked for, and
carry the span from phase 46.

- [x] `easter_sunday`: the anonymous Gregorian computus, checked on eleven
      known dates including the earliest and latest possible, a Sunday
      between 22 March and 25 April in every year from 1583 to 4099, and equal
      to Knuth's epact method in every one of those years
- [x] `target(first, last)` and `target_holidays(year)`: the six closing days
      from 2000, and 1999 and 2001 as TARGET actually closed them
- [x] `federal_reserve(first, last)` and `federal_reserve_holidays(year)`: the
      eleven federal holidays, Juneteenth from 2022, a Sunday holiday moved to
      Monday and a Saturday one not observed
- [x] Years before the rules are complete, years in the wrong order, and a
      last year a date cannot roll past, all refused
- [x] Every closing day equal to QuantLib's, 1999 to 2198 for TARGET and 1986
      to 2198 for the Federal Reserve, from lists committed under `tests/data`
- [x] The known-gaps line on calendars removed. Its predicate scanned the
      package for calendar instances, and calendars built by a function are not
      instances until called, so it went on passing with both calendars in
      place; the line came out by hand

## Phase 48 — The calendars from the command line

Phase 47's calendars could only be reached from Python, and a calendar is the
thing most often looked up without writing code.

- [x] `tenor holidays CALENDAR... --first YEAR [--last YEAR]`: every closing
      weekday, with the calendar that closes it; two calendars are joined
- [x] `--adjust DATE --rolling NAME`: whether the date is open and where it
      rolls, on the joined calendar
- [x] A year before a calendar's rules, a date or a roll outside the years
      built, a date that is not one, years in the wrong order and the same
      calendar twice are each an error naming the problem, exit status 2
- [x] The README's example is compared line by line with the command's
      output, its count of date options with the parser's, and its claim
      about which commands take no curve with the parser's reference dates

## Phase 49 — FX spot on a settlement calendar

`tenor fx` took spot from `--spot-date`, or used the reference date, and rolled
its basis swap on weekends alone. FX spot is where a joint calendar matters
most, and phase 47's calendars made one available.

- [x] `tenor fx --calendar NAME...`: spot two business days after the
      reference date on the joined calendar unless `--spot-date` is given; the
      calendar built from the reference year to a year past the last date
- [x] A given spot date or forward date on a closed day refused, naming the
      date modified following would move it to
- [x] The basis swap rolls on the calendar; a payment date on Thanksgiving 2026
      moves the par spread, where a weekends-only schedule leaves it exactly
      equal
- [x] Without `--calendar` every output is unchanged except for a new
      `calendar: weekends` line; the computed spot prices exactly as the same
      spot given by hand


## Phase 50 — Bermudan swaptions under two factors

Phase 19's Bermudan pricer took a Hull-White model and refused phase 39's
`G2`, so the swap rates at a Bermudan's exercise dates were as correlated as
one factor makes them. It was the last line on the README's known-gaps list.

- [x] `build_g2_tree`: one axis per factor, each built as the one-factor tree
      is, from the exact Ornstein-Uhlenbeck moments with each node branching
      around its own conditional mean, on the same time grid
- [x] Each axis capped at the narrowest width where the branch back from the
      edge is still positive, `(1 - J (1 - q))**2 <= 1 - v` on every step, so
      the moments stay exact at the cap; one node narrower is shown to fail
- [x] The joint branch is the product of the two branches mixed with their
      comonotone or antimonotone coupling, which keeps both margins, cannot go
      negative, and reaches the conditional covariance exactly when the
      margins allow it
- [x] Where they do not -- two branches whose residual drifts are half a
      spacing apart cannot be correlated beyond 0.625 -- the extreme coupling
      is used and `shortfall` and `shortfall_mass` say how far and on how much
      mass: 0.38% of a step's mass at `rho = -0.7`, 24 steps a year
- [x] Forward induction fits one shift per step; every grid zero reprices
      inside 1e-14
- [x] `g2_bermudan_swaption` and `g2_coterminal_europeans`, taking the same
      `BermudanSwaption` as the one-factor pricer; the Europeans come from the
      integrals behind `g2_swaption`
- [x] Either volatility at zero reproduces `bermudan_swaption` to 1e-13
      relative, payer and receiver, flat and sloped curves
- [x] One exercise date inside 5e-5 of notional of the closed-form European
      over 16 to 24 steps a year, at `rho` of -0.7, 0 and 0.7; worst measured
      4.6e-5 over 16 to 28 steps on three curves
- [x] Equal speeds inside 5e-5 of the one-factor tree at the effective
      volatility and 96 steps a year
- [x] `bermudan_swaption` given a `G2` names the two-factor pricer
- [x] The known-gaps line removed by hand. Its predicate still held: it called
      `bermudan_swaption` and the refusal is still there, because the case is
      priced by a new function rather than by the old one

## Phase 51 — What the second factor does to a Bermudan, measured

Phase 50 priced a Bermudan under G2++ and put no figure on the front page,
because every figure there is produced by the worked example and pinned by a
test, and none of these were yet.

- [x] Worked example section 12: section 10's seven-date Bermudan under G2++,
      with the eta = 0 reduction against section 10's tree, a one-date
      Bermudan against the two-factor integral (1.06e-4 relative, worst of 16,
      24 and 32 steps a year), and the grid zeros repriced
- [x] The switch share under G2++ quoted as a band, 25.46 to 25.52% over 16 to
      32 steps, never as the default mesh's point
- [x] A Hull-White volatility fitted so that its best co-terminal European
      equals G2++'s, and that model's share over the same instrument: 29.10 to
      29.20% over 24 to 192 steps. Same best date, priced the same, and the
      other dates worth 12.6% less under two factors at each default mesh
- [x] Four evidence rows; the switch-share cell is pinned whole against the
      printed fractions, and fails with the two bands swapped or a floor and
      ceiling transposed
- [x] The G2++ example's comment lines and the matched comparison's sentences
      recomputed from the library and pinned to the line that renders them

## Phase 52 — The two-factor Bermudan from the command line

Phase 50's pricer could only be reached from Python, and `tenor bermudan` is
where a Bermudan is looked at without writing code. Measuring the reduction to
one factor from the command line also found a claim of phase 50 that was too
broad.

- [x] `tenor bermudan --slow-mean-reversion B --slow-volatility ETA
      [--correlation RHO]` prices under G2++; the lattice block reports both
      spacings and caps, the curve error and the correlation shortfall, and the
      dates carry no boundary column
- [x] `--steps-per-year` defaults to 48 on the one-factor tree and 24 on the
      two-factor one; the step counts are checked against each other
- [x] One of the pair without the other, a correlation with no second factor,
      `--quadrature` under G2++, a correlation of one and a zero speed are each
      an error naming the fix, exit status 2
- [x] The command's price is the library's to 1e-15; a second factor with no
      volatility gives the one-factor command's price to 1e-13
- [x] The README's two-factor command is run as written by the suite
- [x] The eta = 0 reduction is exact only where the axis cap lies beyond the
      tree's mass. For a fast factor at a coarse mesh it does not: at `a = 0.5`
      the two trees part by 3.7e-04 relative at 12 steps a year, 8.4e-06 at 24
      and 1.1e-09 at 48, both inside the closed form's band. The README said
      "to rounding" without the condition and now states it
