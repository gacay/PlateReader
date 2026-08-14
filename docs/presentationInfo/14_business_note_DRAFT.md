# Business note (DRAFT)

To: the COO, Meridian Access Systems · From: Team HJHJ · Re: automating plate
billing · PR-21

> Draft. Figures marked _(placeholder)_ are from the fonts-only test run and get
> replaced after the real EMNIST run. Owner: Victoria.

## The recommendation, in one line

Bill automatically any read the system is at least **97% confident** in
_(placeholder cutoff)_, and send the rest to a person. At our current accuracy
that bills about **43% of reads** on their own and routes **57%** to review, for
a yearly review cost near **$79,000** _(placeholder)_, against a one-time
**$476,000** in ticket dispensers avoided.

## The five questions you asked

**1. What share of reads can we bill without a person looking?**
About 43% at the recommended cutoff _(placeholder)_. This number rises as the
model's confidence becomes better calibrated; our next training run on the full
dataset should move more reads into the automatic lane at the same safety level.

**2. What does the review queue cost per year?**
About $79,000 _(placeholder)_, at our assumed $0.09 per review (15 seconds at a
$22/hour loaded rate — our estimate, not your figure). Reviews, not wrong bills,
dominate the cost at this cutoff.

**3. Does the $476,000 in dispensers avoided cover the review cost, and over
how long?**
Yes, comfortably. At roughly $79,000 a year in review cost _(placeholder)_, the
one-time $476,000 saved on dispensers covers about six years of the review
queue, before counting the savings from jams and lost tickets the dispensers
cause today.

**4. Which failure mode would hurt a real site the most, and what would we do?**
Cutting errors on live captures. When a character is missed or two are merged,
the plate count is wrong and the read is worthless, and this happens more under
poor lighting and steep angles than in our generated tests. We already flag any
count mismatch and route it to a person rather than guessing, so a cutting error
becomes a review, not a wrong bill. The mitigation is better capture: a fixed,
well-lit lane camera rather than a handheld card.

**5. What would four more weeks buy, ranked?**
1. Better model calibration and more real-world training data, to raise the
   auto-bill share and cut the review queue.
2. Plate localization, so the system finds the plate in a full camera frame
   instead of relying on a guide box.
3. A frame-voting gate camera integration, reading a car over several seconds the
   way a real lane works.

## Why the cutoff is cautious

A wrong bill costs about $8.50 in call-center time; a review costs about $0.09.
A wrong bill is therefore roughly **94 times** as expensive as a review. When one
kind of mistake costs 94× the other, the right policy is to bill only when very
sure and send everything else to a person. That is why the recommended cutoff is
high and the auto-bill share is modest for now.

## What we are not claiming

These figures come from plates we generated, not live traffic, and the review
cost is our own assumption. The recommendation is a policy and a cost shape, not
a signed guarantee. The curve is flat near its lowest point _(placeholder)_, so
the exact cutoff matters less than the decision to review aggressively while
accuracy improves.
