# Betting on Belief

**The smallest possible prediction market: Two people, one contract.**

Two people describe what they believe about an election with three candidates. They don't need exact numbers, just statements like "A is as likely to win as B". The
program finds one of three things: A contradiction within one person's
beliefs, a distribution both can accept, or the bet that captures their
disagreement best.

![Best bet](plots/example_bet.png)

## An example of a bet

- **Person 1:** Anna is at least three times as likely to win as Ben. Clara has at most 30 %.
- **Person 2:** Ben is at least as likely to win as Anna. Clara has at least 10 %.

No distribution satisfies both. With €100 in the pot, Person 1 stakes €58.75
and Person 2 stakes €41.25. 
**Each expects to gain at least €8.75, although the bet is zero-sum.**

![Agreement](plots/dialogue_agreement.png)

## This is all just convex analysis

| Concept | Use |
|---|---|
| Polytopes in the simplex | An opinion is a convex set of probability distributions |
| Theorem of the alternative | An opinion is contradictory exactly when some of its own bets always lose (Dutch book) |
| Projections (Dijkstra) | The nearest distribution a person can accept |
| Alternating projections | The dialogue converges to an agreement or to the closest pair |
| Separating hyperplane | A bet that both sides like exists exactly when the opinions are disjoint |
| LP duality | The contract is read off the shadow prices of a linear program |

The strength of a disagreement is the smallest total variation distance between the two opinions. It equals the largest guaranteed gap between the two valuations of a contract paying between €0 and €1.

![Dissent](plots/dialogue_dissent.png)
## Surprising facts
- **Agreement is not transitive.** Three people each cap a different candidate
  at 30 %. Every pair can agree, all three together cannot.
- **The closest point is not necessarily the best bet.** For some opinions, the ticket
  built from the closest Euclidean pair has a gap of 0.622, the best one 0.667.
