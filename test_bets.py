from bets import *

# Example of a coherent opinion
print(incohrence_check(opinion(multiple(0,2,1), at_most(2,0.2))))

# First Case: Incoherent opinions

# Ring: each option twice as likely as the other
print(incohrence_check(opinion(multiple(0,2,1), multiple(1,2,2), multiple(2,2,0))))

# Probabilities sum up to more than one
print(incohrence_check(opinion(at_least(0,0.5), at_least(1, 0.5), at_least(2, 0.5))))