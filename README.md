# betting-on-belief
Following the ideas of "Making your beliefs pay rent". Codyfiying belief systems as discrete probability distributions and generating optimal bets for disagreeing parties

## Running the tests

Install the dependencies once:

```bash
python -m pip install numpy scipy matplotlib pytest
```

Then run all tests from the project folder:

```bash
python -m pytest
```

Use `python -m pytest` instead of just `pytest`, so that the tests in `tests/` can import `bets.py`.
