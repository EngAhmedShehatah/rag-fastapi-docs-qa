# Evaluation results

Written by `python scripts/evaluate.py`. Don't edit by hand.

## Search

FastAPI 0.168.0 docs, 2,040 chunks of up to 800 characters with 100 overlap, `BAAI/bge-small-en-v1.5`, k = 4.

| Questions | Expected page found | Hit rate | MRR |
| --- | --- | --- | --- |
| Direct, in the docs' words | 12 of 12 | 100% | 0.958 |
| Reworded, as a user would ask | 6 of 10 | 60% | 0.483 |
| **All** | 18 of 22 | 82% | 0.742 |

The 3 questions the docs don't answer are left out, because no page is right for them.

A hit means that the right page was found. It doesn't mean that the right part of the page was found, or that Claude's answer is right.

### What k changes

| k | Expected page found | Hit rate | MRR | Average characters sent to Claude |
| --- | --- | --- | --- | --- |
| 1 | 15 of 22 | 68% | 0.682 | 788 |
| 2 | 17 of 22 | 77% | 0.727 | 1,718 |
| **4** (now) | 18 of 22 | 82% | 0.742 | 3,650 |
| 6 | 19 of 22 | 86% | 0.752 | 5,372 |
| 8 | 21 of 22 | 95% | 0.764 | 7,220 |
| 10 | 22 of 22 | 100% | 0.769 | 8,920 |

### Missed questions

| Question | Expected | Found instead |
| --- | --- | --- |
| Opening /users/me gives an error, because my app reads "me" as a user ID. Why? | `tutorial/path-params.md` | `tutorial/security/get-current-user.md`, `tutorial/security/oauth2-jwt.md` |
| How can I be sure the database connection is closed after every request, even if something crashes? | `tutorial/dependencies/dependencies-with-yield.md` | `advanced/advanced-dependencies.md`, `tutorial/sql-databases.md` |
| How do I keep the user's password out of what my API sends back? | `tutorial/response-model.md` or `tutorial/extra-models.md` | `how-to/conditional-openapi.md`, `tutorial/security/simple-oauth2.md` |
| People can find out valid logins by measuring how fast my API replies. How do I stop that? | `advanced/security/http-basic-auth.md` | `advanced/opentelemetry.md`, `tutorial/security/oauth2-jwt.md`, `advanced/security/oauth2-scopes.md`, `tutorial/security/first-steps.md` |

### Every question

| Question | Kind | Place of the expected page |
| --- | --- | --- |
| How do I add CORS to my app? | direct | 1 |
| Can I set `allow_origins` to `["*"]` when `allow_credentials` is `True`? | direct | 1 |
| How do I declare an optional query parameter? | direct | 1 |
| How do I limit the size of a request body? | direct | 1 |
| How many files can a multipart form contain by default? | direct | 2 |
| How do I run a function in the background after returning a response? | direct | 1 |
| How do I override a dependency in my tests? | direct | 1 |
| How do I update only some fields of an item with PATCH? | direct | 1 |
| How do I receive a file and form fields in the same request? | direct | 1 |
| How do I mark an endpoint as deprecated in the docs? | direct | 1 |
| How do I start the app with several worker processes? | direct | 1 |
| Which status code do FastAPI's security utilities return when authentication fails? | direct | 1 |
| My frontend runs on another port and the browser blocks its calls to my API. What do I change? | reworded | 1 |
| Opening /users/me gives an error, because my app reads "me" as a user ID. Why? | reworded | missed |
| How can I be sure the database connection is closed after every request, even if something crashes? | reworded | missed |
| My model takes 30 seconds to load. How do I load it once when the server starts instead of on every request? | reworded | 3 |
| My settings file is read from disk again on each request. How do I avoid that? | reworded | 1 |
| My database library has no await support. Should my endpoint be async or not? | reworded | 1 |
| How do I keep the user's password out of what my API sends back? | reworded | missed |
| People can find out valid logins by measuring how fast my API replies. How do I stop that? | reworded | missed |
| How do I notice that someone closed the browser tab during a live chat? | reworded | 1 |
| I want my own error format when a client sends bad data. Where do I change it? | reworded | 2 |
