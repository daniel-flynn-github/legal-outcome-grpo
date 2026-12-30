"""Adding summaries of the relevant laws and precedents to each case record.

1. `extract`: an LLM lists the laws and precedents that each judgment mentions.
2. `normalise`: different spellings of the same law or precedent are merged.
3. `summarise`: a web search service summarises each one.
4. `enrich`: the summaries are appended to the case record.
"""
