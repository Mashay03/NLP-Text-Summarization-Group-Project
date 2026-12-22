# P2 trial observations

The Qwen trials use the first ten fixed articles per language and the 20-word instruction. The Indonesian trial uses the corrected “Ringkaskan” wording. None of the 20 trial outputs reached 64 tokens. The following are AI-assisted checks for the team's review.

- Qwen, `en_002` — The summary describes the restoration of the Wellington Monument and the sale of stone mementos. Check the amount and wording against the source.
- Qwen, `id_001` — The summary says there was a motorcycle ban. The article describes restrictions by number plate, which is a narrower claim.
- Qwen, `id_003` — The summary attributes the claim about the Warhol painting to Farrah Fawcett. The article attributes the claim to O'Neal.
- Qwen, `en_013` — The full output reached the 64-token limit and mixed up the boxer’s name. Check the source before using this example.
- mT5, `en_000` — The summary names the National Museum of Literature. The source concerns the Roald Dahl museum.

The team should review a broader, blinded sample for faithfulness and fluency and report the actual ratings in Chapter 6. Keep the generated summaries unchanged for evaluation.
