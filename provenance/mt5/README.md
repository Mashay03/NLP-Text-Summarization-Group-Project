# mT5 source provenance

The mT5 results were generated with the source files in src/ here. Their
SHA-256 hashes are recorded in the original result metadata. The earlier
prompt module is included for provenance. mT5 receives the article directly
and does not use the Qwen prompt.

The current P2 runner uses the repo's shared prompt for Qwen. Its source
hashes differ from the archived mT5 runner. The mT5 checkpoint, data and
decoding settings remain unchanged.
